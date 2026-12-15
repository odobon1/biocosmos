"""
The pool's one way of talking to Slurm: a shared, rate-limited snapshot of the queue, submissions, requeues, and
the evidence a recovery needs that an execution has ended.

The controller limits each USER's request rate across all their sessions (audited: ~8/min sustained, bucket 60), so
workers never poll Slurm for themselves. sched.json holds one snapshot of the user's queue for the whole pool,
refreshed by whichever worker needs one and gets .sched.lock -- there is no snapshot manager -- together with the
pool's request budget (a token bucket) that every request draws on: snapshots, submissions, requeues, accounting
lookups, and each trial launch (whose own startup makes one scontrol call: charge). Requests are made holding the
lock, so the pool makes one at a time.

    sched.json    taken_at / jobs    the last good snapshot: when, and the user's live jobs then
                                     [{job, state, restart, name, gres, comment, after, end}] (gres: what the
                                     job asks for per node, gres/gpu:<type>:<count> for a job the chain
                                     submitted; after: the job it still waits on the end of -- a successor's
                                     departing session -- or None; end: when its allocation ends, as squeue
                                     prints it, N/A for a job that has not started);
                                     jobs None before the first
                  tried_at           the last refresh attempt, failed ones included
                  last_submit_at     the last submission ATTEMPT by any worker of the pool
                  tokens / tokens_at the request budget

A snapshot that is missing, too old, or older than something the caller did (`newer_than`) is no snapshot: the
answer is None -- unknown -- and never "no jobs". Counting sessions for a spawn decision only ever uses a snapshot
taken after the pool's last submission attempt (last_submit_at), so no two decisions, by one worker or several,
count the queue as it was before a submission they don't know the outcome of.

Slurm clients are found on PATH (as utils.hardware finds scontrol; worker.sbatch puts them there for a worker job)
and run with the submitting session's Slurm / CUDA settings stripped from their environment, and worker jobs are
submitted --export=NONE: a new worker inherits the pool's identity (its command line) and nothing of its parent's
allocation.
"""

from pathlib import Path
import os
import re
import subprocess
import threading
import time

from utils.job_chain import config
from utils.job_chain.store import LOCK_TIMEOUT_S, LockTimeout, Pool, flock
from utils.stop import ENV_STOP_FILE
from utils.utils import load_json, save_json


# squeue's fields are fixed-width (a longer value is cut), each followed by the '|' the parser splits on
_SQUEUE_FORMAT = "JobID:20|,State:20|,RestartCnt:6|,Name:80|,tres-per-node:40|,Comment:120|,Dependency:40|,EndTime:20"
# squeue's Dependency: what a job still waits on -- afterany:<job>, with whatever squeue appends -- (null) once it has ended
_AFTER = re.compile(r"afterany:(\d+)")

# sbatch's refusal for the per-user submit limit (QoS MaxSubmitJobsPerUser: pending + running jobs, every job of
# the user's on the QoS included). Only these texts are a CONFIRMED cap refusal; anything unrecognized is not.
_CAP = re.compile(r"QOSMaxSubmitJobPerUserLimit|MaxSubmitJobsPerUser|job submit limit", re.I)
# refusals that never reached the scheduler's queue: nothing was submitted
_TRANSIENT = re.compile(r"rate limit exceeded|unable to contact slurm controller|connect failure", re.I)
_REQUEUE_DENIED = re.compile(r"requeue of job \S+ failed|permission denied|presently disabled|invalid job id", re.I)

# accounting states of an execution that has ended (sacct prints e.g. "CANCELLED by <uid>": the first word counts)
_ENDED = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REQUEUED",
          "BOOT_FAIL", "DEADLINE"}


def _client_env() -> dict:
    """The environment Slurm clients run in: this process's, minus everything that would make a client -- or the job
    it submits -- take after THIS allocation (SLURM_* / SBATCH_* / SQUEUE_* inputs, CUDA_VISIBLE_DEVICES, the stop
    file of this execution). The controller's address stays."""
    keep = ("SLURM_CONF", "SLURM_CONF_SERVER")
    drop = ("SLURM_", "SBATCH_", "SQUEUE_", "SACCT_", "CUDA_")
    return {k: v for k, v in os.environ.items() if k in keep or not (k.startswith(drop) or k == ENV_STOP_FILE)}


class Scheduler:

    def __init__(self, pool: Pool):
        self.pool = pool
        self.first_job = load_json(pool.fpath_pool)["job"]  # the job the chain was started in by hand (store.Pool.create)
        self.pids: set[int] = set()  # this process's Slurm client children, while they run (Worker: not training descendants)
        # held while a client is started AND entered in pids, and by whoever lists this process's children to tell
        # the clients among them (Worker._training_gone): a client is never to be seen before it is in pids
        self.pids_lock = threading.Lock()
        self._ended: set[tuple] = set()  # (job, restart) executions confirmed ended: an ended execution stays ended
        self._asked: dict[tuple, float] = {}  # (job, restart) -> when accounting was last asked about it

    # ---- plumbing ----

    def _run(self, cmd: list[str]) -> tuple[int | None, str, str]:
        """Run one Slurm client: (exit code, stdout, stderr); exit code None when it outlived
        COMMAND_TIMEOUT_S and was killed -- whatever it was doing has an unknown outcome."""
        with self.pids_lock:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_client_env())
            self.pids.add(proc.pid)
        try:
            out, err = proc.communicate(timeout=config.COMMAND_TIMEOUT_S)
            return proc.returncode, out, err
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            return None, out, err
        finally:
            with self.pids_lock:
                self.pids.discard(proc.pid)

    def _take(self, state: dict, force: bool = False) -> bool:
        """Draw one request from the pool's budget (`state`: sched.json, held under the lock). `force`: draw it
        even from an empty bucket (a request that is made regardless: charge)."""
        now = time.time()
        tokens = config.RPC_BUCKET_SIZE if state["tokens"] is None else min(
            config.RPC_BUCKET_SIZE, state["tokens"] + (now - state["tokens_at"]) * config.RPC_REFILL_PER_MIN / 60.0)
        ok = force or tokens >= 1.0
        state["tokens"], state["tokens_at"] = (tokens - 1.0 if ok else tokens), now
        return ok

    def _request(self, cmd: list[str], submission: bool = False) -> tuple[int | None, str, str] | None:
        """Make one request on the pool's budget, holding the lock: _run's (exit code, stdout, stderr), or None when
        it was not attempted -- the budget is spent, or the lock or sched.json was not to be had. `submission`:
        last_submit_at is stamped before the attempt, whose outcome may never be known."""
        try:
            with flock(self.pool.dpath / ".sched.lock", timeout=LOCK_TIMEOUT_S):
                state = load_json(self.pool.fpath_sched)
                ok = self._take(state)
                if ok and submission:
                    state["last_submit_at"] = time.time()
                save_json(state, self.pool.fpath_sched)
                return self._run(cmd) if ok else None
        except (LockTimeout, OSError, ValueError):
            return None

    def charge(self) -> None:
        """Account for one scheduler request the pool does not make itself: a trial's startup asks scontrol for its
        allocation. Best effort."""
        try:
            with flock(self.pool.dpath / ".sched.lock", timeout=LOCK_TIMEOUT_S):
                state = load_json(self.pool.fpath_sched)
                self._take(state, force=True)
                save_json(state, self.pool.fpath_sched)
        except (LockTimeout, OSError, ValueError):
            pass

    # ---- the shared snapshot ----

    def snapshot(self, newer_than: float | None = None) -> list[dict] | None:
        """The user's live jobs (pending, running, completing: squeue's default -- no steps, no accounting
        history), or None: unknown. The shared snapshot is used while it is younger than REPLENISH_INTERVAL_S;
        otherwise it is refreshed, by this call, if the last attempt is at least SNAPSHOT_MIN_INTERVAL_S old and
        the budget allows. `newer_than`: only a snapshot taken after that time will do (default: after the pool's
        last submission attempt, for counting sessions). A failed query, a spent budget, a busy lock: None."""
        try:
            with flock(self.pool.dpath / ".sched.lock", timeout=LOCK_TIMEOUT_S):
                state = load_json(self.pool.fpath_sched)
                after = state["last_submit_at"] if newer_than is None else newer_than
                now = time.time()
                if state["jobs"] is not None and state["taken_at"] > after and now - state["taken_at"] <= config.REPLENISH_INTERVAL_S:
                    return state["jobs"]
                if now - max(state["taken_at"], state["tried_at"]) < config.SNAPSHOT_MIN_INTERVAL_S:
                    return None
                if self._take(state):
                    state["tried_at"] = now
                save_json(state, self.pool.fpath_sched)
                if state["tried_at"] != now:
                    return None
                rc, out, _ = self._run(["squeue", "--me", "-h", "-O", _SQUEUE_FORMAT])
                if rc != 0:
                    return None
                jobs = []
                for line in out.splitlines():
                    job, status, restart, name, gres, comment, dependency, end = (field.strip() for field in line.split("|")[:8])
                    after = _AFTER.search(dependency)
                    jobs.append({"job": job, "state": status, "restart": int(restart), "name": name, "gres": gres, "comment": comment,
                                 "after": after.group(1) if after is not None else None, "end": end})
                state["taken_at"], state["jobs"] = now, jobs
                save_json(state, self.pool.fpath_sched)
                return jobs
        except (LockTimeout, OSError, ValueError):
            return None

    def sessions(self, jobs: list[dict]) -> list[dict]:
        """This pool's sessions among a snapshot's jobs, pending and active alike: the jobs the chain submitted
        (they carry its name) and the one it was started in by hand (which carries whatever name it was given)."""
        return [job for job in jobs if job["name"] == self.pool.job_name or job["job"] == self.first_job]

    def find(self, jobs: list[dict], token: str) -> dict | None:
        """The job submitted under `token` (submit), if a snapshot shows it."""
        return next((job for job in jobs if job["comment"] == f"{self.pool.pool_id}:{token}"), None)

    # ---- evidence that an execution has ended ----

    def execution_state(self, owner: dict, me: dict) -> str:
        """Whether the execution `owner` (store.new_execution's identity) has ended: 'terminal' only on positive
        evidence, 'running' when the scheduler shows it alive, 'unknown' otherwise -- a failed or throttled query,
        an execution in neither the queue nor accounting yet.

          - an earlier execution of the asker's own job has ended: a job runs one execution at a time
          - a queue row for the job at the SAME restart count is that execution: not ended (whatever its state)
          - a queue row at a HIGHER restart count, pending or running, is a later execution: the job was requeued
            and is past the earlier one's teardown
          - no queue row: only accounting can say (sacct -D, the row whose Restarts is the execution's: a requeued
            job's earlier executions are separate rows there), and only an ended state with an End time does"""
        key = (owner["job"], owner["restart"])
        if key in self._ended:
            return "terminal"
        if owner["job"] == me["job"]:
            return "terminal" if owner["restart"] < me["restart"] else "running"
        jobs = self.snapshot(newer_than=0.0)
        if jobs is None:
            return "unknown"
        row = next((job for job in jobs if job["job"] == owner["job"]), None)
        if row is not None:
            if row["restart"] == owner["restart"]:
                return "running"
            if row["restart"] < owner["restart"] or row["state"] not in ("PENDING", "RUNNING"):
                return "unknown"
        elif not self._accounting_ended(owner):
            return "unknown"
        self._ended.add(key)
        return "terminal"

    def _accounting_ended(self, owner: dict) -> bool:
        key = (owner["job"], owner["restart"])
        if time.time() - self._asked.get(key, 0.0) < config.SNAPSHOT_MIN_INTERVAL_S:  # asked a moment ago: still unknown
            return False
        self._asked[key] = time.time()
        reply = self._request(["sacct", "-X", "-D", "-n", "-P", "-j", owner["job"], "-o", "JobID,State,Restarts,End"])
        if reply is None or reply[0] != 0:
            return False
        for line in reply[1].splitlines():
            job, status, restarts, end = line.split("|")
            if job == owner["job"] and restarts.isdigit() and int(restarts) == owner["restart"]:
                return status.split()[0] in _ENDED and end not in ("", "Unknown")
        return False

    # ---- submissions and requeues ----

    def submit(self, cfg, token: str, gpu: str, after: str | None = None) -> tuple[str, str | None]:
        """Submit one worker job, tagged `token` (its --comment, <pool_id>:<token>: what an uncertain outcome is
        later reconciled by -- find), on GPUs of type `gpu` (the one of cfg.slurm's the submitter picked:
        spawn.Spawner). `after`: a job id the new job must wait out (--dependency=afterany), for a departing
        worker's successor. Returns (outcome, job id):

            accepted    the scheduler took it
            cap         CONFIRMED refused for the user's submit limit: nothing was submitted
            transient   refused before it reached the queue (rate limit, controller unreachable): nothing was submitted
            throttled   not attempted: the pool's request budget is spent, or the lock was busy
            ambiguous   anything else -- a timeout, an unrecognized error, an unreadable reply. The job may exist:
                        reconcile by token against a snapshot taken after this call before submitting again"""
        root = Path.cwd()
        site = config.CLUSTERS[config.cluster]
        cmd = ["sbatch", "--parsable", f"--job-name={self.pool.job_name}", f"--comment={self.pool.pool_id}:{token}",
               f"--partition={site['partition']}", f"--account={site['account']}", f"--qos={site['qos']}",
               "--nodes=1", "--ntasks=1", f"--cpus-per-task={cfg.slurm['cpus']}", f"--mem={cfg.slurm['mem']}G",
               f"--gres=gpu:{gpu}:{cfg.slurm['n-gpus']}", f"--time={cfg.slurm['time']}", f"--signal=B:USR1@{int(config.WARNING_MARGIN_S)}",
               "--export=NONE", "--mail-type=NONE", "--requeue", "--open-mode=append",
               f"--output={self.pool.dpath_logs}/%j.out", f"--chdir={root}"]
        if after is not None:
            cmd.append(f"--dependency=afterany:{after}")
        cmd += [str(Path(__file__).with_name("worker.sbatch")), str(root), self.pool.pool_id]
        reply = self._request(cmd, submission=True)
        if reply is None:
            return "throttled", None
        rc, out, err = reply
        job = out.strip().split(";")[0]
        if rc == 0 and job.isdigit():
            return "accepted", job
        if rc not in (0, None) and _CAP.search(err):
            return "cap", None
        if rc not in (0, None) and _TRANSIENT.search(err):
            return "transient", None
        return "ambiguous", None

    def requeue(self, job: str) -> str:
        """Requeue `job` -- this worker's own: it goes back to pending under the same job id, without a new
        submission slot. 'accepted' (the caller's process is killed at once: nothing after this call is reliable),
        'denied' (confirmed refused), 'throttled' (not attempted), or 'ambiguous'."""
        reply = self._request(["scontrol", "requeue", job])
        if reply is None:
            return "throttled"
        rc, _, err = reply
        if rc == 0:
            return "accepted"
        if rc is not None and _REQUEUE_DENIED.search(err):
            return "denied"
        return "ambiguous"
