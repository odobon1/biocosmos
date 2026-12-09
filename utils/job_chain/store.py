"""
A pool's shared state: one directory on the shared filesystem that every worker of the pool reads and writes. No
process is in charge of it -- no controller, no server; workers coordinate through these files alone. It holds
nothing a later chain needs: what is done and what is left is read off the studies' own artifacts, so every
launch of the chain starts a new pool.

    <repo root>/_job_chain/<pool_id>/
        pool.json                 the job the chain was started in (written once, at prepare)
        budget.json               the continuation budget left: what every submission is taken from
        queue.json                the studies started, each one's yaml as last read, and the published phase plans   (utils.job_chain.plan)
        sched.json                the shared scheduler snapshot + request budget   (utils.job_chain.sched)
        trials/CAMP/STUDY/PHASE/DATASET/ARM/COORD/TRIAL_IDX/   a trial's control dir   (utils.job_chain.queue)
        executions/<job>.<restart>.<exec_id>.jsonl   each worker execution's journal
        logs/<job>.out            the output of the jobs the chain submitted
        .budget.lock  .plan.lock  .sched.lock

Two rules keep this sound on NFS, where a client can go on answering "no such file" for a path created since it last
looked, and can serve a stat or a listing from a stale cache:

  - Whatever a decision reads is a file that existed before anyone could ask for it -- made at prepare, or (a
    trial's control dir) before the plan naming the trial is published -- and is only ever changed by an atomic
    replacement under an flock. A path that is missing or unreadable is never information: it reads as UNKNOWN
    (a refused reserve, a None state), and UNKNOWN authorizes nothing.
  - A lock file is created once and never unlinked or replaced, so every holder locks the same inode.
"""

from contextlib import contextmanager
from pathlib import Path
import fcntl
import json
import os
import platform
import threading
import time
import uuid

from utils.utils import load_json, save_json


LOCK_TIMEOUT_S = 30.0  # for the short critical sections (a read-modify-write of one small file)


class LockTimeout(Exception):
    """The lock was not obtained in time: whatever it guards is, for now, unknown to this caller."""


_thread_locks: dict[str, threading.Lock] = {}  # per lock file: this process's threads take turns before the flock
_thread_locks_guard = threading.Lock()


@contextmanager
def flock(fpath, timeout=None):
    """Exclusive flock on the EXISTING file `fpath` for the with-block (never created here: a missing lock file is
    an error, not something to paper over). `timeout`: seconds to keep trying before LockTimeout -- 0 is a single
    try, None waits indefinitely. Released by the OS if the holder dies. A worker's two threads both take these
    locks, so within the process a plain mutex per lock file comes first: their exclusion does not rest on how the
    filesystem treats two descriptors of one process."""
    with _thread_locks_guard:
        thread_lock = _thread_locks.setdefault(str(fpath), threading.Lock())
    deadline = None if timeout is None else time.monotonic() + timeout
    if timeout is None:
        thread_lock.acquire()
    elif not (thread_lock.acquire(timeout=timeout) if timeout > 0 else thread_lock.acquire(blocking=False)):
        raise LockTimeout(str(fpath))
    try:
        fd = os.open(fpath, os.O_RDWR)
        try:
            if deadline is None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except (BlockingIOError, PermissionError):
                        if time.monotonic() >= deadline:
                            raise LockTimeout(str(fpath)) from None
                        time.sleep(0.05)
            yield
        finally:
            os.close(fd)
    finally:
        thread_lock.release()


def new_execution() -> dict:
    """This process's execution identity. A job id alone never identifies an owner: a requeued job keeps its id, so
    the restart count is part of it, and `exec_id` is unique to this process start."""
    return {
        "job": os.environ["SLURM_JOB_ID"],
        "restart": int(os.environ.get("SLURM_RESTART_COUNT") or 0),
        "exec_id": uuid.uuid4().hex,
        "host": platform.node(),
        "pid": os.getpid(),
    }


def pool_root(dpath_root) -> Path:
    return Path(dpath_root) / "_job_chain"


class Pool:
    """One pool's directory (module docstring)."""

    def __init__(self, dpath):
        self.dpath = Path(dpath)
        self.pool_id = self.dpath.name
        self.fpath_pool = self.dpath / "pool.json"
        self.fpath_budget = self.dpath / "budget.json"
        self.fpath_queue = self.dpath / "queue.json"
        self.fpath_sched = self.dpath / "sched.json"
        self.dpath_trials = self.dpath / "trials"
        self.dpath_execs = self.dpath / "executions"
        self.dpath_logs = self.dpath / "logs"

    @property
    def job_name(self) -> str:
        """The Slurm job name of this pool's workers: what a queue listing recognizes them by."""
        return f"job_chain-{self.pool_id}"

    def create(self, studies: list[dict], budget: int, job: str) -> None:
        """(prepare) Lay the pool dir out: every file and lock a worker will ever ask for, before any worker
        exists. `studies`: the queue.json entries of the studies the pool starts with (utils.job_chain.plan).
        `job`: the Slurm job the chain was started in by hand -- its first session, and the one job of the pool
        the chain did not submit itself."""
        os.mkdir(self.dpath)  # a pool id is used once
        for dpath in (self.dpath_trials, self.dpath_execs, self.dpath_logs):
            dpath.mkdir()
        for name in (".budget.lock", ".plan.lock", ".sched.lock"):
            (self.dpath / name).touch()
        save_json({"job": job}, self.fpath_pool)
        save_json({"budget": budget}, self.fpath_budget)
        save_json({"rev": 0, "rejected": None, "studies": studies}, self.fpath_queue)
        save_json({"taken_at": 0.0, "jobs": None, "tried_at": 0.0, "last_submit_at": 0.0, "tokens": None, "tokens_at": 0.0},
                  self.fpath_sched)

    # ---- the continuation budget every submission is taken from ----

    def budget(self) -> int:
        """The continuation budget left (budget.json). Raises OSError / ValueError where it can't be read."""
        return load_json(self.fpath_budget)["budget"]

    def reserve(self) -> tuple[bool, str]:
        """Take one unit of the continuation budget, durably, BEFORE a submission or a requeue: (True, '') once
        the decrement is on disk, else (False, why). Denied when the budget is spent -- and whenever it can't be
        read or the decrement can't be written (a full disk included): permission that could not be recorded was
        not given. A unit is handed back only for a submission that was never attempted (refund); otherwise only
        restore_budget refills."""
        try:
            with flock(self.dpath / ".budget.lock", timeout=LOCK_TIMEOUT_S):
                left = self.budget()
                if left <= 0:
                    return False, "continuation budget exhausted"
                save_json({"budget": left - 1}, self.fpath_budget)
        except (LockTimeout, OSError, ValueError) as e:
            return False, f"continuation budget unusable ({e!r})"
        return True, ""

    def refund(self, budget: int) -> None:
        """Hand back the unit reserve() took for a submission that was then NOT ATTEMPTED (sched.Scheduler.submit:
        'throttled' -- nothing went to the scheduler), unless the budget is at `budget`, the full one, by now
        (restore_budget got there first). Best effort: a unit that can't be handed back is spent."""
        try:
            with flock(self.dpath / ".budget.lock", timeout=LOCK_TIMEOUT_S):
                left = self.budget()
                if left < budget:
                    save_json({"budget": left + 1}, self.fpath_budget)
        except (LockTimeout, OSError, ValueError):
            pass

    def restore_budget(self, budget: int) -> None:
        """Put the continuation budget back to `budget`. For exactly one caller: a worker that has verified a
        trial's committed checkpoint further along than the pool had on record (or its completion). Best effort
        -- a budget that can't be rewritten just stays where it was."""
        try:
            if self.budget() >= budget:
                return
            with flock(self.dpath / ".budget.lock", timeout=LOCK_TIMEOUT_S):
                save_json({"budget": budget}, self.fpath_budget)
        except (LockTimeout, OSError, ValueError):
            pass


class Journal:
    """One worker execution's own record of what it decided and why: a json-lines file only this process appends
    to (appends to one file from several nodes would not be safe), echoed to stdout."""

    def __init__(self, pool: Pool, ident: dict):
        self.fpath = pool.dpath_execs / f"{ident['job']}.{ident['restart']}.{ident['exec_id']}.jsonl"
        self._lock = threading.Lock()

    def write(self, event: str, **fields) -> bool:
        """Append one record, fsynced. Returns whether it is on disk: a caller about to do something it cannot
        take back (a requeue) proceeds only on True. Never raises: the echo is best effort too -- a job's log is
        on the shared filesystem, and what is journaled there is, as often as not, that this very disk is full."""
        line = json.dumps({"t": round(time.time(), 3), "event": event, **fields})
        try:
            print(f"job_chain: {line}", flush=True)
        except OSError:
            pass
        try:
            with self._lock, open(self.fpath, "a") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            return False
        return True
