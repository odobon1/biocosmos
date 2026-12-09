"""
A pool worker: one process, one allocation, all of whose GPUs go to the one trial it trains at a time. It claims a
trial, runs it, records it complete, and takes the next, until nothing is left for it or its allocation is ending.
Every worker is the same -- there is no leader --
and the chain's first session, started by hand (python -m job_chain_runner), is no different from one a worker
submitted.

Two threads. The MAIN thread works: does the planning that is due (plan.advance: an edited study yaml taken
up, phase transitions, the campaign queue's next entry), claims a trial
(resumable ones first, then a dead owner's, then new ones), launches the trial's driver process
(utils.job_chain.driver) and waits on it, and accounts for how the attempt ended. The SUPERVISOR thread runs
whatever the main thread is waiting on: heartbeats for the trials this worker owns, the watch on the allocation's
end, checkpoint-progress verification, the post-trial render's end, and -- on its own timer, never at a trial
boundary -- replenishment and the continuation (utils.job_chain.spawn).

How an attempt ends, and what the worker does about it:

    completed       the trial is marked complete (trial_metadata.json) BEFORE its checkpoints are deleted; its
                    post-trial render, if it has one, runs detached under the same claim (the next trial trains
                    meanwhile), and the trial is complete for the pool once the render is done -- one cut off before
                    that stays owed on the trial's own record (render_owed), so whoever takes the trial next, in
                    this pool or a later chain's, runs it
    stopped (75)    a requested stop, checkpointed: neither a completion nor a failure -- the claim is released,
                    the trial stays resumable, and its retry record is untouched
    storage (74)    the worker latches blocked -- it submits and requeues nothing from here on -- and leaves; no
                    other worker is told: each finds out for itself, and the continuation budget bounds them all
    crashed         retried with resume, as the campaign runner does -- but the count of consecutive attempts that
                    did not advance the committed checkpoint lives in the trial's pool state, so it survives the
                    worker, the session and the job. Past the study's hardware.max-retries the trial is failed
                    (error.log, status 'failed'). An attempt that died with its owner without advancing counts too

A full disk under one of the worker's OWN writes to the pool is its storage failure as well, and ends it the same
way, exit code included: raised in the main thread it is caught on the way out (run); raised in the supervisor it
starts the worker leaving (_supervise), so a trial still training is asked to checkpoint first.

Leaving. A worker starts leaving once -- on its allocation's warning margin (SLURM_JOB_END_TIME less
WARNING_MARGIN_S), SIGUSR1 (the scheduler's own warning: --signal=B:USR1@...), SIGTERM or the supervisor's storage
failure, whichever comes first; the rest are ignored. It accepts no more work, asks the running trial to checkpoint
and stop through a node-local stop file unique to this execution (utils.stop), waits until the trial's driver AND
every descendant it left are gone, and only then releases its claims -- a claim is never released while something
could still write under it: if that can't be established, the claim is kept and expires the safe way, by the
scheduler confirming this execution has ended. The continuation (a successor, or the requeue fallback) comes last.
"""

from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import psutil
import yaml

import campaign_runner as cr
from utils import chkpt, stop
from utils.job_chain import config, plan, queue
from utils.job_chain.sched import Scheduler
from utils.job_chain.spawn import Spawner
from utils.job_chain.store import Journal, Pool, new_execution
from utils.utils import load_json


class Worker:

    def __init__(self, pool: Pool, driver=(sys.executable, "-m", "utils.job_chain.driver")):
        self.pool = pool
        self.cfg = config.load_pool_config()
        self.driver = list(driver)  # the command one trial attempt is launched with (+ <cfg.json> <result.json>)
        self.ident = new_execution()
        self.journal = Journal(pool, self.ident)
        self.scheduler = Scheduler(pool)
        self.spawner = Spawner(pool, self.scheduler, self.ident, self.journal)
        end = os.environ.get("SLURM_JOB_END_TIME")
        self.deadline = float(end) if end else None  # this allocation's end, known without asking the scheduler
        root = os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir()
        self.dpath_local = Path(root) / f"job_chain.{self.ident['exec_id']}"  # node-local, this execution's alone
        self.fpath_stop = self.dpath_local / "stop"
        self._signal = None  # a signal's name, left by the handler for the supervisor to act on
        self._stop = threading.Event()  # this worker has started leaving
        self._done = threading.Event()  # the supervisor's cue to end
        self._lock = threading.Lock()  # guards owned / current / render
        self.owned: dict = {}  # Trial -> ownership token: every claim this worker holds
        self.current = None  # the trial it holds for training
        self.render = None  # (process, trial, token): the one post-trial render in flight
        self._proc = None  # the running trial driver
        self._verified = -1  # the current trial's committed progress as last verified
        self._continue = False  # whether leaving calls for a continuation (the allocation is ending)
        self._needed = False  # ...and whether work is left behind for it
        self._seen = {"rev": None, "complete": set()}  # the trials this worker has seen complete (queue.view)
        self._clock_phase = None  # the phase dir of the trial launched last (_clock_in)

    def on_signal(self, signum, frame) -> None:
        """Signal handler (SIGUSR1 / SIGTERM): only records the signal; the supervisor acts on it."""
        self._signal = signal.Signals(signum).name

    def request_stop(self, reason: str) -> None:
        """Start leaving (module docstring). Only the first request does anything: repeated warnings -- the timer,
        the scheduler's signal, a second signal -- are one shutdown."""
        with self._lock:
            if self._stop.is_set():
                return
            self._stop.set()
            holding = self.current is not None
        self.spawner.leaving = True
        self.fpath_stop.touch()
        self._reload_cfg()  # the continuation is decided on the settings as they read now
        self._continue = reason in ("deadline", "SIGUSR1")  # SIGTERM is a cancellation, 'storage' a full disk: nothing follows either
        self._needed = self._continue  # stands if the queue can't be read below: unknown is not "nothing left"
        if self._continue:
            # work is left behind if this worker holds a trial (the one it trains, or one whose render is in flight:
            # both are released unfinished), if a trial is claimable, or if a phase transition is waiting on a planner
            view = queue.view(self.pool)
            mine = any(state["owner"]["exec"]["exec_id"] == self.ident["exec_id"] for _, state in view.owned())
            self._needed = holding or mine or bool(view.claimable()) or bool(view.due())
        self.journal.write("stop", reason=reason, continuation_needed=self._needed)

    # ---- the supervisor thread ----

    def _supervise(self) -> None:
        next_beat = next_replenish = 0.0
        while not self._done.is_set():
            now = time.time()
            try:
                if self._signal is not None:
                    self.request_stop(self._signal)
                elif self.deadline is not None and now >= self.deadline - config.WARNING_MARGIN_S:
                    self.request_stop("deadline")
                if now >= next_beat:
                    next_beat = now + config.HEARTBEAT_INTERVAL_S
                    self._beat()
                self._reap_render()
                if self._stop.is_set():
                    self.spawner.handoff_tick(self.cfg, self._needed)
                elif now >= next_replenish:
                    self._reload_cfg()
                    next_replenish = now + config.REPLENISH_INTERVAL_S
                    self.spawner.replenish(self.cfg)
            except Exception as e:  # one failed tick must not end the heartbeats and the watch on the allocation's end
                if not stop.storage_full(e):
                    self.journal.write("supervisor-error", error=traceback.format_exc())
                elif not self.spawner.blocked:  # a full disk is no tick to try again: the worker leaves (module docstring)
                    self._storage_failed(repr(e))
                    self.request_stop("storage")
            self._done.wait(min(1.0, config.HEARTBEAT_INTERVAL_S))

    def _reload_cfg(self) -> None:
        try:
            self.cfg = config.load_pool_config()
        except (OSError, yaml.YAMLError, TypeError, KeyError) as e:
            self.journal.write("config-invalid", error=repr(e))  # mid-edit (the cluster's section gone included): the last good read stands

    def _beat(self) -> None:
        """Stamp every trial this worker owns, and verify the training trial's checkpoint progress: a commit
        further along than the pool has on record is what restores the pool's continuation budget."""
        with self._lock:
            owned, current = dict(self.owned), self.current
        for trial, token in owned.items():
            if queue.heartbeat(self.pool, trial, token) is False:
                self._lost(trial)
        if current is not None:
            trial, token, dpath_chkpt = current
            try:
                progress = chkpt.progress(dpath_chkpt)
            except (OSError, ValueError):  # the trial is committing a generation right now: next beat
                return
            if progress > self._verified and queue.fenced(self.pool, trial, token, lambda state: (
                    state.update(progress=progress, stalled=0, quarantine=None), state["owner"].update(advanced=True))):
                self._verified = progress
                self.pool.restore_budget(self.cfg.continuation_budget)

    def _lost(self, trial) -> None:
        """A heartbeat was refused: the trial is another owner's now. Whatever this worker still runs for it is
        ended at once, and nothing of the trial is touched again."""
        self.journal.write("ownership-lost", trial=trial.key)
        with self._lock:
            self.owned.pop(trial, None)
            training = self.current is not None and self.current[0] == trial
            render = self.render if self.render is not None and self.render[1] == trial else None
            if render is not None:
                self.render = None
        if training and self._proc is not None:
            self._proc.terminate()
        if render is not None:
            self._end_render(render[0])

    def _reap_render(self) -> None:
        with self._lock:  # looked at under the lock _leave takes the render away under: one it ends is never reaped here
            render = self.render
            if render is None or render[0].poll() is None:
                return
        proc, trial, token = render
        if queue.release(self.pool, trial, token, "complete") is None:
            return  # couldn't be recorded just now: the next tick tries again
        with self._lock:
            self.render = None
            self.owned.pop(trial, None)
        self.journal.write("rendered", trial=trial.key, returncode=proc.returncode)

    @staticmethod
    def _end_render(proc) -> None:
        """End a render and everything it started (it leads its own session), and wait until it is gone."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                continue
        proc.wait()

    # ---- the main thread ----

    def run(self) -> int:
        """Work until there is nothing left for this worker, or it has to leave. Returns the exit code: 0, or
        74 (utils.stop.EXIT_STORAGE) when storage failed, 1 when a trial's claim had to be kept (_run_trial)."""
        self.dpath_local.mkdir(parents=True)
        cr._enable_child_subreaper()  # a dead driver's descendants reparent here, where _training_gone finds them
        self.journal.write("start", ident=self.ident, deadline=self.deadline)
        supervisor = threading.Thread(target=self._supervise, daemon=True)
        try:
            plan.advance(self.pool, queue.view(self.pool))  # so the startup replenishment sees the first phase's trials
            supervisor.start()
            code = self._work()
        except OSError as e:
            if not stop.storage_full(e):
                raise
            self._storage_failed(repr(e))
            code = stop.EXIT_STORAGE
        finally:
            self._leave(supervisor)
        if code == 0 and self.spawner.blocked:  # the supervisor's storage failure: all the main thread saw of it was a stop
            code = stop.EXIT_STORAGE
        self.journal.write("exit", code=code)
        shutil.rmtree(self.dpath_local, ignore_errors=True)
        return code

    def _storage_failed(self, reason: str) -> None:
        """Latch this worker blocked: it submits and requeues nothing from here on, whatever else happens."""
        self.spawner.blocked = True
        self.journal.write("storage-failed", reason=reason)

    def _work(self) -> int:
        idle_since = None
        while True:
            if self._stop.is_set():
                return 0
            view = queue.view(self.pool, self._seen)
            if plan.advance(self.pool, view):
                continue
            claimed = self._claim(view)
            if claimed is not None:
                idle_since = None
                code = self._run_trial(*claimed)
                if code is not None:
                    return code
                continue
            # nothing claimable: is the pool done, is what remains in other hands, or is it beyond any worker?
            with self._lock:
                rendering = self.render is not None
            if not rendering:
                outlook = view.outlook()
                if outlook != "covered":
                    self.journal.write("no-work", outlook=outlook)
                    return 0
                idle_since = idle_since or time.time()
                if time.time() - idle_since >= config.IDLE_EXIT_S:
                    self.journal.write("no-work", outlook="covered")
                    return 0
            self._stop.wait(config.HEARTBEAT_INTERVAL_S)

    def _claim(self, view: queue.View):
        """Claim one trial: (trial, token, its state as it was, its checkpoint dir), or None. Resumable trials
        first, then a trial whose owner's execution has verifiably ended (resumable too), then new ones -- each in
        queue order."""
        for trial in view.claimable(started=True):
            if (got := queue.claim(self.pool, trial, self.ident)) is not None:
                return self._hold(trial, *got)
        for trial, state in view.owned():
            if state["owner"]["exec"]["exec_id"] != self.ident["exec_id"]:
                got = queue.recover(self.pool, trial, self.ident, self.scheduler)
                if not isinstance(got, str):
                    self.journal.write("recovered", trial=trial.key, previous=state["owner"]["exec"])
                    return self._hold(trial, *got)
        for trial in view.claimable(started=False):
            if (got := queue.claim(self.pool, trial, self.ident)) is not None:
                return self._hold(trial, *got)
        return None

    def _hold(self, trial, token, prev):
        dpath_chkpt = (cr._dpath_coord(cr._dpath_phase(*trial[:3]), *trial[3:6]) / "_trial" / str(trial.n)
                       / "chkpts/in_progress")
        with self._lock:
            self.owned[trial] = token
            self.current = (trial, token, dpath_chkpt)
            self._verified = prev["progress"]
        return trial, token, prev, dpath_chkpt

    def _run_trial(self, trial, token, prev, dpath_chkpt) -> int | None:
        """Run a claimed trial to an ending (module docstring). Returns the exit code to leave with, or None to go
        on to the next trial."""
        launch = plan.launch(self.pool, trial)
        if cr._check_trial_completion(launch.dpath_trial):  # complete on disk: its last owner got that far, the pool never heard
            return self._finish(trial, token, launch, attempted=False)
        progress = chkpt.progress(dpath_chkpt)
        stalled, kinds, stderr = prev["stalled"], list(prev["crash_kinds"]), "the trial's owner ended without the trial advancing"
        if progress > prev["progress"]:
            stalled = 0
            self.pool.restore_budget(self.cfg.continuation_budget)
        elif prev["status"] == "owned" and prev["owner"]["launched"] and not prev["owner"]["advanced"]:
            # an attempt that died with its owner, having got nowhere (one that had advanced -- its owner's heartbeat
            # put that on record, progress included -- is no strike)
            stalled += 1
            kinds.append("other")
        def record() -> dict:  # the trial's retry record as it stands when asked for
            return {"started": True, "progress": max(progress, prev["progress"]), "stalled": stalled, "crash_kinds": kinds}
        while True:
            if stalled > launch.max_retries:
                failure = {"ram": "RAM", "vram": "VRAM", "other": "Other"}[kinds[0]] if len(set(kinds)) == 1 else "Mixed"
                cr._log_trial_error(dpath_trial=launch.dpath_trial, idx_trial=launch.idx_trial, n_trials=launch.n_trials,
                                    dataset=trial.dataset, arm=trial.arm, coord=trial.coord,
                                    exc=subprocess.CalledProcessError(1, self.driver, stderr=stderr), failure=failure)
                return self._release(trial, token, "failed", record())
            if self._stop.is_set():  # leaving: nothing is (re)launched
                self._release(trial, token, "available", record())
                return 0
            self._verified = record()["progress"]  # where this attempt starts: a beat marks it advanced only past that
            if queue.fenced(self.pool, trial, token, lambda state: (state.update(record()), state["owner"].update(launched=True, advanced=False))) is not True:
                # not (verifiably) this worker's: not launched -- and handed back, in case it is this worker's on record
                self.journal.write("claim-unconfirmed", trial=trial.key)
                return self._release(trial, token, "available", record())
            plan.write_manifest(self.pool, *trial[:3])
            self.journal.write("launch", trial=trial.key, progress=progress, stalled=stalled)
            self.scheduler.charge()
            self._clock_in(cr._dpath_phase(*trial[:3]))
            outcome, kind, stderr = self._attempt(launch)
            if outcome == "unsafe":
                self.journal.write("claim-kept", trial=trial.key, why="a process of the trial may still be writing")
                return 1
            with self._lock:
                if trial not in self.owned:  # taken over while it ran (_lost ended the attempt): it is not this worker's to account for
                    self.current = None
                    return None
            reached = chkpt.progress(dpath_chkpt)
            advanced, progress = reached > progress, max(progress, reached)
            if advanced:
                stalled = 0
                self.pool.restore_budget(self.cfg.continuation_budget)
            if outcome == "complete":
                return self._finish(trial, token, launch, attempted=True)
            if outcome == "stopped":
                self._release(trial, token, "available", record())
                return 0
            if outcome == "storage":
                self._storage_failed(f"trial {trial.key} failed on a full disk or an exceeded quota")
                self._release(trial, token, "available", record())
                return stop.EXIT_STORAGE
            kinds.append(kind)
            stalled += 0 if advanced else 1
            self.journal.write("crash", trial=trial.key, kind=kind, advanced=advanced, stalled=stalled, allowed=launch.max_retries)

    def _clock_in(self, dpath_phase: Path) -> None:
        """(before a trial's launch) Keep the time this session spent elsewhere out of the phase's duration. A phase's
        duration (phase_metadata.json) is accumulated by its trials' checkpoint stamps, each adding the time since its
        own session's last (utils.train.ArtifactManager.update_campaign_time over time.pkl) -- right while this
        worker's trials of the phase run back to back. When the launch before this one was not of this phase --
        another phase's trial, or none yet: the session's first -- this session's clock on the phase is started from
        now (campaign_runner._start_clock). The other sessions' clocks on it are theirs: the duration adds up what
        each spent."""
        if dpath_phase != self._clock_phase:
            cr._start_clock(dpath_phase)
        self._clock_phase = dpath_phase

    def _attempt(self, launch: plan.Launch) -> tuple[str, str | None, str | None]:
        """One launch of the trial's driver, waited out: (outcome, crash kind, crash stderr), outcome 'complete' |
        'stopped' | 'storage' | 'crash' by the driver's exit code -- or 'unsafe' when the driver is gone but
        something it started could not be confirmed gone."""
        fpath_cfg, fpath_result = self.dpath_local / "cfg.json", self.dpath_local / "result.json"
        fpath_cfg.write_text(json.dumps(launch.cfg_dict))
        fpath_result.unlink(missing_ok=True)
        self._proc = subprocess.Popen([*self.driver, str(fpath_cfg), str(fpath_result)],
                                      env={**os.environ, stop.ENV_STOP_FILE: str(self.fpath_stop)})
        returncode = self._proc.wait()
        self._proc = None
        if not self._training_gone():
            return "unsafe", None, None
        if returncode == 0:
            return "complete", None, None
        if returncode == stop.EXIT_STOPPED:
            return "stopped", None, None
        if returncode == stop.EXIT_STORAGE:
            return "storage", None, None
        try:
            result = load_json(fpath_result)
        except (OSError, ValueError):
            result = {"kind": "other", "stderr": f"the trial's driver exited with code {returncode} and left no report"}
        return "crash", result["kind"], result["stderr"]

    def _training_gone(self, grace: float = 30.0) -> bool:
        """Whether nothing of a trial is left running under this worker: every descendant process other than its
        own scheduler clients and the render is a trial's (a driver that died leaves its subtree to this process:
        run). Anything found is killed; False if something is still there after `grace` seconds.

        The supervisor thread starts scheduler clients, and the render starts processes of its own, while this
        looks. So the descendants are listed ONCE, and what to spare is read after: the clients under the
        scheduler's lock, which a client is started and registered under (none is listed unregistered), and the
        render's subtree last (what it starts meanwhile is at worst missing from the listing, never from the
        spared)."""
        deadline = time.time() + grace
        while True:
            with self._lock:
                render = self.render
            with self.scheduler.pids_lock:
                procs = psutil.Process().children(recursive=True)
                spare = set(self.scheduler.pids)
            if render is not None:
                try:
                    spare |= {render[0].pid, *(child.pid for child in psutil.Process(render[0].pid).children(recursive=True))}
                except psutil.NoSuchProcess:
                    pass
            procs = [proc for proc in procs if proc.pid not in spare]
            if not procs:
                return True
            if time.time() >= deadline:
                return False
            for proc in procs:
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(procs, timeout=2)

    def _finish(self, trial, token, launch: plan.Launch, attempted: bool) -> int | None:
        """A trial whose process finished: completion is recorded first -- and with it whether a post-trial render
        is owed (campaign_runner._mark_trial_complete) -- then its checkpoints go (a death in between costs disk,
        not the trial), then the render, one in flight per worker, so an earlier one is waited out before this one
        starts. `attempted`: this worker's own attempt just completed it, which restores the pool's continuation
        budget. A trial found complete at its claim -- released with its render still owed, cut off with it by a
        takedown of an earlier chain, or its owner gone before the pool heard -- does not: its completion was
        counted when it happened, and counted again at every such claim, a render that never gets done would keep
        the chain replacing itself for good."""
        if attempted:
            cr._mark_trial_complete(launch.dpath_trial)
            self.pool.restore_budget(self.cfg.continuation_budget)
        cr._remove_chkpts(launch.dpath_trial)
        with self._lock:
            self.current = None
        if not cr._render_owed(launch.dpath_trial):
            return self._release(trial, token, "complete", {"started": True})
        while True:  # the earlier render, if any, ends first (the supervisor releases its trial)
            with self._lock:
                if self.render is None:
                    break
            if self._stop.wait(min(1.0, config.HEARTBEAT_INTERVAL_S)):
                self._release(trial, token, "available", {"started": True})  # its render is still owed: whoever claims it next runs it
                return 0
        proc = cr._spawn_render(*trial[:3], (trial.dataset, trial.arm, trial.coord, launch.cfg_dict["seed"]))
        queue.fenced(self.pool, trial, token, lambda state: state["owner"].update(stage="render"))
        with self._lock:
            self.render = (proc, trial, token)
        plan.write_manifest(self.pool, *trial[:3])
        self.journal.write("trained", trial=trial.key, render=proc.pid)
        return None

    def _release(self, trial, token, status: str, record: dict) -> None:
        """End this worker's claim on a trial. A release of unknown outcome (the trial's lock or state couldn't be
        had) is tried again until it is applied or refused: until then the trial may still be this worker's on
        record, so it stays owned -- stamped by the heartbeats -- and no other trial is taken. A worker that is
        leaving doesn't wait: the trial is left owned for _leave to release."""
        while (released := queue.release(self.pool, trial, token, status, **record)) is None:
            if self._stop.wait(config.HEARTBEAT_INTERVAL_S):
                break
        with self._lock:
            if released is not None:
                self.owned.pop(trial, None)
            self.current = None
        plan.write_manifest(self.pool, *trial[:3])
        self.journal.write("released", trial=trial.key, status=status, applied=released, **record)

    def _leave(self, supervisor: threading.Thread) -> None:
        """The way out, whatever led to it: end a driver that is still up, make sure nothing of a trial is left
        running, end the render, release what this worker still holds -- unless something could still write under
        it -- and only then settle the continuation."""
        self.spawner.leaving = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        safe = self._training_gone()
        with self._lock:
            render, owned = self.render, dict(self.owned)
            self.render = None  # ended here, so not the supervisor's to record complete (_reap_render)
        if render is not None:
            self._end_render(render[0])
        if safe:
            for trial, token in owned.items():
                # an owed render counts as unfinished: its trial is complete on disk, and whoever claims it next renders it
                status = "complete" if render is not None and render[1] == trial and render[0].returncode == 0 else "available"
                try:
                    queue.release(self.pool, trial, token, status, started=True)
                except OSError as e:
                    self.journal.write("release-failed", trial=trial.key, error=repr(e))
        else:
            self.journal.write("claims-kept", trials=[trial.key for trial in owned], why="a process of a trial may still be writing")
        self._done.set()
        if supervisor.is_alive():
            supervisor.join()
        if self._stop.is_set() and self._continue and safe:
            self.spawner.depart(self.cfg, self._needed, self.deadline)
