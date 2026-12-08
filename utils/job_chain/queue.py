"""
The pool's work queue: every trial of the published phases (utils.job_chain.plan) in one fixed order, each with a
control dir that says who -- if anyone -- owns it.

    trials/CAMP/STUDY/PHASE/DATASET/ARM/COORD/TRIAL_IDX/
        .lock         every transition of the trial happens under this flock
        state.json    status / owner / dropped / the trial's persistent retry record
        heartbeat     its mtime is the owner's last sign of life

A trial's status is one of
    available   nobody owns it; claimable. `started` tells a trial that has run before (resumable) from a new one
    owned       `owner` holds the claim: {token, exec, stage, launched, advanced} -- launched: it has started an
                attempt at the trial; advanced: that attempt's committed checkpoint has been verified further along
                than it started from
    complete    done, post-trial render included
    failed      out of no-progress retries, for the life of this pool (a new session of it does not get a fresh
                allowance; the next chain's pool does, as a relaunch of campaign_runner does)
and work that is none of these -- a phase whose prerequisite phase isn't complete -- is not in the queue yet
(View.blocked). `dropped`, beside the status: the plan about to replace the published one has no such trial (its
study's yaml was edited: plan._replan) -- nobody claims it any more, and an owner it has carries on to its own
release, which that plan waits for.

Ownership. A claim is made, and every later change to the trial is applied, inside the trial's flock after
re-reading its state there: the lock is what closes the gap between checking and writing, the unique token what an
owner is recognized by. An owner that has been replaced can therefore do nothing to the trial any more -- its
heartbeat, release, completion all find another token and are refused (fenced). A trial whose state can't be read,
or whose lock can't be had, is UNKNOWN: skipped, never taken.

Recovery. An owned trial changes hands without its owner's cooperation only when (1) its heartbeat is stale AND
(2) the scheduler confirms the owner's EXECUTION has ended (utils.job_chain.sched.Scheduler.execution_state: the
job id together with its restart count, since a requeued job keeps its id) AND (3) inside the trial's lock, the
trial is still owned under the very token that evidence was gathered for. A stale heartbeat alone, a missing file,
or a scheduler that can't say, never is enough: the trial stays its owner's (quarantined, for the record).
"""

from functools import wraps
from pathlib import Path
from typing import NamedTuple
import os
import time
import uuid

from utils.job_chain import config
from utils.job_chain.store import LockTimeout, LOCK_TIMEOUT_S, Pool, flock
from utils.stop import storage_full
from utils.utils import load_json, save_json, tmp_fpath


class Trial(NamedTuple):
    """A trial's stable identity: the same seven values name its artifacts dir and its control dir (`n`: its seed's
    1-based index in the phase's seed sweep, as in the artifacts' _trial/TRIAL_IDX)."""
    campaign: str
    study: str
    phase: str
    dataset: str
    arm: str
    coord: str
    n: int

    @property
    def key(self) -> str:
        return "/".join(map(str, self))


def dpath_ctl(pool: Pool, trial: Trial) -> Path:
    return pool.dpath_trials.joinpath(*map(str, trial))

def _or_unknown(fn):
    """(for what is done to a trial under its lock) `fn`'s answer, or None -- UNKNOWN -- when the lock was not had
    in time or the filesystem failed under it. A full disk is not a None: it raises."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except LockTimeout:
            return None
        except OSError as e:
            if storage_full(e):
                raise
            return None
    return wrapped

def init_trial(pool: Pool, trial: Trial, complete: bool, started: bool, progress: int) -> None:
    """(planning, BEFORE the plan naming the trial is published) Create the trial's control dir. Safe to repeat
    after a planner died midway, and for a trial an earlier plan of the pool already had: the lock and heartbeat
    files are created without ever replacing an existing one, and state.json is published by hard link, which the
    server refuses if a state is already there.
    `progress`: the trial's committed training position as the pool finds it (utils.chkpt.progress: where an
    earlier chain left it; -1 with no checkpoint) -- what an attempt has to get past to count as progress under
    this pool."""
    dpath = dpath_ctl(pool, trial)
    dpath.mkdir(parents=True, exist_ok=True)
    for name in (".lock", "heartbeat"):
        os.close(os.open(dpath / name, os.O_CREAT | os.O_RDWR, 0o644))
    fpath = dpath / "state.json"
    fpath_tmp = tmp_fpath(fpath)
    state = {"status": "complete" if complete else "available", "owner": None, "dropped": False, "started": started,
             "progress": progress, "stalled": 0, "crash_kinds": [], "quarantine": None}
    save_json(state, fpath_tmp)
    try:
        os.link(fpath_tmp, fpath)
    except FileExistsError:
        # a trial the pool has had before. One an earlier plan dropped (mark), planned again now -- an item taken out
        # of the study's yaml and put back -- starts over: its record is of artifacts that were deleted with it.
        # Any other keeps the state it has
        with flock(dpath / ".lock"):
            if load_json(fpath)["dropped"]:
                os.replace(fpath_tmp, fpath)
    finally:
        fpath_tmp.unlink(missing_ok=True)

@_or_unknown
def mark(pool: Pool, trial: Trial, dropped: bool) -> dict | None:
    """(planning) Put on the trial's record whether the plan about to replace the published one drops it. A dropped
    trial is claimed by nobody from then on, whatever its status. Returns the trial's state, None when it can't be
    had (unknown: for the planner, as good as owned)."""
    dpath = dpath_ctl(pool, trial)
    with flock(dpath / ".lock", timeout=LOCK_TIMEOUT_S):
        state = read_state(pool, trial)
        if state is not None and state["dropped"] != dropped:
            state["dropped"] = dropped
            save_json(state, dpath / "state.json")
        return state

def read_state(pool: Pool, trial: Trial) -> dict | None:
    """The trial's state.json, None when it can't be read (UNKNOWN: not permission for anything)."""
    try:
        return load_json(dpath_ctl(pool, trial) / "state.json")
    except (OSError, ValueError):
        return None

def heartbeat_age(pool: Pool, trial: Trial) -> float | None:
    """Seconds since the trial's owner last stamped it, None when that can't be read. The file is opened first:
    an open revalidates this client's view of it, where a bare stat can answer from a stale attribute cache."""
    try:
        fd = os.open(dpath_ctl(pool, trial) / "heartbeat", os.O_RDONLY)
    except OSError:
        return None
    try:
        return time.time() - os.fstat(fd).st_mtime
    finally:
        os.close(fd)

@_or_unknown
def claim(pool: Pool, trial: Trial, ident: dict, expect: str | None = None) -> tuple[str, dict] | None:
    """Try to become the trial's owner: (the new ownership token, the trial's state as it was), or None (a full
    disk under the write is not a None: it raises, as it does out of fenced).
    `expect` None is an ordinary claim -- the trial must be available, and not dropped. `expect` = an owner's token is the last
    step of a recovery (recover): it succeeds only if the trial is still owned under exactly that token. Either
    way the decision is made inside the trial's lock, on the state as read there."""
    dpath = dpath_ctl(pool, trial)
    with flock(dpath / ".lock", timeout=LOCK_TIMEOUT_S):
        prev = read_state(pool, trial)
        if prev is None:
            return None
        if expect is None:
            if prev["status"] != "available" or prev["dropped"]:
                return None
        elif prev["status"] != "owned" or prev["owner"]["token"] != expect:
            return None
        token = uuid.uuid4().hex
        owner = {"token": token, "exec": ident, "stage": "train", "launched": False, "advanced": False}
        os.utime(dpath / "heartbeat")  # before the claim is written: nothing can fail between that and its return
        save_json({**prev, "status": "owned", "owner": owner, "quarantine": None}, dpath / "state.json")
        return token, prev

@_or_unknown
def fenced(pool: Pool, trial: Trial, token: str, mutate, save: bool = True) -> bool | None:
    """One change to a trial by the owner holding `token`: inside the trial's lock, re-read the state and run
    `mutate(state)` only if the trial is still owned under that token (then write the state back, unless `save`
    is off). True: applied. False: REFUSED -- the trial is no longer that owner's, and nothing was touched. None:
    unknown -- the lock or the state couldn't be had, or the write failed; nothing was changed."""
    dpath = dpath_ctl(pool, trial)
    with flock(dpath / ".lock", timeout=LOCK_TIMEOUT_S):
        state = read_state(pool, trial)
        if state is None:
            return None
        if state["status"] != "owned" or state["owner"]["token"] != token:
            return False
        mutate(state)
        if save:
            save_json(state, dpath / "state.json")
        return True

def heartbeat(pool: Pool, trial: Trial, token: str) -> bool | None:
    """Stamp the trial as alive, as its owner (fenced). False tells an owner it has been replaced."""
    return fenced(pool, trial, token, lambda state: os.utime(dpath_ctl(pool, trial) / "heartbeat"), save=False)

def release(pool: Pool, trial: Trial, token: str, status: str, **changes) -> bool | None:
    """End the claim held under `token`, leaving the trial `status` ('available' | 'complete' | 'failed') with
    `changes` applied to its record (fenced: an obsolete owner's release changes nothing)."""
    return fenced(pool, trial, token, lambda state: state.update(changes, status=status, owner=None))

def recover(pool: Pool, trial: Trial, ident: dict, scheduler) -> tuple[str, dict] | str:
    """Try to take over a trial another execution owns (module docstring: Recovery). Returns (token, the state as
    it was) on success, else the verdict that stopped it -- 'unknown', 'not-owned', 'live' (its heartbeat is not
    stale), 'running' / 'unconfirmed' (stale, but the scheduler shows its owner alive / can't confirm it ended:
    the trial is quarantined, not taken), or 'lost' (the claim changed while the evidence was being gathered).
    The scheduler is asked outside the trial's lock; what it confirms -- that one execution has ended -- stays
    true, so the lock only has to establish that the owner is still that execution."""
    state = read_state(pool, trial)
    if state is None:
        return "unknown"
    if state["status"] != "owned":
        return "not-owned"
    age = heartbeat_age(pool, trial)
    if age is None:
        return "unknown"
    if age <= config.HEARTBEAT_STALE_S:
        return "live"
    token = state["owner"]["token"]
    evidence = scheduler.execution_state(state["owner"]["exec"], ident)
    if evidence != "terminal":
        verdict = "running" if evidence == "running" else "unconfirmed"
        if state["quarantine"] is None:
            fenced(pool, trial, token, lambda st: st.update(quarantine={"at": time.time(), "reason": verdict, "by": ident}))
        return verdict
    return claim(pool, trial, ident, expect=token) or "lost"


class View(NamedTuple):
    """One reading of the queue. `trials`: every trial of the published phases with its state (None: unknown), in
    queue order -- studies in the order the pool started them (the campaign queue's: campaign_runner._queue_entries),
    phases in study order, a phase's trials in its plan's launch order.
    `phases`: (study index, campaign, study, phase, final) per published phase, final None | 'complete' |
    'incomplete' (closed out with failed trials).
    `blocked`: (study index, phase) per phase not published yet -- its prerequisite phase isn't complete, so
    its trials are not claimable work (nor, past screening, even known).
    `stale`: {(campaign, study, phase): 'replan' | 'dropping'} for the published phases whose plan is no longer the one to
    run -- 'replan': it has to be derived again (the study's yaml, or an earlier phase's results, changed);
    'dropping': it has been, and the new plan waits for trials it drops to leave their owners' hands (plan._replan).
    `behind`: the published (campaign, study, phase)s behind an earlier phase of their study that is not closed out
    complete under a current plan -- one reopened by an edit: their plans are to follow from its results."""
    trials: list
    phases: list
    blocked: list
    stale: dict
    behind: set

    def claimable(self, started: bool | None = None) -> list[Trial]:
        """The trials a worker may take, in claim order: those that have run before (resumable) first, then new
        ones, each group in queue order. Never random. `started`: just the one group. Not claimable: a trial the
        coming plan drops, and the trials of a phase whose plan has yet to be derived again -- its own ('replan'),
        or after an earlier phase's results (`behind`)."""
        avail = [(trial, state) for trial, state in self.trials
                 if state is not None and state["status"] == "available" and not state["dropped"]
                 and trial[:3] not in self.behind and self.stale.get(trial[:3]) != "replan"]
        groups = {flag: [trial for trial, state in avail if state["started"] is flag] for flag in (True, False)}
        return groups[True] + groups[False] if started is None else groups[started]

    def owned(self) -> list[tuple[Trial, dict]]:
        return [(trial, state) for trial, state in self.trials if state is not None and state["status"] == "owned"]

    def due(self) -> list[tuple[int, str, str]]:
        """The phase transitions waiting on a planner (plan.advance), (study index, phase, 'finalize' | 'replan'
        | 'publish'): a published phase whose trials have all ended (complete or failed) and that isn't closed out
        yet; a published phase whose plan is stale, once the phases before it are closed out complete under current
        plans -- and, where the new plan is waiting on dropped trials, once none of those is owned (or unknown);
        and each study's next phase once every phase before it is closed out complete under a current plan."""
        ended, held = {}, set()  # (campaign, study, phase) -> every trial of it is complete or failed; those with a dropped trial still in an owner's hands
        for trial, state in self.trials:
            key = trial[:3]
            ended[key] = ended.get(key, True) and state is not None and state["status"] in ("complete", "failed")
            if state is None or (state["dropped"] and state["status"] == "owned"):
                held.add(key)
        finalize, replan, unfinished = [], [], set()
        for idx, camp_name, study_name, phase, final in self.phases:
            key = (camp_name, study_name, phase)
            if key in self.stale:
                if key not in self.behind and (self.stale[key] == "replan" or key not in held):
                    replan.append((idx, phase, "replan"))
            elif final is None and ended.get(key, True):
                finalize.append((idx, phase, "finalize"))
            if final != "complete" or key in self.stale:
                unfinished.add(idx)
        nxt = {}
        for idx, phase in self.blocked:  # in study order: a study's first unpublished phase is its next
            nxt.setdefault(idx, phase)
        return finalize + replan + [(idx, phase, "publish") for idx, phase in nxt.items() if idx not in unfinished]

    def outlook(self) -> str:
        """What a worker that found nothing claimable is looking at: 'complete' -- every phase of every started
        study is published and closed out complete under a current plan: nothing is left of them; 'covered' --
        unfinished work exists but is in hand (owned by others, of unknown state, available again by now, or a
        transition a planner is about to make); 'stuck' -- neither: what remains is failed trials (or what is
        blocked behind them), which no worker can advance."""
        if not self.blocked and not self.stale and all(final == "complete" for *_, final in self.phases):
            return "complete"
        if self.due() or self.claimable() or any(state is None or state["status"] == "owned" for _, state in self.trials):
            return "covered"
        return "stuck"


def view(pool: Pool, seen: dict | None = None) -> View:
    """Read the queue: queue.json, then every listed trial's state. `seen`: {'rev', 'complete'} -- the trial keys the
    caller has already seen complete under the queue's revision `rev`: a complete trial stays complete for as long
    as no plan is replaced (which is what moves the revision on: plan._replan), so its state is not read again (the
    set is added to, and started over at a new revision)."""
    q = load_json(pool.fpath_queue)
    if seen is not None and seen["rev"] != q["rev"]:
        seen["rev"], seen["complete"] = q["rev"], set()
    trials, phases, blocked, stale, behind = [], [], [], {}, set()
    for idx, entry in enumerate(q["studies"]):
        current = True  # every phase of the study so far is closed out complete, under a current plan
        for phase, published in entry["phases"].items():
            if published is None:
                blocked.append((idx, phase))
                continue
            key = (entry["campaign"], entry["study"], phase)
            phases.append((idx, *key, published["final"]))
            if published["stale"] is not None:
                stale[key] = published["stale"]
            if not current:
                behind.add(key)
            current = current and published["final"] == "complete" and published["stale"] is None
            for dataset, arm, coord, n in published["trials"]:
                trial = Trial(*key, dataset, arm, coord, n)
                if seen is not None and trial.key in seen["complete"]:
                    state = {"status": "complete", "owner": None, "dropped": False}
                else:
                    state = read_state(pool, trial)
                    if seen is not None and state is not None and state["status"] == "complete":
                        seen["complete"].add(trial.key)
                trials.append((trial, state))
    return View(trials, phases, blocked, stale, behind)
