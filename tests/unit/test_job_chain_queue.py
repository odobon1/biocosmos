"""
Job chain: the shared queue and exclusive trial ownership (utils/job_chain/{store,queue,plan}.py), against
synthetic trials, test-owned processes and a fake scheduler (tests/unit/job_chain_fakes.py). Nothing here trains,
and nothing reaches Slurm.
"""

from pathlib import Path
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time

import pytest
import yaml

if sys.platform == "win32":
    pytest.skip("POSIX-only: flock, fork, signals", allow_module_level=True)

import campaign_runner as cr
import utils.hardware
from tests.unit.job_chain_fakes import FakeSlurm, age_heartbeat, ident, magic, make_pool, set_state
from tests.unit.test_campaign_runner import _stub_campaign_config
from utils.job_chain import plan, queue
from utils.job_chain.queue import Trial
from utils.job_chain.sched import Scheduler
from utils.job_chain.store import Pool, flock
from utils.job_chain.worker import Worker


_FORK = multiprocessing.get_context("fork")

_TRIALS = [("cub", arm, coord, n) for n in (1, 2) for arm in ("sp", "hp") for coord in ("c0", "c1", "c2")]


def _trial(*spec) -> Trial:
    return Trial("camp", "screen", *spec)


@pytest.fixture
def pool(tmp_path) -> Pool:
    """A pool of 12 synthetic screening trials, all available and new."""
    return make_pool(tmp_path / "pool", {"camp": {"screen": _TRIALS}})


@pytest.fixture
def slurm(tmp_path, monkeypatch) -> FakeSlurm:
    return FakeSlurm(tmp_path / "slurm", monkeypatch)


# ---------------------------------------------------------------------------------------------------------------
# exclusive ownership
# ---------------------------------------------------------------------------------------------------------------

def _claim_all(dpath_pool, job, barrier, fpath_out) -> None:
    pool = Pool(dpath_pool)
    seen = queue.view(pool).claimable()
    barrier.wait()  # every process has read the queue while all of it was available: now they all go for all of it
    won = [trial.key for trial in seen if queue.claim(pool, trial, ident(job)) is not None]
    Path(fpath_out).write_text(json.dumps([len(seen), won]))

def test_every_trial_goes_to_exactly_one_of_several_claiming_processes(pool, tmp_path) -> None:
    barrier = _FORK.Barrier(8)
    procs = [_FORK.Process(target=_claim_all, args=(pool.dpath, str(job), barrier, tmp_path / f"won{job}")) for job in range(8)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
        assert proc.exitcode == 0
    results = [json.loads((tmp_path / f"won{job}").read_text()) for job in range(8)]
    assert sum(n_tried for n_tried, _ in results) == 8 * len(_TRIALS)  # 96 claims attempted on 12 trials...
    won = [key for _, keys in results for key in keys]
    assert sorted(won) == sorted(_trial(*spec).key for spec in _TRIALS)  # ...each trial won exactly once, none missed
    assert all(state["status"] == "owned" for _, state in queue.view(pool).trials)

def _churn(dpath_pool, job, n_rounds, fpath_out) -> None:
    """Claim, 'work' and release whatever is claimable, round after round. The work is a file created exclusively
    in the trial's control dir and removed again: two owners at once would collide on it."""
    pool = Pool(dpath_pool)
    claims = collisions = 0
    for _ in range(n_rounds):
        for trial in queue.view(pool).claimable():
            got = queue.claim(pool, trial, ident(job))
            if got is None:
                continue
            claims += 1
            fpath = queue.dpath_ctl(pool, trial) / "in_use"
            try:
                os.close(os.open(fpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                collisions += 1
            else:
                time.sleep(0.001)
                os.unlink(fpath)
            assert queue.release(pool, trial, got[0], "available", started=True) is True
    Path(fpath_out).write_text(json.dumps([claims, collisions]))

def test_a_trial_never_has_two_owners_under_claim_release_churn(pool, tmp_path) -> None:
    procs = [_FORK.Process(target=_churn, args=(pool.dpath, str(job), 25, tmp_path / f"churn{job}")) for job in range(6)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(300)
        assert proc.exitcode == 0
    results = [json.loads((tmp_path / f"churn{job}").read_text()) for job in range(6)]
    assert sum(claims for claims, _ in results) >= 1_000  # plenty of contended claims...
    assert sum(collisions for _, collisions in results) == 0  # ...and never two owners of one trial
    assert all(state["status"] == "available" and state["owner"] is None for _, state in queue.view(pool).trials)

def test_claim_order_is_resumable_trials_first_then_new_ones_in_queue_order(pool) -> None:
    for spec in (_TRIALS[7], _TRIALS[3]):  # two trials that have run before, deep in the queue
        set_state(pool, _trial(*spec), started=True)
    set_state(pool, _trial(*_TRIALS[0]), status="complete")
    set_state(pool, _trial(*_TRIALS[1]), status="failed")

    order = queue.view(pool).claimable()

    assert order[:2] == [_trial(*_TRIALS[3]), _trial(*_TRIALS[7])]  # resumable first, in queue order
    assert order[2:] == [_trial(*spec) for i, spec in enumerate(_TRIALS) if i not in (0, 1, 3, 7)]  # then the new ones
    assert queue.view(pool).claimable() == order  # the same every time: nothing random

def test_a_claim_is_refused_for_anything_but_an_available_trial(pool) -> None:
    trial = _trial(*_TRIALS[0])
    token, prev = queue.claim(pool, trial, ident("1"))
    assert prev["status"] == "available"
    assert queue.claim(pool, trial, ident("2")) is None  # owned
    assert queue.release(pool, trial, token, "complete") is True
    assert queue.claim(pool, trial, ident("2")) is None  # complete
    set_state(pool, _trial(*_TRIALS[1]), status="failed")
    assert queue.claim(pool, _trial(*_TRIALS[1]), ident("2")) is None  # failed

@pytest.mark.parametrize("damage", ["state missing", "state unreadable", "lock missing"])
def test_missing_or_unreadable_metadata_is_unknown_and_never_claimable(pool, damage) -> None:
    trial = _trial(*_TRIALS[0])
    dpath = queue.dpath_ctl(pool, trial)
    if damage == "state missing":
        (dpath / "state.json").unlink()
    elif damage == "state unreadable":
        (dpath / "state.json").write_text('{"status": "avail')
    else:
        (dpath / ".lock").unlink()

    assert queue.claim(pool, trial, ident("1")) is None
    if damage.startswith("state"):
        assert queue.read_state(pool, trial) is None
        assert trial not in queue.view(pool).claimable()
        assert queue.view(pool).outlook() == "covered"  # not 'complete', not 'stuck': unknown work is not finished work

def test_nothing_reproduces_on_an_unreadable_budget(pool) -> None:
    pool.fpath_budget.write_text("")

    assert pool.reserve()[0] is False

def test_planning_twice_never_replaces_a_trials_state_or_lock(pool) -> None:
    # a planner that died mid-publication is redone by the next: the redo must not reset a trial's state, nor
    # replace the lock file a holder may be locking
    trial = _trial(*_TRIALS[0])
    token, _ = queue.claim(pool, trial, ident("1"))
    inode = os.stat(queue.dpath_ctl(pool, trial) / ".lock").st_ino

    queue.init_trial(pool, trial, complete=False, started=False, progress=-1)

    assert queue.read_state(pool, trial)["owner"]["token"] == token
    assert os.stat(queue.dpath_ctl(pool, trial) / ".lock").st_ino == inode
    assert sorted(p.name for p in queue.dpath_ctl(pool, trial).iterdir()) == [".lock", "heartbeat", "state.json"]


# ---------------------------------------------------------------------------------------------------------------
# fencing: an obsolete owner
# ---------------------------------------------------------------------------------------------------------------

def test_an_obsolete_owner_can_neither_stamp_release_nor_complete_a_trial_that_was_taken_over(pool, slurm) -> None:
    trial, scheduler = _trial(*_TRIALS[0]), Scheduler(pool)
    old_job = slurm.add(pool.job_name, "COMPLETED")
    old_token, _ = queue.claim(pool, trial, ident(old_job))
    age_heartbeat(pool, trial, 60)
    new_token, prev = queue.recover(pool, trial, ident(slurm.add(pool.job_name)), scheduler)
    assert prev["owner"]["token"] == old_token

    # the old owner's delayed cleanup -- as if it woke up after being given up for dead
    assert queue.heartbeat(pool, trial, old_token) is False
    assert queue.release(pool, trial, old_token, "available") is False
    assert queue.release(pool, trial, old_token, "complete") is False
    assert queue.fenced(pool, trial, old_token, lambda state: state.update(stalled=99)) is False

    state = queue.read_state(pool, trial)
    assert state["status"] == "owned" and state["owner"]["token"] == new_token and state["stalled"] == 0
    assert queue.heartbeat(pool, trial, new_token) is True
    assert queue.release(pool, trial, new_token, "complete") is True
    assert queue.release(pool, trial, new_token, "available") is False  # and its own release happens once


# ---------------------------------------------------------------------------------------------------------------
# recovery
# ---------------------------------------------------------------------------------------------------------------

def test_a_fresh_heartbeat_is_a_live_owner_whatever_the_scheduler_says(pool, slurm) -> None:
    trial = _trial(*_TRIALS[0])
    queue.claim(pool, trial, ident(slurm.add(pool.job_name, "COMPLETED")))

    assert queue.recover(pool, trial, ident(slurm.add()), Scheduler(pool)) == "live"
    assert slurm.ledger() == []  # not even asked

@pytest.mark.parametrize("scheduler_says", ["running", "squeue fails", "not in queue, accounting empty",
                                            "not in queue, accounting fails", "accounting still shows it running"])
def test_a_stale_heartbeat_alone_never_authorizes_a_takeover(pool, slurm, scheduler_says) -> None:
    trial = _trial(*_TRIALS[0])
    owner_job = slurm.add(pool.job_name, "RUNNING")
    token, _ = queue.claim(pool, trial, ident(owner_job))
    age_heartbeat(pool, trial, 3600)  # stale by any measure
    if scheduler_says == "squeue fails":
        slurm.inject("squeue", "fail")
    elif scheduler_says == "not in queue, accounting empty":
        slurm.set(owner_job, "COMPLETED")
        slurm.inject("sacct", "empty")
    elif scheduler_says == "not in queue, accounting fails":
        slurm.set(owner_job, "COMPLETED")
        slurm.inject("sacct", "fail")
    elif scheduler_says == "accounting still shows it running":
        slurm.update(lambda state: state["jobs"][owner_job].update(state="GONE_FROM_QUEUE"))  # no queue row, no ended state

    verdict = queue.recover(pool, trial, ident(slurm.add()), Scheduler(pool))

    assert verdict == ("running" if scheduler_says == "running" else "unconfirmed")
    state = queue.read_state(pool, trial)
    assert state["status"] == "owned" and state["owner"]["token"] == token  # still its owner's
    assert state["quarantine"]["reason"] == verdict  # ...and on record as stuck, not taken

def test_a_confirmed_dead_owner_is_recovered_and_the_quarantine_cleared(pool, slurm, magic) -> None:
    trial, scheduler = _trial(*_TRIALS[0]), Scheduler(pool)
    owner_job, me = slurm.add(pool.job_name, "RUNNING"), ident(slurm.add(pool.job_name))
    token, _ = queue.claim(pool, trial, ident(owner_job))
    set_state(pool, trial, started=True, progress=500, stalled=1)
    age_heartbeat(pool, trial, 3600)
    assert queue.recover(pool, trial, me, scheduler) == "running"  # alive: quarantined

    slurm.set(owner_job, "TIMEOUT")  # the owner's allocation ends; the queue no longer lists it, accounting does
    age_heartbeat(pool, trial, 3600)
    magic(REPLENISH_INTERVAL_S=0.0)  # a new look at the queue, not the snapshot that showed the owner alive
    new_token, prev = queue.recover(pool, trial, me, Scheduler(pool))

    assert prev["owner"]["token"] == token and (prev["progress"], prev["stalled"]) == (500, 1)  # the record carries over
    state = queue.read_state(pool, trial)
    assert state["owner"]["token"] == new_token and state["owner"]["exec"] == me and state["quarantine"] is None
    assert (state["progress"], state["stalled"], state["started"]) == (500, 1, True)
    assert queue.heartbeat_age(pool, trial) < 5  # the new owner's first stamp

def _recover(dpath_pool, job, fpath_out) -> None:
    pool = Pool(dpath_pool)
    got = queue.recover(pool, _trial(*_TRIALS[0]), ident(job), Scheduler(pool))
    Path(fpath_out).write_text(json.dumps(got if isinstance(got, str) else "won"))

def test_simultaneous_recoveries_of_a_dead_owner_have_exactly_one_winner(pool, slurm, tmp_path) -> None:
    trial = _trial(*_TRIALS[0])
    queue.claim(pool, trial, ident(slurm.add(pool.job_name, "FAILED")))
    age_heartbeat(pool, trial, 3600)
    jobs = [slurm.add(pool.job_name) for _ in range(6)]

    procs = [_FORK.Process(target=_recover, args=(pool.dpath, job, tmp_path / f"rec{job}")) for job in jobs]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(120)
        assert proc.exitcode == 0

    verdicts = [json.loads((tmp_path / f"rec{job}").read_text()) for job in jobs]
    assert verdicts.count("won") == 1
    # a loser found the claim changed under it ('lost'), or -- arriving after the winner's first stamp -- a live owner
    assert set(verdicts) <= {"won", "lost", "live"}
    assert queue.read_state(pool, trial)["owner"]["exec"]["job"] == jobs[verdicts.index("won")]

def test_a_requeued_job_is_told_apart_from_its_earlier_execution(pool, slurm, magic) -> None:
    # a requeue keeps the job id: the owner is the EXECUTION (job id + restart count), not the job
    magic(REPLENISH_INTERVAL_S=0.0)  # every look at the queue is a new snapshot
    trial = _trial(*_TRIALS[0])
    job = slurm.add(pool.job_name, "RUNNING")
    queue.claim(pool, trial, ident(job, restart=0))
    age_heartbeat(pool, trial, 3600)
    other = ident(slurm.add(pool.job_name))

    assert queue.recover(pool, trial, other, Scheduler(pool)) == "running"  # same job, same restart: that execution

    slurm.update(lambda state: state["jobs"][job].update(restart=1, state="COMPLETING"))
    assert queue.recover(pool, trial, other, Scheduler(pool)) == "unconfirmed"  # requeued, but still tearing down
    slurm.set(job, "PENDING")
    got = queue.recover(pool, trial, other, Scheduler(pool))  # requeued and waiting: restart 0 has ended
    assert not isinstance(got, str)
    assert slurm.ledger("sacct") == []  # the queue row was the evidence; accounting was never needed

def test_a_requeued_worker_recovers_its_own_earlier_executions_claim_without_asking_the_scheduler(pool, slurm) -> None:
    trial = _trial(*_TRIALS[0])
    old_token, _ = queue.claim(pool, trial, ident("777", restart=0, exec_id="first"))
    age_heartbeat(pool, trial, 3600)

    got = queue.recover(pool, trial, ident("777", restart=1, exec_id="second"), Scheduler(pool))

    assert not isinstance(got, str) and slurm.ledger() == []  # a job runs one execution at a time: no query needed
    assert queue.release(pool, trial, old_token, "available") is False  # execution 0's late release changes nothing
    # ...but the same execution count is not an earlier execution: a second process of one allocation is never
    # presumed dead by the scheduler's word
    trial2 = _trial(*_TRIALS[1])
    queue.claim(pool, trial2, ident("777", restart=1, exec_id="sibling"))
    age_heartbeat(pool, trial2, 3600)
    assert queue.recover(pool, trial2, ident("777", restart=1, exec_id="second"), Scheduler(pool)) == "running"

def _hold_trial_lock(fpath_lock, fpath_ready) -> None:
    with flock(fpath_lock):
        Path(fpath_ready).touch()
        time.sleep(600)

def test_a_recoverer_dying_at_any_point_leaves_one_owner_and_a_recoverable_trial(pool, slurm, tmp_path, monkeypatch, magic) -> None:
    magic(REPLENISH_INTERVAL_S=0.0)  # every look at the queue is a new snapshot
    trial = _trial(*_TRIALS[0])
    dead_token, _ = queue.claim(pool, trial, ident(slurm.add(pool.job_name, "NODE_FAIL")))
    age_heartbeat(pool, trial, 3600)

    # (1) a recoverer dies INSIDE the transition, holding the trial's lock, before it wrote anything
    holder = _FORK.Process(target=_hold_trial_lock, args=(queue.dpath_ctl(pool, trial) / ".lock", tmp_path / "held"))
    holder.start()
    while not (tmp_path / "held").exists():
        time.sleep(0.01)
    monkeypatch.setattr(queue, "LOCK_TIMEOUT_S", 0.3)
    survivor = ident(slurm.add(pool.job_name))
    assert queue.recover(pool, trial, survivor, Scheduler(pool)) == "lost"  # the lock is busy: nothing is assumed
    assert queue.read_state(pool, trial)["owner"]["token"] == dead_token
    os.kill(holder.pid, signal.SIGKILL)
    holder.join()
    assert queue.read_state(pool, trial)["owner"]["token"] == dead_token  # its death changed nothing...

    # (2) ...and freed the lock: the next recoverer takes over -- and then dies itself, right after taking over
    doomed_job = slurm.add(pool.job_name, "RUNNING")
    doomed_token, _ = queue.recover(pool, trial, ident(doomed_job), Scheduler(pool))
    age_heartbeat(pool, trial, 3600)

    # (3) the trial is the dead recoverer's now: taken from it by the same rule as from anyone, no sooner
    assert queue.recover(pool, trial, survivor, Scheduler(pool)) == "running"
    slurm.set(doomed_job, "CANCELLED")
    age_heartbeat(pool, trial, 3600)
    token, prev = queue.recover(pool, trial, survivor, Scheduler(pool))
    assert prev["owner"]["token"] == doomed_token
    state = queue.read_state(pool, trial)
    assert state["status"] == "owned" and state["owner"]["token"] == token and state["owner"]["exec"] == survivor


# ---------------------------------------------------------------------------------------------------------------
# phases: eligibility, serialized transitions, overlapping runs
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def camp(tmp_path, monkeypatch):
    """campaign_runner pointed at a test-owned tree (artifacts/, config/campaigns/), its frozen snapshot, config
    validation, allocation lookup and refine selection stubbed as tests/unit/test_campaign_runner.py stubs them.
    Returns write(name, **spec): save config/campaigns/<name>.yaml."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path / "artifacts", "config": tmp_path / "config", "imgs": {},
                                      "img_cache": tmp_path / "img_cache", "root": tmp_path})
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config" / "campaigns").mkdir(parents=True)
    _stub_campaign_config(monkeypatch)
    alloc = {"n_gpus": 1, "n_cpus": 4, "ram": 16}
    monkeypatch.setattr(cr, "get_config_train", lambda cfg_dict: None)
    monkeypatch.setattr(cr, "get_slurm_alloc", lambda: alloc)
    monkeypatch.setattr(utils.hardware, "get_slurm_alloc", lambda: alloc)  # prepare pins it for its process: undone here
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "base", ("hp", "cub"): "base"})
    plan._defn.cache_clear()

    def write(name, **spec):
        spec = {"n_trials_screen": 1, "n_trials_refine": None, "trainval": False, "datasets": ["cub"], "baseline_overrides": {},
                "ablation_arms": [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]],
                "hpo_coords": [[{"name": "base"}]], "suffix": None, **spec}
        (tmp_path / "config" / "campaigns" / f"{name}.yaml").write_text(yaml.safe_dump(spec))
    return write

def _complete_on_disk(trial: Trial, launch: plan.Launch, render_owed: bool = False) -> None:
    """What a trial process and its worker leave behind on success: the trial's metadata, marked complete
    (`render_owed`: its post-trial render still to be done)."""
    launch.dpath_trial.mkdir(parents=True, exist_ok=True)
    (launch.dpath_trial / "trial_metadata.json").write_text(json.dumps(
        {"dataset": trial.dataset, "complete": True, "render_owed": render_owed, "killed": False, "runtime": {"trial": "3661.0"},
         "progress": {"epoch": 1, "n_epochs": 35, "n_samps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))

def _run(pool: Pool, trial: Trial, job: str = "1") -> None:
    token, _ = queue.claim(pool, trial, ident(job))
    _complete_on_disk(trial, plan.launch(pool, trial))
    assert queue.release(pool, trial, token, "complete") is True

def test_a_phase_is_published_only_once_the_phase_before_it_is_complete(camp, tmp_path) -> None:
    camp("camp", n_trials_screen=1, n_trials_refine=2, trainval=True)
    pool = plan.prepare("p1", "camp", budget=8, job="1")

    # nothing is planned at prepare: the first worker plans screening, and only screening
    view = queue.view(pool)
    assert view.trials == [] and view.blocked == [(0, "screen"), (0, "refine"), (0, "trainval")]
    assert view.due() == [(0, "screen", "publish")] and view.outlook() == "covered"
    assert plan.advance(pool, view) is True
    view = queue.view(pool)
    screen = [Trial("camp", "screen", "cub", arm, "base", 1) for arm in ("sp", "hp")]
    assert view.claimable() == screen and view.blocked == [(0, "refine"), (0, "trainval")]
    assert view.due() == [] and plan.advance(pool, view) is False  # refine waits on screening: nothing to plan

    # one screening trial complete, the other owned: refine is still blocked, and the work is "covered", not done
    _run(pool, screen[0])
    token, _ = queue.claim(pool, screen[1], ident("2"))
    view = queue.view(pool)
    assert view.claimable() == [] and view.due() == [] and view.outlook() == "covered"

    # the last screening trial completes: screening is closed out, then refine planned over its results
    _complete_on_disk(screen[1], plan.launch(pool, screen[1]))
    queue.release(pool, screen[1], token, "complete")
    view = queue.view(pool)
    assert view.due() == [(0, "screen", "finalize")]
    assert plan.advance(pool, view) is True
    view = queue.view(pool)
    assert view.phases == [(0, "camp", "screen", "complete"), (0, "camp", "refine", None)] and view.blocked == [(0, "trainval")]
    # refine: each pick over seeds 42, 43 -- its screening trial (42) arrives complete, the new seed is claimable
    refine = {trial.key: state["status"] for trial, state in view.trials if trial.phase == "refine"}
    assert refine == {"camp/refine/cub/sp/base/1": "complete", "camp/refine/cub/hp/base/1": "complete",
                      "camp/refine/cub/sp/base/2": "available", "camp/refine/cub/hp/base/2": "available"}
    dpath_refine = tmp_path / "artifacts" / "camp" / "_phase" / "refine"
    assert json.loads((dpath_refine / "phase_metadata.json").read_text())["seeds"] == [42, 43]
    assert "cub/sp/base/2" in (dpath_refine / "manifest.log").read_text(encoding="utf-8")
    assert view.outlook() == "covered"

def test_trial_configs_are_those_the_campaign_runner_builds(camp, monkeypatch) -> None:
    # the pool launches a trial with the very config dict campaign_runner launches that trial with, given the same
    # campaign definition -- the campaign's name apart: the two runners do not share a campaign
    spec = dict(n_trials_screen=2, hpo_coords=[[{"loss.sim": ["cos", "geo"]}]], baseline_overrides={"loss.crit": "xnce"})
    camp("chained", **spec)
    camp("manual", **spec)
    pool = plan.prepare("p1", "chained", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    pooled = {trial.key.removeprefix("chained/"): plan.launch(pool, trial).cfg_dict for trial in queue.view(pool).claimable()}

    manual = {}
    def fake_trial(cfg_dict, spare_render_pid=None):
        manual["/".join(str(v) for v in (cfg_dict["phase"], cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["idx_seed"] + 1))] = cfg_dict
        dpath = cr._dpath_trial(cr._dpath_phase("manual", "screen"), cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["seed"])
        dpath.mkdir(parents=True)
        (dpath / "trial_metadata.json").write_text(json.dumps(
            {"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "1.0"},
             "progress": {"epoch": 1, "n_epochs": 1, "n_samps_seen": 1}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    monkeypatch.setattr(cr, "_run_trial_subprocess", fake_trial)
    assert cr.run_campaign("manual", "manual", None)[0]

    assert list(pooled) == list(manual) and len(pooled) == 8  # the same trials, in the same launch order
    assert {cfg.pop("campaign") for cfg in pooled.values()} == {"chained"} and {cfg.pop("campaign") for cfg in manual.values()} == {"manual"}
    assert pooled == manual

def test_a_failed_trial_closes_its_phase_incomplete_and_blocks_the_next(camp) -> None:
    camp("camp", n_trials_screen=1, n_trials_refine=2)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    good, bad = queue.view(pool).claimable()
    _run(pool, good)
    token, _ = queue.claim(pool, bad, ident("1"))
    queue.release(pool, bad, token, "failed")

    view = queue.view(pool)
    assert view.due() == [(0, "screen", "finalize")]
    assert plan.advance(pool, view) is True

    view = queue.view(pool)
    assert view.phases == [(0, "camp", "screen", "incomplete")] and view.blocked == [(0, "refine")]
    assert view.due() == [] and view.claimable() == []
    assert view.outlook() == "stuck"  # not complete -- and nothing a worker could do about it

def test_an_unfinished_pool_is_not_a_completed_one(camp) -> None:
    camp("camp", n_trials_screen=1)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    first, second = queue.view(pool).claimable()
    _run(pool, first)
    queue.claim(pool, second, ident("2"))
    assert queue.view(pool).claimable() == [] and queue.view(pool).outlook() == "covered"  # the rest is someone else's

    token = queue.read_state(pool, second)["owner"]["token"]
    _complete_on_disk(second, plan.launch(pool, second))
    queue.release(pool, second, token, "complete")
    assert queue.view(pool).outlook() == "covered"  # every trial done, but the phase is not closed out yet
    plan.advance(pool, queue.view(pool))
    assert queue.view(pool).outlook() == "complete"

def test_only_one_planner_at_a_time(camp, tmp_path) -> None:
    camp("camp")
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    holder = _FORK.Process(target=_hold_trial_lock, args=(pool.dpath / ".plan.lock", tmp_path / "held"))
    holder.start()
    try:
        while not (tmp_path / "held").exists():
            time.sleep(0.01)
        view = queue.view(pool)
        assert view.due() and plan.advance(pool, view) is False  # someone else is planning: left to them, not waited on
        assert queue.view(pool).trials == []
    finally:
        os.kill(holder.pid, signal.SIGKILL)
        holder.join()
    assert plan.advance(pool, queue.view(pool)) is True  # a planner that died mid-way is simply redone

def test_what_a_pool_left_unfinished_is_the_next_pools_to_finish(camp) -> None:
    camp("camp", n_trials_screen=2)  # four trials
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    done, *left = queue.view(pool).claimable()
    _run(pool, done)  # the chain completes one trial, and is taken down

    # the next chain is a new pool, planned from the campaign's artifacts: what is complete on disk is not run again
    pool_2 = plan.prepare("p2", "camp", budget=8, job="2")
    plan.advance(pool_2, queue.view(pool_2))
    assert queue.view(pool_2).claimable() == left and queue.read_state(pool_2, done)["status"] == "complete"

def test_a_chain_takes_up_a_campaign_an_earlier_chain_launched_on_another_gpu_count(camp, monkeypatch) -> None:
    camp("camp", n_trials_screen=2)  # four trials
    monkeypatch.setattr(cr.torch.cuda, "device_count", lambda: 2)
    pool = plan.prepare("p1", "camp", budget=8, job="1")  # a chain started in a 2-GPU allocation
    plan.advance(pool, queue.view(pool))  # ...launches the screening phase: recorded at 2 GPUs
    fpath_meta = cr._dpath_phase("camp", "screen") / "phase_metadata.json"
    assert json.loads(fpath_meta.read_text())["n_gpus"] == 2
    done, *left = queue.view(pool).claimable()
    _run(pool, done)

    # a chain's sessions need not have the same number of GPUs: one started on a single GPU plans that phase again
    # and has what is left of it to run; the phase's record stays its first launch's
    monkeypatch.setattr(cr.torch.cuda, "device_count", lambda: 1)
    pool_2 = plan.prepare("p2", "camp", budget=8, job="2")
    assert plan.advance(pool_2, queue.view(pool_2)) is True
    assert queue.view(pool_2).claimable() == left and json.loads(fpath_meta.read_text())["n_gpus"] == 2

def test_a_campaign_belongs_to_the_runner_that_started_it(camp, monkeypatch) -> None:
    camp("chained")
    camp("plain")
    launched = []
    def fake_trial(cfg_dict, spare_render_pid=None):
        launched.append(cfg_dict["campaign"])
        dpath = cr._dpath_trial(cr._dpath_phase(cfg_dict["campaign"], "screen"), cfg_dict["dataset"], cfg_dict["arm"],
                                cfg_dict["coord"], cfg_dict["seed"])
        dpath.mkdir(parents=True)
        (dpath / "trial_metadata.json").write_text(json.dumps(
            {"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "1.0"},
             "progress": {"epoch": 1, "n_epochs": 1, "n_samps_seen": 1}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    monkeypatch.setattr(cr, "_run_trial_subprocess", fake_trial)

    # a campaign a chain started is the chain's to finish: campaign_runner refuses it, and launches nothing of it
    pool = plan.prepare("p1", "chained", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    assert json.loads((cr._dpath_campaign("chained") / "campaign_metadata.json").read_text())["runner"] == "job_chain_runner"
    with pytest.raises(SystemExit, match="'chained' was started with python -m job_chain_runner: python -m campaign_runner can't"):
        cr.run_campaign("chained", "chained", None)
    assert launched == [] and len(queue.view(pool).claimable()) == 2

    # ...and one campaign_runner started is refused by a chain, before a pool is made for it -- finished or not
    assert cr.run_campaign("plain", "plain", None)[0] and launched == ["plain", "plain"]
    with pytest.raises(SystemExit, match="'plain' was started with python -m campaign_runner: python -m job_chain_runner can't"):
        plan.prepare("p2", "plain", budget=8, job="2")
    assert not (cr.paths["root"] / "_job_chain" / "p2").exists()
    plan.prepare("p3", "chained", budget=8, job="3")  # its own it takes up again

def test_a_campaign_a_chain_refuses_is_still_campaign_runners_to_run(camp, monkeypatch) -> None:
    # operational.del_base_eval_cache: trial can't be honored by a chain (its concurrent trials share the cache), so
    # the launch is refused and sent to campaign_runner -- which has to be able to take the campaign: the refusal
    # comes before the campaign is recorded as the chain's
    camp("camp")
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del_base_eval_cache": "trial"}})

    with pytest.raises(SystemExit, match="del_base_eval_cache: trial.*Run it with python -m campaign_runner"):
        plan.prepare("p1", "camp", budget=8, job="1")

    assert not (cr.paths["root"] / "_job_chain" / "p1").exists()
    assert not (cr._dpath_campaign("camp") / "campaign_metadata.json").exists()
    cr._campaign_metadata("camp", "campaign_runner")  # ...so this is a first launch, not a refusal
    assert json.loads((cr._dpath_campaign("camp") / "campaign_metadata.json").read_text())["runner"] == "campaign_runner"

def test_prepare_validates_before_it_keeps_anything(camp, monkeypatch) -> None:
    camp("camp")
    def invalid(cfg_dict):
        raise ValueError("batch_size must be a multiple of ...")
    monkeypatch.setattr(cr, "get_config_train", invalid)

    with pytest.raises(ValueError, match="invalid config for arm 'sp'"):
        plan.prepare("p1", "camp", budget=8, job="1")

    assert not (cr.paths["root"] / "_job_chain" / "p1").exists()

def test_a_trial_taken_up_where_an_earlier_chain_left_it_is_not_progress(camp, monkeypatch) -> None:
    # the continuation budget is refilled by a trial's committed checkpoint verified FURTHER ALONG than the pool has
    # on record. A new pool takes up what an earlier chain left, so its record of a trial starts where it found the
    # trial: with every record starting at nothing, each trial an earlier chain had advanced would refill the budget
    # once just for being claimed -- and sessions that start, claim and get nowhere could go on replacing themselves
    # for as many generations as there are such trials
    camp("camp")
    dpath_gen = cr._dpath_trial(cr._dpath_phase("camp", "screen"), "cub", "sp", "base", 42) / "chkpts/in_progress/gen-000003"
    dpath_gen.mkdir(parents=True)
    (dpath_gen / "manifest.json").write_text(json.dumps({"gen": 3, "n_samps_seen": 300, "files": {}}))
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp, hp = (trial for trial, _ in queue.view(pool).trials)
    assert [queue.read_state(pool, trial)["progress"] for trial in (sp, hp)] == [300, -1]

    pool.fpath_budget.write_text(json.dumps({"budget": 0}))  # spent, by sessions that got nowhere
    monkeypatch.setenv("SLURM_JOB_ID", "2")
    worker = Worker(pool)
    worker._stop.set()  # leaving: the trial is claimed, looked at and released -- nothing is launched
    token, prev = queue.claim(pool, sp, worker.ident)
    worker._run_trial(*worker._hold(sp, token, prev))

    assert pool.budget() == 0 and queue.read_state(pool, sp)["status"] == "available"

def test_a_render_cut_off_with_an_earlier_chain_is_owed_to_the_next(camp, slurm, monkeypatch) -> None:
    # a trial's post-trial render runs detached under its claim, and a takedown (scancel) ends it with the session. The
    # trial's own record says it is still owed one (render_owed: set with `complete`, cleared by the render at its end),
    # so the next chain's pool does not take the trial for done: it is there to be claimed, and whoever takes it runs
    # the render -- no training -- and the trial is the pool's once that is through
    camp("camp")
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp, hp = queue.view(pool).claimable()
    _run(pool, sp)
    queue.claim(pool, hp, ident("1"))
    launch = plan.launch(pool, hp)
    _complete_on_disk(hp, launch, render_owed=True)  # trained to its end, the chain taken down with its render in flight

    pool_2 = plan.prepare("p2", "camp", budget=8, job="2")
    plan.advance(pool_2, queue.view(pool_2))
    view = queue.view(pool_2)
    assert view.claimable(started=True) == [hp] and queue.read_state(pool_2, sp)["status"] == "complete"
    assert view.due() == []  # the phase is not closed out over a render that is still to come

    monkeypatch.setenv("SLURM_JOB_ID", slurm.add("camp-h200"))
    worker = Worker(pool_2)
    fpath_meta, spawned = launch.dpath_trial / "trial_metadata.json", []
    render = "import json, sys; meta = json.load(open(sys.argv[1])); meta['render_owed'] = False; json.dump(meta, open(sys.argv[1], 'w'))"
    def spawn_render(campaign, phase, trial):  # stands in for the render: its last step, done
        spawned.append(cr._render_trial_rel(campaign, phase, trial))
        return subprocess.Popen([sys.executable, "-c", render, str(fpath_meta)], start_new_session=True)
    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    monkeypatch.setattr(worker, "_attempt", lambda launch: pytest.fail("a trial that is complete is not trained again"))
    token, prev = queue.claim(pool_2, hp, worker.ident)

    assert worker._run_trial(*worker._hold(hp, token, prev)) is None

    assert spawned == ["camp/_phase/screen/_dataset/cub/_arm/hp/_coord/base/_trial/1"]
    assert queue.read_state(pool_2, hp)["owner"]["stage"] == "render"  # held for its render, as after any trial
    worker.render[0].wait()
    worker._reap_render()
    assert queue.read_state(pool_2, hp)["status"] == "complete" and pool_2.budget() == 8

    # ...and a later chain finds nothing owed
    pool_3 = plan.prepare("p3", "camp", budget=8, job="3")
    plan.advance(pool_3, queue.view(pool_3))
    assert queue.view(pool_3).claimable() == [] and queue.view(pool_3).outlook() == "complete"


# ---------------------------------------------------------------------------------------------------------------
# a campaign's yaml edited, and the campaign queue added to, under a running pool
# ---------------------------------------------------------------------------------------------------------------

_SIM = [[{"loss.sim": ["cos", "geo"]}]]  # coords loss.sim-cos, loss.sim-geo
_SIM_MORE = [[{"loss.sim": ["cos", "geo", "euc"]}]]  # ...and a value added to the combo list


def _keys(trials, prefix: str = "camp/screen/cub/") -> list[str]:
    return [trial.key.removeprefix(prefix) for trial in trials]

def _matrix(phase: str) -> dict:
    return json.loads((cr._dpath_phase("camp", phase) / "phase_metadata.json").read_text())["matrix"]

def _queue(*names: str) -> None:
    (cr.paths["config"] / "campaign_queue.yaml").write_text(yaml.safe_dump({"campaigns": list(names)}))


def test_a_coord_added_to_the_yaml_is_planned_in_by_the_running_pool(camp) -> None:
    # config/campaigns/<name>.yaml is edited under a running chain, as it may be under campaign_runner: the pool takes
    # the new read up at its next planning pass. The trials it adds join the queue where the plan's launch order
    # puts them; what is complete, and what is in a session's hands, is as it was
    camp("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    done, training, *_ = queue.view(pool).claimable()
    _run(pool, done)
    token, _ = queue.claim(pool, training, ident("2"))

    camp("camp", hpo_coords=_SIM_MORE)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert _keys(view.claimable()) == ["sp/loss.sim-euc/1", "hp/loss.sim-cos/1", "hp/loss.sim-geo/1", "hp/loss.sim-euc/1"]
    assert queue.read_state(pool, done)["status"] == "complete" and queue.read_state(pool, training)["owner"]["token"] == token
    assert _matrix("screen") == {"cub": {arm: ["loss.sim-cos", "loss.sim-geo", "loss.sim-euc"] for arm in ("sp", "hp")}}
    assert view.stale == {} and pool.budget() == 8
    assert plan.advance(pool, queue.view(pool)) is False  # a read that is in force is not taken up again

    # a session that joins now plans nothing of its own: the plan it runs is the published one
    plan._defn.cache_clear()
    assert plan.launch(pool, Trial("camp", "screen", "cub", "hp", "loss.sim-euc", 1)).cfg_dict["loss"]["sim"] == "euc"

@pytest.mark.parametrize("edit", ["a file caught mid-edit", "a config that can't be built"])
def test_an_edit_that_is_no_good_is_set_aside_and_the_last_good_read_stays_in_force(camp, tmp_path, monkeypatch, capsys, edit) -> None:
    # as under campaign_runner: every arm x coord's config is constructed before a read is taken up, and a read that
    # fails -- unparseable, an invalid field, a bad override -- never takes the chain down. It is reported once, and
    # not looked at again until the file reads differently
    camp("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    planned = queue.view(pool).claimable()
    capsys.readouterr()

    if edit == "a file caught mid-edit":
        (tmp_path / "config" / "campaigns" / "camp.yaml").write_text("hpo_coords:\n  - - {loss.sim: [cos, ge")
    else:
        def refuse(cfg_dict):
            if cfg_dict["coord"] == "loss.sim-euc":
                raise ValueError("batch_size must be a multiple of ...")
        monkeypatch.setattr(cr, "get_config_train", refuse)
        camp("camp", hpo_coords=_SIM_MORE)
    assert plan.advance(pool, queue.view(pool)) is True  # set aside, on record
    assert "campaign 'camp': config invalid -- keeping the last good read until it is fixed" in capsys.readouterr().out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert queue.view(pool).claimable() == planned and len(_matrix("screen")["cub"]["sp"]) == 2

    monkeypatch.setattr(cr, "get_config_train", lambda cfg_dict: None)
    camp("camp", hpo_coords=[[{"loss.sim": ["cos", "geo", "dot"]}]])  # fixed
    assert plan.advance(pool, queue.view(pool)) is True
    assert len(queue.view(pool).claimable()) == 6

def test_a_trial_the_new_plan_drops_is_claimed_by_nobody_and_goes_once_it_is_out_of_its_owners_hands(camp) -> None:
    # an item taken out of the yaml has its dir deleted -- which must not happen under a trial of it that is training
    # (or rendering) on some session. So the trials a new plan drops are marked first: nobody claims one any more,
    # not even off an outdated reading of the queue; the new plan waits, the old one in force, for those already in
    # an owner's hands -- campaign_runner finishes its running trial before it applies an edit, too -- and only then
    # is the tree pruned and the new plan published
    camp("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp_cos, sp_geo, hp_cos, hp_geo = queue.view(pool).claimable()
    _run(pool, sp_cos)
    token, _ = queue.claim(pool, sp_geo, ident("2"))
    launch = plan.launch(pool, sp_geo)
    launch.dpath_trial.mkdir(parents=True)  # training

    camp("camp", hpo_coords=[[{"loss.sim": ["cos"]}]])  # geo is taken out
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert view.stale == {("camp", "screen"): "dropping"} and view.claimable() == [hp_cos]
    assert queue.claim(pool, hp_geo, ident("3")) is None
    assert launch.dpath_trial.exists() and _matrix("screen")["cub"]["sp"] == ["loss.sim-cos", "loss.sim-geo"]
    assert plan.advance(pool, queue.view(pool)) is False  # nothing to do but wait

    _complete_on_disk(sp_geo, launch)  # its owner is through with it
    assert queue.release(pool, sp_geo, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert view.stale == {} and [trial for trial, _ in view.trials] == [sp_cos, hp_cos] and view.claimable() == [hp_cos]
    assert not launch.dpath_trial.parents[1].exists() and _matrix("screen") == {"cub": {"sp": ["loss.sim-cos"], "hp": ["loss.sim-cos"]}}
    assert queue.read_state(pool, sp_cos)["status"] == "complete"

    # put back in, it is a trial that has never run: its old record was of what was deleted
    camp("camp", hpo_coords=_SIM)
    assert plan.advance(pool, queue.view(pool)) is True
    state = queue.read_state(pool, sp_geo)
    assert (state["status"], state["dropped"], state["started"], state["progress"]) == ("available", False, False, -1)
    assert _keys(queue.view(pool).claimable()) == ["sp/loss.sim-geo/1", "hp/loss.sim-cos/1", "hp/loss.sim-geo/1"]

def test_an_edit_that_adds_screening_work_holds_the_later_phases_until_it_is_in(camp, monkeypatch) -> None:
    # as under campaign_runner, an addition made while a later phase runs sends the campaign back to screening: the
    # refine phase's plan follows from the screening results, so its trials are not taken until screening is complete
    # again and refine has been planned again over it -- where the arm's pick may have moved to the added coord, and
    # the superseded pick's refine dir goes (once its running top-up is out of its owner's hands)
    picks = {("sp", "cub"): "loss.sim-cos", ("hp", "cub"): "loss.sim-geo"}
    monkeypatch.setattr(cr, "pick_best_coords", lambda: dict(picks))
    spec = dict(n_trials_screen=1, n_trials_refine=2)
    camp("camp", hpo_coords=_SIM, **spec)
    pool = plan.prepare("p1", "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    plan.advance(pool, queue.view(pool))
    sp_2, hp_2 = queue.view(pool).claimable()  # the picks' top-up seeds
    assert _keys([sp_2, hp_2], "camp/refine/cub/") == ["sp/loss.sim-cos/2", "hp/loss.sim-geo/2"]
    token, _ = queue.claim(pool, sp_2, ident("2"))
    launch = plan.launch(pool, sp_2)
    launch.dpath_trial.mkdir(parents=True)  # training

    camp("camp", hpo_coords=_SIM_MORE, **spec)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert _keys(view.claimable()) == ["sp/loss.sim-euc/1", "hp/loss.sim-euc/1"]  # screening's additions, and nothing of refine
    assert view.stale == {("camp", "refine"): "replan"} and view.behind == {("camp", "refine")}
    assert queue.read_state(pool, sp_2)["status"] == "owned"  # what a session is on, it stays on

    picks[("sp", "cub")] = "loss.sim-euc"  # the added coord screens best for sp
    for trial in view.claimable():
        _run(pool, trial)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)  # refine derived again: sp's pick is superseded -- and its top-up still training
    assert view.stale == {("camp", "refine"): "dropping"} and view.claimable() == [hp_2]  # what the new plan keeps goes on
    assert launch.dpath_trial.parents[1].exists() and _matrix("refine")["cub"]["sp"] == ["loss.sim-cos"]

    _complete_on_disk(sp_2, launch)
    assert queue.release(pool, sp_2, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert {trial.key.removeprefix("camp/refine/cub/"): state["status"] for trial, state in view.trials if trial.phase == "refine"} == \
           {"sp/loss.sim-euc/1": "complete", "sp/loss.sim-euc/2": "available",  # the new pick: its screening trial copied over, its top-up to run
            "hp/loss.sim-geo/1": "complete", "hp/loss.sim-geo/2": "available"}
    assert not launch.dpath_trial.parents[1].exists() and _matrix("refine") == {"cub": {"sp": ["loss.sim-euc"], "hp": ["loss.sim-geo"]}}
    assert view.stale == {} and view.behind == set()

def test_campaigns_run_in_queue_order_and_the_next_is_started_only_to_fill_idle_time(camp) -> None:
    # the queue's campaigns are run in order, as under campaign_runner: only the first is started at launch, and every
    # session takes the earliest campaign's work first. The next entry is started when a session would otherwise sit
    # idle -- here campaign a's last screening trial is in another session's hands, and its refine phase can't be
    # planned before that is in -- and a's work goes first again as soon as there is some
    camp("a", n_trials_screen=1, n_trials_refine=2)
    camp("b")
    _queue("a", "b")
    pool = plan.prepare("p1", "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    a_sp, a_hp = queue.view(pool).claimable()
    assert {trial.campaign for trial, _ in queue.view(pool).trials} == {"a"}
    _run(pool, a_sp)
    assert plan.advance(pool, queue.view(pool)) is False  # a has a trial to take: b waits its turn
    token, _ = queue.claim(pool, a_hp, ident("2"))

    assert plan.advance(pool, queue.view(pool)) is True

    b_sp, b_hp = queue.view(pool).claimable()
    assert (b_sp.key, b_hp.key) == ("b/screen/cub/sp/base/1", "b/screen/cub/hp/base/1")
    queue.claim(pool, b_sp, ident("1"))
    _complete_on_disk(a_hp, plan.launch(pool, a_hp))
    assert queue.release(pool, a_hp, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True
    assert [trial.key for trial in queue.view(pool).claimable()] == ["a/refine/cub/sp/base/2", "a/refine/cub/hp/base/2", b_hp.key]

def test_the_queue_is_read_as_it_is_now_and_an_entry_that_cannot_be_started_is_left_until_it_reads_differently(camp, tmp_path, capsys) -> None:
    # config/campaign_queue.yaml is added to while the chain runs, as under campaign_runner: the next campaign is the
    # first entry, as the file reads then, that the chain has not started (a campaign listed again adds nothing: one
    # it has started stays live as it is). An entry that can't be started -- here its yaml doesn't parse -- is
    # reported once and stays next in line: nothing behind it is started until it reads differently
    camp("a")
    pool = plan.prepare("p1", "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    plan.advance(pool, queue.view(pool))
    assert queue.view(pool).outlook() == "complete"  # a is done, and nothing else is queued

    camp("b")
    (tmp_path / "config" / "campaigns" / "bad.yaml").write_text("n_trials_screen: [")
    _queue("a", "bad", "a", "b")
    capsys.readouterr()
    assert plan.advance(pool, queue.view(pool)) is True
    assert "campaign queue entry 'bad' can't be started" in capsys.readouterr().out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert queue.view(pool).outlook() == "complete" and not (tmp_path / "artifacts" / "b").exists()

    camp("bad")  # fixed
    assert plan.advance(pool, queue.view(pool)) is True
    assert {trial.campaign for trial in queue.view(pool).claimable()} == {"bad"}
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    assert plan.advance(pool, queue.view(pool)) is True  # bad closed out, and b started in its turn
    view = queue.view(pool)
    assert [campaign for _, campaign, _, _ in view.phases] == ["a", "bad", "b"] and {trial.campaign for trial in view.claimable()} == {"b"}
