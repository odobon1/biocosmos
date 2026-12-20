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
from tests.unit.job_chain_fakes import CAMP, FakeSlurm, age_heartbeat, ident, magic, make_pool, set_state
from tests.unit.test_campaign_runner import _set_allow_commit_change, _set_allow_mixed_gpus, _set_gpus, _stub_campaign_config
from utils.config import yaml_keys
from utils.job_chain import plan, queue
from utils.job_chain.queue import Trial
from utils.job_chain.sched import Scheduler
from utils.job_chain.store import Pool, flock
from utils.job_chain.worker import Worker


_FORK = multiprocessing.get_context("fork")

_TRIALS = [("cub", arm, coord, n) for n in (1, 2) for arm in ("sp", "hp") for coord in ("c0", "c1", "c2")]


def _trial(*spec) -> Trial:
    return Trial(CAMP, "camp", "screen", *spec)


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
def study(tmp_path, monkeypatch):
    """campaign_runner pointed at a test-owned tree (artifacts/, config/campaigns/), its frozen snapshot, config
    validation, allocation lookup, GPU type and refine selection stubbed as tests/unit/test_campaign_runner.py stubs them.
    Returns write(name, **spec): save config/campaigns/CAMP/STUDY.yaml, the study `name` of the campaign CAMP."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path / "artifacts", "config": tmp_path / "config", "imgs": {},
                                      "img_cache": tmp_path / "img_cache", "root": tmp_path})
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "config" / "campaigns" / CAMP).mkdir(parents=True)
    _stub_campaign_config(monkeypatch)
    alloc = {"n_gpus": 1, "n_cpus": 4, "ram": 16}
    monkeypatch.setattr(cr, "get_config_train", lambda cfg_dict: None)
    monkeypatch.setattr(cr, "get_slurm_alloc", lambda: alloc)
    monkeypatch.setattr(utils.hardware, "get_slurm_alloc", lambda: alloc)
    monkeypatch.setattr(cr.torch.cuda, "get_device_name", lambda idx: "gpu-a")
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "base", ("hp", "cub"): "base"})
    plan._defn.cache_clear()

    def write(name, **spec):
        spec = {"active": True, "n_trials_screen": 1, "n_trials_refine": None, "trainval": False, "datasets": ["cub"], "baseline_overrides": [],
                "ablation_arms": [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]],
                "hpo_coords": [], **spec}
        (tmp_path / "config" / "campaigns" / CAMP / f"{name}.yaml").write_text(yaml.safe_dump(yaml_keys(spec)))
    return write

def _complete_on_disk(trial: Trial, launch: plan.Launch, render_owed: bool = False) -> None:
    """What a trial process and its worker leave behind on success: the trial's metadata, marked complete
    (`render_owed`: its post-trial render still to be done)."""
    launch.dpath_trial.mkdir(parents=True, exist_ok=True)
    (launch.dpath_trial / "trial_metadata.json").write_text(json.dumps(
        {"dataset": trial.dataset, "complete": True, "render_owed": render_owed, "killed": False, "runtime": {"trial": "3661.0"},
         "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))

def _run(pool: Pool, trial: Trial, job: str = "1") -> None:
    token, _ = queue.claim(pool, trial, ident(job))
    _complete_on_disk(trial, plan.launch(pool, trial))
    assert queue.release(pool, trial, token, "complete") is True

def test_a_phase_is_published_only_once_the_phase_before_it_is_complete(study, tmp_path) -> None:
    study("camp", n_trials_screen=1, n_trials_refine=2, trainval=True)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")

    # nothing is planned at prepare: the first worker plans screening, and only screening
    view = queue.view(pool)
    assert view.trials == [] and view.blocked == [(0, "screen"), (0, "refine"), (0, "trainval")]
    assert view.due() == [(0, "screen", "publish")] and view.outlook() == "covered"
    assert plan.advance(pool, view) is True
    view = queue.view(pool)
    screen = [Trial(CAMP, "camp", "screen", "cub", arm, "base", 1) for arm in ("sp", "hp")]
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
    assert view.phases == [(0, CAMP, "camp", "screen", "complete"), (0, CAMP, "camp", "refine", None)] and view.blocked == [(0, "trainval")]
    # refine: each pick over seeds 42, 43 -- its screening trial (42) arrives complete, the new seed is claimable
    refine = {trial.key: state["status"] for trial, state in view.trials if trial.phase == "refine"}
    assert refine == {f"{CAMP}/camp/refine/cub/sp/base/1": "complete", f"{CAMP}/camp/refine/cub/hp/base/1": "complete",
                      f"{CAMP}/camp/refine/cub/sp/base/2": "available", f"{CAMP}/camp/refine/cub/hp/base/2": "available"}
    dpath_refine = tmp_path / "artifacts" / CAMP / "_study" / "camp" / "_phase" / "refine"
    assert json.loads((dpath_refine / "phase_metadata.json").read_text())["seeds"] == [42, 43]
    assert "cub/sp/base/2" in (dpath_refine / "phase_manifest.log").read_text(encoding="utf-8")
    assert view.outlook() == "covered"

def test_trial_configs_are_those_the_campaign_runner_builds(study, monkeypatch) -> None:
    # the pool launches a trial with the very config dict campaign_runner launches that trial with, given the same
    # study definition -- the study's name apart: the two runners do not share a study
    spec = dict(n_trials_screen=2, hpo_coords=[{"loss.sim": ["cos", "geo"]}], baseline_overrides=[{"loss.crit": "xnce"}])
    study("chained", **spec)
    study("manual", **spec)
    pool = plan.prepare("p1", CAMP, "chained", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    pooled = {trial.key.removeprefix(f"{CAMP}/chained/"): plan.launch(pool, trial).cfg_dict for trial in queue.view(pool).claimable()}

    manual = {}
    def fake_trial(cfg_dict, spare_render_pid=None):
        manual["/".join(str(v) for v in (cfg_dict["phase"], cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["idx-seed"] + 1))] = cfg_dict
        dpath = cr._dpath_trial(cr._dpath_phase(CAMP, "manual", "screen"), cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["seed"])
        dpath.mkdir(parents=True)
        (dpath / "trial_metadata.json").write_text(json.dumps(
            {"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "1.0"},
             "progress": {"epoch": 1, "n_epochs": 1, "n_examps_seen": 1}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    monkeypatch.setattr(cr, "_run_trial_subprocess", fake_trial)
    assert cr.run_study(CAMP, "manual", None)[0]

    assert list(pooled) == list(manual) and len(pooled) == 8  # the same trials, in the same launch order
    assert {cfg.pop("study") for cfg in pooled.values()} == {"chained"} and {cfg.pop("study") for cfg in manual.values()} == {"manual"}
    assert pooled == manual

def test_a_trials_launch_re_reads_its_studys_live_params(study, monkeypatch) -> None:
    # as campaign_runner does before each of its trials: a trial's launch is built from the study's snapshot with its
    # live params as the config files read by then -- an edit made while the pool runs is the next launch's config,
    # and the study's snapshot shows the value in force
    loader = cr._load_or_build_campaign_config
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", lambda camp_name: {**loader(camp_name), "live": {"train": {"loss": {"sim": "cos"}}}})
    files = {"loss": {"sim": "cos"}}
    monkeypatch.setattr(cr, "load_train_config_dict", lambda: files)
    study("a")
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp, hp = queue.view(pool).claimable()

    assert plan.launch(pool, sp).cfg_dict["loss"]["sim"] == "cos"
    files["loss"]["sim"] = "geo"  # the file is edited while the pool runs
    assert plan.launch(pool, hp).cfg_dict["loss"]["sim"] == "geo"
    assert json.loads(cr._fpath_study_config(CAMP, "a").read_text())["live"] == {"train": {"loss": {"sim": "geo"}}}

def test_a_failed_trial_closes_its_phase_incomplete_and_blocks_the_next(study) -> None:
    study("camp", n_trials_screen=1, n_trials_refine=2)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    good, bad = queue.view(pool).claimable()
    _run(pool, good)
    token, _ = queue.claim(pool, bad, ident("1"))
    queue.release(pool, bad, token, "failed")

    view = queue.view(pool)
    assert view.due() == [(0, "screen", "finalize")]
    assert plan.advance(pool, view) is True

    view = queue.view(pool)
    assert view.phases == [(0, CAMP, "camp", "screen", "incomplete")] and view.blocked == [(0, "refine")]
    assert view.due() == [] and view.claimable() == []
    assert view.outlook() == "stuck"  # not complete -- and nothing a worker could do about it

def test_an_unfinished_pool_is_not_a_completed_one(study) -> None:
    study("camp", n_trials_screen=1)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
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

def test_only_one_planner_at_a_time(study, tmp_path) -> None:
    study("camp")
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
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

def test_what_a_pool_left_unfinished_is_the_next_pools_to_finish(study) -> None:
    study("camp", n_trials_screen=2)  # four trials
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    done, *left = queue.view(pool).claimable()
    _run(pool, done)  # the chain completes one trial, and is taken down

    # the next chain is a new pool, planned from the study's artifacts: what is complete on disk is not run again
    pool_2 = plan.prepare("p2", CAMP, "camp", budget=8, job="2")
    plan.advance(pool_2, queue.view(pool_2))
    assert queue.view(pool_2).claimable() == left and queue.read_state(pool_2, done)["status"] == "complete"

def test_a_chain_takes_up_a_campaign_run_on_other_gpus_only_with_allow_mixed_gpus(study, monkeypatch, capsys) -> None:
    study("camp", n_trials_screen=2)  # four trials
    _set_gpus(monkeypatch, "gpu-a", 2)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")  # a chain started in an allocation of 2 x gpu-a
    plan.advance(pool, queue.view(pool))  # ...launches the screening phase
    on_record = lambda: [json.loads(fpath.read_text())["gpus"] for fpath in (
        cr._dpath_campaign(CAMP) / "camp_metadata.json", cr._dpath_study(CAMP, "camp") / "study_metadata.json",
        cr._dpath_phase(CAMP, "camp", "screen") / "phase_metadata.json")]
    assert on_record() == [[["gpu-a", 2]]] * 3
    done, *left = queue.view(pool).claimable()
    _run(pool, done)

    # the campaign is held to those GPUs (campaign_runner._check_gpus) -- by a chain too: one started on others, be it
    # another count or another type, is refused before a pool is made for it
    _set_allow_mixed_gpus(monkeypatch, False)
    for gpu, n_gpus in (("gpu-a", 1), ("gpu-b", 2)):
        _set_gpus(monkeypatch, gpu, n_gpus)
        with pytest.raises(SystemExit, match=f"campaign '{CAMP}' has run on 2 x gpu-a, and this session has {n_gpus} x {gpu}"):
            plan.prepare("p2", CAMP, "camp", budget=8, job="2")
    assert not (cr.paths["root"] / "_job_chain" / "p2").exists() and on_record() == [[["gpu-a", 2]]] * 3

    # with allow-mixed-gpus on it takes the study up: it plans that phase again and has what is left of it to run, and
    # its GPUs go on the campaign's record, the study's and the phase's, next to the first chain's -- the start says so
    _set_allow_mixed_gpus(monkeypatch, True)
    _set_gpus(monkeypatch, "gpu-b", 1)
    capsys.readouterr()
    pool_2 = plan.prepare("p2", CAMP, "camp", budget=8, job="2")
    assert capsys.readouterr().out.count(f"campaign '{CAMP}' has run on 2 x gpu-a, and this session has 1 x gpu-b: they go on "
                                         f"its record with the launch of '{CAMP}/camp' (allow-mixed-gpus)") == 1
    assert plan.advance(pool_2, queue.view(pool_2)) is True
    assert queue.view(pool_2).claimable() == left and on_record() == [[["gpu-a", 2], ["gpu-b", 1]]] * 3

def test_a_study_of_a_campaign_run_on_other_gpus_is_an_entry_that_cant_be_started(study, monkeypatch, capsys) -> None:
    # a study the running chain gets to, of a campaign held to other GPUs than the session's that would start it (a
    # session that joined while allow-mixed-gpus was on, say): reported once, with nothing of the study written
    study("a")
    study("b")
    _queue(CAMP)
    _set_gpus(monkeypatch, "gpu-a", 1)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        queue.claim(pool, trial, ident("1"))  # a's work is all in a session's hands: b's turn
    capsys.readouterr()

    _set_allow_mixed_gpus(monkeypatch, False)
    _set_gpus(monkeypatch, "gpu-b", 1)
    assert plan.advance(pool, queue.view(pool)) is True  # set aside, on record
    q = json.loads(pool.fpath_queue.read_text())
    assert q["rejected"] == [CAMP, "b", plan._read_camp(CAMP)] and [entry["study"] for entry in q["studies"]] == ["a"]
    out = capsys.readouterr().out
    assert out.count(f"campaign queue entry '{CAMP}/b' can't be started") == 1
    assert f"campaign '{CAMP}' has run on 1 x gpu-a, and this session has 1 x gpu-b" in out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert not cr._dpath_study(CAMP, "b").exists()

def test_a_study_belongs_to_the_runner_that_started_it(study, monkeypatch) -> None:
    study("chained")
    study("plain")
    launched = []
    def fake_trial(cfg_dict, spare_render_pid=None):
        launched.append(cfg_dict["study"])
        dpath = cr._dpath_trial(cr._dpath_phase(cfg_dict["campaign"], cfg_dict["study"], "screen"), cfg_dict["dataset"], cfg_dict["arm"],
                                cfg_dict["coord"], cfg_dict["seed"])
        dpath.mkdir(parents=True)
        (dpath / "trial_metadata.json").write_text(json.dumps(
            {"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "1.0"},
             "progress": {"epoch": 1, "n_epochs": 1, "n_examps_seen": 1}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    monkeypatch.setattr(cr, "_run_trial_subprocess", fake_trial)

    # a study a chain started is the chain's to finish: campaign_runner refuses it, and launches nothing of it
    pool = plan.prepare("p1", CAMP, "chained", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    assert json.loads((cr._dpath_study(CAMP, "chained") / "study_metadata.json").read_text())["runner"] == "job_chain_runner"
    with pytest.raises(SystemExit, match=f"'{CAMP}/chained' was started with python -m job_chain_runner: python -m campaign_runner can't"):
        cr.run_study(CAMP, "chained", None)
    assert launched == [] and len(queue.view(pool).claimable()) == 2

    # ...and one campaign_runner started is refused by a chain, before a pool is made for it -- finished or not
    assert cr.run_study(CAMP, "plain", None)[0] and launched == ["plain", "plain"]
    with pytest.raises(SystemExit, match=f"'{CAMP}/plain' was started with python -m campaign_runner: python -m job_chain_runner can't"):
        plan.prepare("p2", CAMP, "plain", budget=8, job="2")
    assert not (cr.paths["root"] / "_job_chain" / "p2").exists()
    plan.prepare("p3", CAMP, "chained", budget=8, job="3")  # its own it takes up again

def test_a_study_a_chain_refuses_is_still_campaign_runners_to_run(study, monkeypatch) -> None:
    # operational.del-base-eval-cache: trial can't be honored by a chain (its concurrent trials share the cache), so
    # the launch is refused and sent to campaign_runner -- which has to be able to take the study: the refusal
    # comes before the study is recorded as the chain's
    study("camp")
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del-base-eval-cache": "trial"}})

    with pytest.raises(SystemExit, match="del-base-eval-cache: trial.*Run it with python -m campaign_runner"):
        plan.prepare("p1", CAMP, "camp", budget=8, job="1")

    assert not (cr.paths["root"] / "_job_chain" / "p1").exists()
    assert not (cr._dpath_study(CAMP, "camp") / "study_metadata.json").exists()
    cr._study_metadata(CAMP, "camp", "campaign_runner")  # ...so this is a first launch, not a refusal
    assert json.loads((cr._dpath_study(CAMP, "camp") / "study_metadata.json").read_text())["runner"] == "campaign_runner"

def test_prepare_validates_before_it_keeps_anything(study, monkeypatch) -> None:
    study("camp")
    def invalid(cfg_dict):
        raise ValueError("batch-size must be a multiple of ...")
    monkeypatch.setattr(cr, "get_config_train", invalid)

    with pytest.raises(ValueError, match="invalid config for arm 'sp'"):
        plan.prepare("p1", CAMP, "camp", budget=8, job="1")

    assert not (cr.paths["root"] / "_job_chain" / "p1").exists()
    assert not cr._dpath_campaign(CAMP).exists()  # nothing of the campaign written either: no metadata, no frozen config

def test_a_campaigns_first_launch_validates_every_study_of_it_that_is_switched_on(study, monkeypatch) -> None:
    # as under campaign_runner: the chain's start of a campaign's first study builds the configs of every study of
    # the campaign that is switched on, and keeps nothing while one of them can't run -- the study at fault named,
    # one switched off not looked at. Fixed, the campaign starts, its config and the started study's frozen
    study("a")
    study("b", ablation_arms=[[{"loss.loss1.targ": "sp", "name": "bad"}]])
    study("off", active=False, ablation_arms=[[{"loss.loss1.targ": "sp", "name": "bad"}]])
    def refuse(cfg_dict):
        if cfg_dict["arm"] == "bad":
            raise ValueError("batch-size must be a multiple of ...")
    monkeypatch.setattr(cr, "get_config_train", refuse)

    with pytest.raises(ValueError, match=rf"campaign '{CAMP}' is not launched -- 1 of its studies.*\n  b: invalid config for arm 'bad'"):
        plan.prepare("p1", CAMP, "a", budget=8, job="1")
    assert not (cr.paths["root"] / "_job_chain" / "p1").exists() and not cr._dpath_campaign(CAMP).exists()

    study("b")  # fixed
    plan.prepare("p1", CAMP, "a", budget=8, job="1")
    assert cr._fpath_camp_config(CAMP).exists() and cr._fpath_study_config(CAMP, "a").exists()
    assert not cr._dpath_study(CAMP, "b").exists()  # validated with the campaign, started in its own turn

def test_a_trial_taken_up_where_an_earlier_chain_left_it_is_not_progress(study, monkeypatch) -> None:
    # the continuation budget is refilled by a trial's committed checkpoint verified FURTHER ALONG than the pool has
    # on record. A new pool takes up what an earlier chain left, so its record of a trial starts where it found the
    # trial: with every record starting at nothing, each trial an earlier chain had advanced would refill the budget
    # once just for being claimed -- and sessions that start, claim and get nowhere could go on replacing themselves
    # for as many generations as there are such trials
    study("camp")
    dpath_gen = cr._dpath_trial(cr._dpath_phase(CAMP, "camp", "screen"), "cub", "sp", "base", 42) / "chkpts/in_progress/gen-000003"
    dpath_gen.mkdir(parents=True)
    (dpath_gen / "manifest.json").write_text(json.dumps({"gen": 3, "n_examps_seen": 300, "files": {}}))
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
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

def test_a_render_cut_off_with_an_earlier_chain_is_owed_to_the_next(study, slurm, monkeypatch) -> None:
    # a trial's post-trial render runs detached under its claim, and a takedown (scancel) ends it with the session. The
    # trial's own record says it is still owed one (render_owed: set with `complete`, cleared by the render at its end),
    # so the next chain's pool does not take the trial for done: it is there to be claimed, and whoever takes it runs
    # the render -- no training -- and the trial is the pool's once that is through
    study("camp")
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp, hp = queue.view(pool).claimable()
    _run(pool, sp)
    queue.claim(pool, hp, ident("1"))
    launch = plan.launch(pool, hp)
    _complete_on_disk(hp, launch, render_owed=True)  # trained to its end, the chain taken down with its render in flight

    pool_2 = plan.prepare("p2", CAMP, "camp", budget=8, job="2")
    plan.advance(pool_2, queue.view(pool_2))
    view = queue.view(pool_2)
    assert view.claimable(started=True) == [hp] and queue.read_state(pool_2, sp)["status"] == "complete"
    assert view.due() == []  # the phase is not closed out over a render that is still to come

    monkeypatch.setenv("SLURM_JOB_ID", slurm.add("camp-h200"))
    worker = Worker(pool_2)
    fpath_meta, spawned = launch.dpath_trial / "trial_metadata.json", []
    render = "import json, sys; meta = json.load(open(sys.argv[1])); meta['render_owed'] = False; json.dump(meta, open(sys.argv[1], 'w'))"
    def spawn_render(camp_name, study_name, phase, trial):  # stands in for the render: its last step, done
        spawned.append(cr._render_trial_rel(camp_name, study_name, phase, trial))
        return subprocess.Popen([sys.executable, "-c", render, str(fpath_meta)], start_new_session=True)
    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    monkeypatch.setattr(worker, "_attempt", lambda launch: pytest.fail("a trial that is complete is not trained again"))
    token, prev = queue.claim(pool_2, hp, worker.ident)

    assert worker._run_trial(*worker._hold(hp, token, prev)) is None

    assert spawned == [f"{CAMP}/_study/camp/_phase/screen/_dataset/cub/_arm/hp/_coord/base/_trial/1"]
    assert queue.read_state(pool_2, hp)["owner"]["stage"] == "render"  # held for its render, as after any trial
    worker.render[0].wait()
    worker._reap_render()
    assert queue.read_state(pool_2, hp)["status"] == "complete" and pool_2.budget() == 8

    # ...and a later chain finds nothing owed
    pool_3 = plan.prepare("p3", CAMP, "camp", budget=8, job="3")
    plan.advance(pool_3, queue.view(pool_3))
    assert queue.view(pool_3).claimable() == [] and queue.view(pool_3).outlook() == "complete"


# ---------------------------------------------------------------------------------------------------------------
# a study's yaml edited, and the campaign queue added to, under a running pool
# ---------------------------------------------------------------------------------------------------------------

_SIM = [{"loss.sim": ["cos", "geo"]}]  # coords loss.sim--cos, loss.sim--geo
_SIM_MORE = [{"loss.sim": ["cos", "geo", "euc"]}]  # ...and a value added to the combo list


def _keys(trials, prefix: str = f"{CAMP}/camp/screen/cub/") -> list[str]:
    return [trial.key.removeprefix(prefix) for trial in trials]

def _matrix(phase: str) -> dict:
    return json.loads((cr._dpath_phase(CAMP, "camp", phase) / "phase_metadata.json").read_text())["matrix"]

def _queue(*camp_names: str) -> None:
    (cr.paths["config"] / "campaign_queue.yaml").write_text(yaml.safe_dump({"campaigns": list(camp_names)}))


def test_a_coord_added_to_the_yaml_is_planned_in_by_the_running_pool(study) -> None:
    # config/campaigns/CAMP/STUDY.yaml is edited under a running chain, as it may be under campaign_runner: the pool takes
    # the new read up at its next planning pass. The trials it adds join the queue where the plan's launch order
    # puts them; what is complete, and what is in a session's hands, is as it was
    study("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    done, training, *_ = queue.view(pool).claimable()
    _run(pool, done)
    token, _ = queue.claim(pool, training, ident("2"))

    study("camp", hpo_coords=_SIM_MORE)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert _keys(view.claimable()) == ["sp/loss.sim--euc/1", "hp/loss.sim--cos/1", "hp/loss.sim--geo/1", "hp/loss.sim--euc/1"]
    assert queue.read_state(pool, done)["status"] == "complete" and queue.read_state(pool, training)["owner"]["token"] == token
    assert _matrix("screen") == {"cub": {arm: ["loss.sim--cos", "loss.sim--geo", "loss.sim--euc"] for arm in ("sp", "hp")}}
    assert view.stale == {} and pool.budget() == 8
    assert plan.advance(pool, queue.view(pool)) is False  # a read that is in force is not taken up again

    # a session that joins now plans nothing of its own: the plan it runs is the published one
    plan._defn.cache_clear()
    assert plan.launch(pool, Trial(CAMP, "camp", "screen", "cub", "hp", "loss.sim--euc", 1)).cfg_dict["loss"]["sim"] == "euc"

@pytest.mark.parametrize("edit", ["a file caught mid-edit", "a config that can't be built"])
def test_an_edit_that_is_no_good_is_set_aside_and_the_last_good_read_stays_in_force(study, tmp_path, monkeypatch, capsys, edit) -> None:
    # as under campaign_runner: every arm x coord's config is constructed before a read is taken up, and a read that
    # fails -- unparseable, an invalid field, a bad override -- never takes the chain down. It is reported once, and
    # not looked at again until the file reads differently
    study("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    planned = queue.view(pool).claimable()
    capsys.readouterr()

    if edit == "a file caught mid-edit":
        (tmp_path / "config" / "campaigns" / CAMP / "camp.yaml").write_text("hpo-coords:\n  - loss.sim: [cos, ge")
    else:
        def refuse(cfg_dict):
            if cfg_dict["coord"] == "loss.sim--euc":
                raise ValueError("batch-size must be a multiple of ...")
        monkeypatch.setattr(cr, "get_config_train", refuse)
        study("camp", hpo_coords=_SIM_MORE)
    assert plan.advance(pool, queue.view(pool)) is True  # set aside, on record
    assert f"study '{CAMP}/camp': config invalid -- keeping the last good read until it is fixed" in capsys.readouterr().out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert queue.view(pool).claimable() == planned and len(_matrix("screen")["cub"]["sp"]) == 2

    monkeypatch.setattr(cr, "get_config_train", lambda cfg_dict: None)
    study("camp", hpo_coords=[{"loss.sim": ["cos", "geo", "dot"]}])  # fixed
    assert plan.advance(pool, queue.view(pool)) is True
    assert len(queue.view(pool).claimable()) == 6

def test_a_trial_the_new_plan_drops_is_claimed_by_nobody_and_goes_once_it_is_out_of_its_owners_hands(study) -> None:
    # an item taken out of the yaml has its dir deleted -- which must not happen under a trial of it that is training
    # (or rendering) on some session. So the trials a new plan drops are marked first: nobody claims one any more,
    # not even off an outdated reading of the queue; the new plan waits, the old one in force, for those already in
    # an owner's hands -- campaign_runner finishes its running trial before it applies an edit, too -- and only then
    # is the tree pruned and the new plan published
    study("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp_cos, sp_geo, hp_cos, hp_geo = queue.view(pool).claimable()
    _run(pool, sp_cos)
    token, _ = queue.claim(pool, sp_geo, ident("2"))
    launch = plan.launch(pool, sp_geo)
    launch.dpath_trial.mkdir(parents=True)  # training

    study("camp", hpo_coords=[{"loss.sim": ["cos"]}])  # geo is taken out
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert view.stale == {(CAMP, "camp", "screen"): "dropping"} and view.claimable() == [hp_cos]
    assert queue.claim(pool, hp_geo, ident("3")) is None
    assert launch.dpath_trial.exists() and _matrix("screen")["cub"]["sp"] == ["loss.sim--cos", "loss.sim--geo"]
    assert plan.advance(pool, queue.view(pool)) is False  # nothing to do but wait

    _complete_on_disk(sp_geo, launch)  # its owner is through with it
    assert queue.release(pool, sp_geo, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert view.stale == {} and [trial for trial, _ in view.trials] == [sp_cos, hp_cos] and view.claimable() == [hp_cos]
    assert not launch.dpath_trial.parents[1].exists() and _matrix("screen") == {"cub": {"sp": ["loss.sim--cos"], "hp": ["loss.sim--cos"]}}
    assert queue.read_state(pool, sp_cos)["status"] == "complete"

    # put back in, it is a trial that has never run: its old record was of what was deleted
    study("camp", hpo_coords=_SIM)
    assert plan.advance(pool, queue.view(pool)) is True
    state = queue.read_state(pool, sp_geo)
    assert (state["status"], state["dropped"], state["started"], state["progress"]) == ("available", False, False, -1)
    assert _keys(queue.view(pool).claimable()) == ["sp/loss.sim--geo/1", "hp/loss.sim--cos/1", "hp/loss.sim--geo/1"]

def test_an_edit_that_adds_screening_work_holds_the_later_phases_until_it_is_in(study, monkeypatch) -> None:
    # as under campaign_runner, an addition made while a later phase runs sends the study back to screening: the
    # refine phase's plan follows from the screening results, so its trials are not taken until screening is complete
    # again and refine has been planned again over it -- where the arm's pick may have moved to the added coord, and
    # the superseded pick's refine dir goes (once its running top-up is out of its owner's hands)
    picks = {("sp", "cub"): "loss.sim--cos", ("hp", "cub"): "loss.sim--geo"}
    monkeypatch.setattr(cr, "pick_best_coords", lambda: dict(picks))
    spec = dict(n_trials_screen=1, n_trials_refine=2)
    study("camp", hpo_coords=_SIM, **spec)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    plan.advance(pool, queue.view(pool))
    sp_2, hp_2 = queue.view(pool).claimable()  # the picks' top-up seeds
    assert _keys([sp_2, hp_2], f"{CAMP}/camp/refine/cub/") == ["sp/loss.sim--cos/2", "hp/loss.sim--geo/2"]
    token, _ = queue.claim(pool, sp_2, ident("2"))
    launch = plan.launch(pool, sp_2)
    launch.dpath_trial.mkdir(parents=True)  # training

    study("camp", hpo_coords=_SIM_MORE, **spec)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert _keys(view.claimable()) == ["sp/loss.sim--euc/1", "hp/loss.sim--euc/1"]  # screening's additions, and nothing of refine
    assert view.stale == {(CAMP, "camp", "refine"): "replan"} and view.behind == {(CAMP, "camp", "refine")}
    assert queue.read_state(pool, sp_2)["status"] == "owned"  # what a session is on, it stays on

    picks[("sp", "cub")] = "loss.sim--euc"  # the added coord screens best for sp
    for trial in view.claimable():
        _run(pool, trial)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)  # refine derived again: sp's pick is superseded -- and its top-up still training
    assert view.stale == {(CAMP, "camp", "refine"): "dropping"} and view.claimable() == [hp_2]  # what the new plan keeps goes on
    assert launch.dpath_trial.parents[1].exists() and _matrix("refine")["cub"]["sp"] == ["loss.sim--cos"]

    _complete_on_disk(sp_2, launch)
    assert queue.release(pool, sp_2, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert {trial.key.removeprefix(f"{CAMP}/camp/refine/cub/"): state["status"] for trial, state in view.trials if trial.phase == "refine"} == \
           {"sp/loss.sim--euc/1": "complete", "sp/loss.sim--euc/2": "available",  # the new pick: its screening trial copied over, its top-up to run
            "hp/loss.sim--geo/1": "complete", "hp/loss.sim--geo/2": "available"}
    assert not launch.dpath_trial.parents[1].exists() and _matrix("refine") == {"cub": {"sp": ["loss.sim--euc"], "hp": ["loss.sim--geo"]}}
    assert view.stale == {} and view.behind == set()

def test_the_trainval_phase_is_planned_over_a_seed_set_of_its_own(study, monkeypatch) -> None:
    # as under campaign_runner: the trainval phase runs each pick over as many seeds as the refine phase's, but its
    # own -- counted up from the trainval phase's first seed (a stand-in here), none of them a screening or refine
    # seed -- its trials numbered from 1 like any phase's
    monkeypatch.setattr(cr, "SEED0_TRAINVAL", 700)
    monkeypatch.setattr(cr, "_trainval_stops", lambda camp_name, study_name, matrix: {
        (dataset, arm, coord): 1 for dataset, arms in matrix.items() for arm, coords in arms.items() for coord in coords})
    study("camp", n_trials_screen=1, n_trials_refine=2, trainval=True)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for _ in ("screen", "refine"):  # each run to its end: the next phase is planned over it
        for trial in queue.view(pool).claimable():
            _run(pool, trial)
        plan.advance(pool, queue.view(pool))

    trainval = queue.view(pool).claimable()
    assert _keys(trainval, f"{CAMP}/camp/trainval/cub/") == ["sp/base/1", "hp/base/1", "sp/base/2", "hp/base/2"]
    dpath_trainval = cr._dpath_phase(CAMP, "camp", "trainval")
    assert json.loads((dpath_trainval / "phase_metadata.json").read_text())["seeds"] == [700, 701]
    assert json.loads((cr._dpath_phase(CAMP, "camp", "refine") / "phase_metadata.json").read_text())["seeds"] == [42, 43]
    queue.claim(pool, trainval[2], ident("1"))
    launch = plan.launch(pool, trainval[2])
    assert launch.cfg_dict["seed"] == 701
    assert launch.dpath_trial == dpath_trainval / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "2"

def test_a_read_that_switches_the_study_off_names_no_phase(study) -> None:
    spec = dict(n_trials_screen=1, n_trials_refine=2, trainval=True)
    study("camp", **spec)
    assert plan._phases(cr._load_study_config(CAMP, "camp")) == ["screen", "refine", "trainval"]
    study("camp", active=False, **spec)
    assert plan._phases(cr._load_study_config(CAMP, "camp")) == []

def test_a_study_switched_off_under_a_running_pool_is_seen_out_and_planned_again_once_it_is_switched_back_on(study) -> None:
    # `active: false` saved into a started study's yaml is an edit like any other, taken up at the next planning
    # pass -- and a read that names no phase at all: every trial of its published phase is dropped, so nobody claims one
    # any more, and the phase stays on record only until the trial in an owner's hands is out of them. Then it goes --
    # its tree left as it is, as campaign_runner leaves it -- and the pool waits on nothing of the study.
    # Switched back on, the phase is planned again over what is on disk
    study("camp", hpo_coords=_SIM)
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    sp_cos, sp_geo, hp_cos, hp_geo = queue.view(pool).claimable()
    _run(pool, sp_cos)
    token, _ = queue.claim(pool, sp_geo, ident("2"))
    launch = plan.launch(pool, sp_geo)
    launch.dpath_trial.mkdir(parents=True)  # training

    study("camp", hpo_coords=_SIM, active=False)
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert view.stale == {(CAMP, "camp", "screen"): "dropping"} and view.claimable() == []
    assert [state["dropped"] for _, state in view.trials] == [True] * 4 and queue.claim(pool, hp_cos, ident("3")) is None
    assert view.outlook() == "covered" and plan.advance(pool, view) is False  # nothing to do but wait for sp_geo's owner

    _complete_on_disk(sp_geo, launch)  # its owner is through with it
    assert queue.release(pool, sp_geo, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert json.loads(pool.fpath_queue.read_text())["studies"][0]["phases"] == {}  # planned no longer
    assert view.trials == [] and view.stale == {} and view.outlook() == "complete"  # ...and nothing of it is waited on
    assert launch.dpath_trial.exists() and _matrix("screen") == {"cub": {arm: ["loss.sim--cos", "loss.sim--geo"] for arm in ("sp", "hp")}}
    assert queue.claim(pool, hp_cos, ident("3")) is None and plan.advance(pool, view) is False

    study("camp", hpo_coords=_SIM)  # switched back on
    assert plan.advance(pool, queue.view(pool)) is True

    view = queue.view(pool)
    assert [(trial, state["status"], state["dropped"]) for trial, state in view.trials] == \
           [(sp_cos, "complete", False), (sp_geo, "complete", False), (hp_cos, "available", False), (hp_geo, "available", False)]
    assert view.claimable() == [hp_cos, hp_geo] and view.stale == {} and view.outlook() == "covered"

def test_studies_run_in_queue_order_and_the_next_is_started_only_to_fill_idle_time(study) -> None:
    # the queue's studies are run in order, as under campaign_runner: only the first is started at launch, and every
    # session takes the earliest study's work first. The next entry is started when a session would otherwise sit
    # idle -- here study a's last screening trial is in another session's hands, and its refine phase can't be
    # planned before that is in -- and a's work goes first again as soon as there is some
    study("a", n_trials_screen=1, n_trials_refine=2)
    study("b")
    _queue(CAMP)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    a_sp, a_hp = queue.view(pool).claimable()
    assert {trial.study for trial, _ in queue.view(pool).trials} == {"a"}
    _run(pool, a_sp)
    assert plan.advance(pool, queue.view(pool)) is False  # a has a trial to take: b waits its turn
    token, _ = queue.claim(pool, a_hp, ident("2"))

    assert plan.advance(pool, queue.view(pool)) is True

    b_sp, b_hp = queue.view(pool).claimable()
    assert (b_sp.key, b_hp.key) == (f"{CAMP}/b/screen/cub/sp/base/1", f"{CAMP}/b/screen/cub/hp/base/1")
    queue.claim(pool, b_sp, ident("1"))
    _complete_on_disk(a_hp, plan.launch(pool, a_hp))
    assert queue.release(pool, a_hp, token, "complete") is True
    assert plan.advance(pool, queue.view(pool)) is True
    assert [trial.key for trial in queue.view(pool).claimable()] == [f"{CAMP}/a/refine/cub/sp/base/2", f"{CAMP}/a/refine/cub/hp/base/2", b_hp.key]

def test_a_study_switched_on_ahead_of_the_one_under_way_is_started_at_once_and_goes_first(study) -> None:
    # as under campaign_runner, the next new trial goes to the earliest study in the queue with one to run. So an entry
    # that comes BEFORE a started study with trials still to run -- a study switched on, or a yaml saved into the
    # campaign's dir, ahead of the one under way -- does not wait for that one's trials to run out: it is started at
    # the next planning pass, and takes its place in front of it in queue.json, the order trials are claimed in. An
    # entry behind every started study still waits until nothing is left for a session to take
    study("a", active=False)
    study("b")
    study("c")
    _queue(CAMP)
    pool = plan.prepare("p1", CAMP, "b", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    b_sp, b_hp = queue.view(pool).claimable()
    token, _ = queue.claim(pool, b_sp, ident("2"))  # one of b's trials is training, the other still to take
    assert plan.advance(pool, queue.view(pool)) is False  # a is switched off, and c comes after b: it waits its turn

    study("a")  # switched on
    assert plan.advance(pool, queue.view(pool)) is True

    started = lambda: [entry["study"] for entry in json.loads(pool.fpath_queue.read_text())["studies"]]
    assert started() == ["a", "b"]  # a in front of b -- and c, behind them both, still not started
    view = queue.view(pool)
    a_sp, a_hp = (Trial(CAMP, "a", "screen", "cub", arm, "base", 1) for arm in ("sp", "hp"))
    assert [trial for trial, _ in view.trials] == [a_sp, a_hp, b_sp, b_hp]
    assert view.claimable(started=False) == [a_sp, a_hp, b_hp]  # a's new trials are taken before b's
    assert queue.read_state(pool, b_sp)["owner"]["token"] == token  # what a session is on, it stays on
    assert plan.advance(pool, view) is False

    for trial in view.claimable():
        queue.claim(pool, trial, ident("1"))  # nothing is left to take: c's turn
    assert plan.advance(pool, queue.view(pool)) is True
    assert started() == ["a", "b", "c"]

def test_an_entry_is_to_be_started_once_nothing_is_claimable_or_at_once_ahead_of_a_started_study_with_trials_to_run(study) -> None:
    # plan._to_start, the rule behind both: the queue's next entry is to be started when no session has anything left
    # to take -- or, whatever there is to take, when a started study that comes after it in the queue still has a trial
    # to run (available, or in an owner's hands). A started study behind it whose trials have all ended is no reason:
    # nothing of it would be run ahead of the entry
    study("a")
    study("b", active=False)
    study("c")
    _queue(CAMP)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    a_sp, a_hp = queue.view(pool).claimable()
    q = json.loads(pool.fpath_queue.read_text())
    assert plan._next_entry(q)[:2] == (CAMP, "c") and plan._to_start(q, queue.view(pool)) is None  # behind a, which has trials to take
    tokens = [queue.claim(pool, trial, ident("1"))[0] for trial in (a_sp, a_hp)]
    assert plan._to_start(q, queue.view(pool)) == (CAMP, "c", cr._fpath_study_yaml(CAMP, "c").read_text(), set())  # nothing to take
    assert plan.advance(pool, queue.view(pool)) is True  # c is started, behind a...
    assert queue.release(pool, a_sp, tokens[0], "available") is True  # ...and a has a trial to take again
    c_sp, c_hp = (trial for trial in queue.view(pool).claimable() if trial.study == "c")
    q = json.loads(pool.fpath_queue.read_text())
    assert plan._to_start(q, queue.view(pool)) is None  # b is switched off: no entry

    study("b")  # switched on: next in line, ahead of c
    nxt = (CAMP, "b", cr._fpath_study_yaml(CAMP, "b").read_text(), {(CAMP, "c")})
    assert plan._next_entry(q) == nxt
    assert plan._to_start(q, queue.view(pool)) == nxt  # c has trials available
    (token_sp, _), (token_hp, _) = (queue.claim(pool, trial, ident("2")) for trial in (c_sp, c_hp))
    assert queue.release(pool, c_hp, token_hp, "failed") is True
    assert queue.view(pool).claimable() == [a_sp] and plan._to_start(q, queue.view(pool)) == nxt  # ...or one in an owner's hands
    assert queue.release(pool, c_sp, token_sp, "complete") is True
    assert plan._to_start(q, queue.view(pool)) is None  # c's trials have all ended: b waits on a's work, like any entry
    queue.claim(pool, a_sp, ident("1"))
    assert plan._to_start(q, queue.view(pool)) == nxt  # ...until nothing of it is left to take

def test_the_queue_is_read_as_it_is_now_and_an_entry_that_cannot_be_started_is_left_until_it_reads_differently(study, tmp_path, capsys) -> None:
    # config/campaign_queue.yaml is added to while the chain runs, as under campaign_runner: the next study is the
    # first entry, as the file and the queued campaigns' config dirs read then, that the chain has not started (a campaign
    # listed again adds nothing: a study the chain has started stays live as it is). An entry that can't be started
    # -- here its yaml doesn't parse -- is reported once and stays next in line: nothing behind it is started until it
    # reads differently
    study("a")
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    plan.advance(pool, queue.view(pool))
    assert queue.view(pool).outlook() == "complete"  # a is done, and nothing else is queued

    study("c")
    (tmp_path / "config" / "campaigns" / CAMP / "bad.yaml").write_text("n-trials-screen: [")
    _queue(CAMP, CAMP)  # a campaign's studies go in name order: a, bad, c
    capsys.readouterr()
    assert plan.advance(pool, queue.view(pool)) is True
    assert f"campaign queue entry '{CAMP}/bad' can't be started" in capsys.readouterr().out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert queue.view(pool).outlook() == "complete" and not (tmp_path / "artifacts" / CAMP / "_study" / "c").exists()

    study("bad")  # fixed
    assert plan.advance(pool, queue.view(pool)) is True
    assert {trial.study for trial in queue.view(pool).claimable()} == {"bad"}
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    assert plan.advance(pool, queue.view(pool)) is True  # bad closed out, and c started in its turn
    view = queue.view(pool)
    assert [study_name for _, _, study_name, _, _ in view.phases] == ["a", "bad", "c"] and {trial.study for trial in view.claimable()} == {"c"}

def test_the_next_entry_is_read_off_the_queued_campaigns_config_dir_as_it_is_now(study) -> None:
    # the queue lists campaigns, and a campaign's entries are the studies its config dir holds when the chain
    # looks, in name order: one whose yaml says `active: false` is no entry until it is switched on, and a yaml saved
    # into the dir after the pool was started is one from then on
    study("a")
    study("b", active=False)
    _queue(CAMP)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    q = json.loads(pool.fpath_queue.read_text())
    assert plan._next_entry(q) is None  # a is started, and b is switched off

    study("c")
    assert plan._next_entry(q) == (CAMP, "c", cr._fpath_study_yaml(CAMP, "c").read_text(), set())
    study("b")  # switched on: next in line, ahead of c
    assert plan._next_entry(q) == (CAMP, "b", cr._fpath_study_yaml(CAMP, "b").read_text(), set())  # no started study is behind either

def test_a_queued_campaign_with_no_config_dir_is_an_entry_that_cannot_be_started(study, capsys) -> None:
    # a campaign the queue lists that has no config/campaigns/CAMP/ names no study: it stands in the queue as an
    # entry of its own, which can't be started -- reported once, and left until it reads differently
    study("camp")
    _queue(CAMP, "nodir")
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    assert plan._next_entry(json.loads(pool.fpath_queue.read_text())) == ("nodir", None, "", set())
    for trial in queue.view(pool).claimable():
        queue.claim(pool, trial, ident("1"))  # camp's work is all in a session's hands: the next entry's turn
    capsys.readouterr()

    assert plan.advance(pool, queue.view(pool)) is True
    q = json.loads(pool.fpath_queue.read_text())
    assert q["rejected"] == ["nodir", None, ""] and len(q["studies"]) == 1
    assert "campaign queue entry 'nodir' can't be started" in capsys.readouterr().out
    assert plan._next_entry(q) is None and plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""

def test_two_studies_of_one_campaign_share_a_pool_and_their_campaigns_metadata(study, tmp_path) -> None:
    # a campaign's studies are queue entries of their own: started in one pool, the same trial of each has a
    # control dir of its own (trials/CAMP/STUDY/...) and an artifacts tree of its own
    # (artifacts/CAMP/_study/STUDY/...). What they share is artifacts/CAMP/camp_metadata.json: made with the
    # first of them, and left as it is by the second (as is the campaign's frozen config,
    # artifacts/CAMP/camp_baseline_config.json, frozen from what the `study` fixture stands in for the config files with)
    study("a")
    study("b")
    _queue(CAMP)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    dpath_camp = tmp_path / "artifacts" / CAMP
    camp_metadata = (dpath_camp / "camp_metadata.json").read_text()
    plan.advance(pool, queue.view(pool))
    a_sp, a_hp = queue.view(pool).claimable()
    for trial in (a_sp, a_hp):
        queue.claim(pool, trial, ident("1"))  # a's work is all in a session's hands: b is started
    assert plan.advance(pool, queue.view(pool)) is True
    b_sp, b_hp = queue.view(pool).claimable()

    assert (a_sp.study, b_sp.study) == ("a", "b") and a_sp[2:] == b_sp[2:]  # the same trial of each
    assert [queue.dpath_ctl(pool, trial) for trial in (a_sp, b_sp)] == \
           [pool.dpath_trials / CAMP / name / "screen" / "cub" / "sp" / "base" / "1" for name in ("a", "b")]
    assert [queue.read_state(pool, trial)["status"] for trial in (a_sp, b_sp)] == ["owned", "available"]
    assert [plan.launch(pool, trial).dpath_trial for trial in (a_sp, b_sp)] == \
           [dpath_camp / "_study" / name / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"
            for name in ("a", "b")]
    for name in ("a", "b"):
        dpath_study = dpath_camp / "_study" / name
        assert json.loads((dpath_study / "study_metadata.json").read_text())["runner"] == "job_chain_runner"
        assert (dpath_study / "_phase" / "screen" / "phase_metadata.json").exists() and not (dpath_study / "camp_metadata.json").exists()
    assert sorted(json.loads(camp_metadata)) == ["commit", "datetime_last_seen", "datetime_start", "gpus"]
    assert (dpath_camp / "camp_metadata.json").read_text() == camp_metadata

def test_a_campaign_is_not_taken_up_under_another_commit(study, monkeypatch, capsys) -> None:
    # artifacts/CAMP/camp_metadata.json records the commit its campaign runs at, and a campaign is not resumed
    # under other code (campaign_runner._check_commit) -- by a chain either. A study of it that the running chain gets
    # to is an entry that can't be started: reported once, with nothing of the study written. And the next chain is
    # refused before a pool is made for it, whichever of the campaign's studies it would start with
    study("a")
    study("b")
    _queue(CAMP)
    _set_allow_commit_change(monkeypatch, False)
    monkeypatch.setattr(cr, "commit_hash", lambda: "1" * 40)
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    assert json.loads((cr._dpath_campaign(CAMP) / "camp_metadata.json").read_text())["commit"] == "1" * 40
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        queue.claim(pool, trial, ident("1"))  # a's work is all in a session's hands: b's turn
    capsys.readouterr()

    monkeypatch.setattr(cr, "commit_hash", lambda: "2" * 40)  # the repo has moved on
    refusal = f"campaign '{CAMP}' runs at commit {'1' * 40}, and the repo is now at {'2' * 40}"
    assert plan.advance(pool, queue.view(pool)) is True  # set aside, on record
    q = json.loads(pool.fpath_queue.read_text())
    assert q["rejected"] == [CAMP, "b", plan._read_camp(CAMP)] and [entry["study"] for entry in q["studies"]] == ["a"]
    out = capsys.readouterr().out
    assert out.count(f"campaign queue entry '{CAMP}/b' can't be started") == 1 and refusal in out
    assert plan.advance(pool, queue.view(pool)) is False and capsys.readouterr().out == ""
    assert not cr._dpath_study(CAMP, "b").exists()

    for name in ("a", "b"):
        with pytest.raises(SystemExit, match=refusal):
            plan.prepare("p2", CAMP, name, budget=8, job="2")
    assert not (cr.paths["root"] / "_job_chain" / "p2").exists() and not cr._dpath_study(CAMP, "b").exists()

def test_allow_commit_change_lets_a_chain_move_a_campaign_to_another_commit(study, monkeypatch, capsys) -> None:
    # the campaign's operational.allow-commit-change, as campaign_runner reads it (_check_commit): switched on, a chain
    # starts a study of a campaign that runs at another commit, and the campaign moves to it -- the start says so once
    # and puts the new commit on the campaign's record, so the chain's next start is at the campaign's commit again
    study("a")
    study("b")
    monkeypatch.setattr(cr, "commit_hash", lambda: "1" * 40)
    plan.prepare("p1", CAMP, "a", budget=8, job="1")
    fpath_camp = cr._dpath_campaign(CAMP) / "camp_metadata.json"
    meta_camp = json.loads(fpath_camp.read_text())
    capsys.readouterr()

    monkeypatch.setattr(cr, "commit_hash", lambda: "2" * 40)  # the repo has moved on
    _set_allow_commit_change(monkeypatch, True)
    plan.prepare("p2", CAMP, "a", budget=8, job="2")
    assert capsys.readouterr().out.count(f"campaign '{CAMP}' ran at commit {'1' * 40}, and the repo is now at {'2' * 40}: it moves "
                                         f"to the new commit with the launch of '{CAMP}/a' (allow-commit-change)") == 1
    assert json.loads(fpath_camp.read_text()) == {**meta_camp, "commit": "2" * 40}

    _set_allow_commit_change(monkeypatch, False)  # the campaign runs at the new commit now: its starts need no leave
    plan.prepare("p3", CAMP, "b", budget=8, job="2")
    assert "allow-commit-change" not in capsys.readouterr().out
    meta_b = json.loads((cr._dpath_study(CAMP, "b") / "study_metadata.json").read_text())
    assert (meta_b["runner"], meta_b["commit"]) == ("job_chain_runner", "2" * 40)

def test_base_eval_cache_is_cleared_once_per_campaign_and_never_under_running_trials(study, monkeypatch, capsys) -> None:
    # operational.del-base-eval-cache: campaign clears base_eval_cache/ when a campaign is first created -- at the start
    # of its first study (no camp_metadata.json yet), be that the chain's launch or a campaign the chain gets to later.
    # By then trials of the chain's other campaigns may be running, and they read the cache: it is left as it is, and
    # that is said. A study of a campaign already started never clears it
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del-base-eval-cache": "campaign"}})
    study("a")
    study("b")
    for camp_name in ("grp2", "grp3"):  # two more campaigns, of one study each
        (cr.paths["config"] / "campaigns" / camp_name).mkdir()
        cr._fpath_study_yaml(camp_name, "x").write_text(cr._fpath_study_yaml(CAMP, "a").read_text())
    _queue(CAMP, "grp2", "grp3")
    dpath_cache = cr.paths["root"] / "base_eval_cache"

    dpath_cache.mkdir()
    pool = plan.prepare("p1", CAMP, "a", budget=8, job="1")
    assert not dpath_cache.exists()  # a new campaign's first study, at the chain's launch

    dpath_cache.mkdir()
    plan.advance(pool, queue.view(pool))
    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    capsys.readouterr()
    assert plan.advance(pool, queue.view(pool)) is True  # a closed out, and b started: its campaign's second study
    assert {(trial.campaign, trial.study) for trial in queue.view(pool).claimable()} == {(CAMP, "b")}
    assert dpath_cache.exists() and "base_eval_cache" not in capsys.readouterr().out  # ...with nothing in a session's hands, even

    for trial in queue.view(pool).claimable():
        _run(pool, trial)
    assert plan.advance(pool, queue.view(pool)) is True  # b closed out, and grp2 started, with nothing in a session's hands
    assert {(trial.campaign, trial.study) for trial in queue.view(pool).claimable()} == {("grp2", "x")}
    assert not dpath_cache.exists() and "deleted base_eval_cache/" in capsys.readouterr().out

    dpath_cache.mkdir()
    for trial in queue.view(pool).claimable():
        queue.claim(pool, trial, ident("2"))  # grp2's trials are training: grp3 is started to fill idle time
    assert plan.advance(pool, queue.view(pool)) is True
    assert {(trial.campaign, trial.study) for trial in queue.view(pool).claimable()} == {("grp3", "x")} and dpath_cache.exists()
    assert ("job_chain: 'grp3': base_eval_cache/ is not cleared (del-base-eval-cache: campaign) -- trials of the chain's other "
            "campaigns are running, and read it") in capsys.readouterr().out

def test_a_trials_end_brings_its_study_and_campaign_manifests_up_to_date(study, tmp_path) -> None:
    # every rewrite of a phase's manifest -- the workers' at a trial's launch and at its end (plan.write_manifest) --
    # rewrites its study's study_manifest.log and its campaign's camp_manifest.log with it
    # (campaign_runner._write_manifests): trials complete / planned, per phase and per study, under the studies' yamls
    # as they read then -- every study the campaign's config dir holds, started or not
    study("camp", n_trials_screen=1, n_trials_refine=2)  # 2 screening trials, then each pick's top-up seed: 4 trials to run
    study("later")
    pool = plan.prepare("p1", CAMP, "camp", budget=8, job="1")
    plan.advance(pool, queue.view(pool))
    dpath_camp = tmp_path / "artifacts" / CAMP
    fpath_camp, fpath_study = dpath_camp / "camp_manifest.log", dpath_camp / "_study" / "camp" / "study_manifest.log"
    assert fpath_camp.read_text() == f"{CAMP}\n\ncamp ---- [0/4]\nlater --- [0/2]\n"  # as the plan's application left it

    sp, _ = queue.view(pool).claimable()
    _run(pool, sp)
    plan.write_manifest(pool, CAMP, "camp", "screen")  # as the worker does at a trial's release

    assert fpath_camp.read_text() == f"{CAMP}\n\ncamp ---- [1/4]\nlater --- [0/2]\n"
    assert fpath_study.read_text() == "camp\n\nScreen --- [1/2]\nRefine --- [0/4]\n"
    assert not (dpath_camp / "_study" / "later").exists()  # a study not started has no tree to write one into
