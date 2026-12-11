"""
Job chain: a working worker (utils/job_chain/worker.py), mostly with no room to add sessions (a session
target of 0) -- real worker processes in a test-owned sandbox, running synthetic trials through a stand-in for the
trial driver, against the fake scheduler (tests/unit/job_chain_fakes.py). The real driver, real torchrun and the stop / storage exit codes through them are
tests/integration/test_job_chain_launcher.py's.
"""

import errno
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import psutil
import pytest

if sys.platform == "win32":
    pytest.skip("POSIX-only: flock, process groups, signals, /proc", allow_module_level=True)

import campaign_runner as cr
from tests.unit.job_chain_fakes import CAMP, FakeSlurm, Sandbox, events, ident, magic, make_cfg, make_pool, run_cluster
from utils import chkpt
from utils.job_chain import config as chain_config, plan, queue
from utils.job_chain.queue import Trial
from utils.job_chain.sched import Scheduler
from utils.job_chain.spawn import Spawner
from utils.job_chain.store import Journal
from utils.job_chain.worker import Worker
from utils.paths import paths
from utils.utils import load_pickle, save_pickle


SP, HP = Trial(CAMP, "camp", "screen", "cub", "sp", "base", 1), Trial(CAMP, "camp", "screen", "cub", "hp", "base", 1)


@pytest.fixture
def slurm(tmp_path, monkeypatch) -> FakeSlurm:
    return FakeSlurm(tmp_path / "slurm", monkeypatch)


@pytest.fixture
def sandbox(tmp_path, slurm) -> Sandbox:
    """A sandbox with one study, `camp`: two screening trials (arms sp, hp), no refine phase. Its chains add no
    sessions (max_jobs 0) unless a test says otherwise."""
    sandbox = Sandbox(tmp_path / "sandbox", slurm, max_jobs=0)
    sandbox.study("camp")
    return sandbox


def _dpath_trial(sandbox: Sandbox, trial: Trial):
    return (sandbox.dpath / "artifacts" / trial.campaign / "_study" / trial.study / "_phase" / trial.phase / "_dataset" / trial.dataset
            / "_arm" / trial.arm / "_coord" / trial.coord / "_trial" / str(trial.n))

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as f:
        return f.read().rsplit(")", 1)[1].split()[0] != "Z"


def test_a_worker_drains_a_study_through_its_phases_and_submits_nothing(sandbox, slurm) -> None:
    sandbox.study("camp", n_trials_screen=1, n_trials_refine=2)
    pool = sandbox.prepare("p1", "camp")
    job = slurm.add("vs-tunnel")  # started by hand inside an existing allocation

    assert sandbox.worker(pool, job).wait() == 0, sandbox.output(job)

    # screening, then -- planned by the same worker once screening was complete -- the refine top-up seeds
    assert [rec["trial"] for rec in sandbox.attempts()] == [f"{CAMP}/camp/screen/cub/sp/base/1", f"{CAMP}/camp/screen/cub/hp/base/1",
                                                           f"{CAMP}/camp/refine/cub/sp/base/2", f"{CAMP}/camp/refine/cub/hp/base/2"]
    view = queue.view(pool)
    assert all(state["status"] == "complete" and state["owner"] is None for _, state in view.trials) and len(view.trials) == 6
    assert view.phases == [(0, CAMP, "camp", "screen", "complete"), (0, CAMP, "camp", "refine", "complete")] and view.outlook() == "complete"
    for trial in (SP, HP):
        assert json.loads((_dpath_trial(sandbox, trial) / "trial_metadata.json").read_text())["complete"] is True
        assert not (_dpath_trial(sandbox, trial) / "chkpts").exists()  # deleted once the completion was on record
    manifest = (sandbox.dpath / "artifacts" / CAMP / "_study" / "camp" / "_phase" / "refine" / "phase_manifest.log").read_text(encoding="utf-8")
    assert manifest.count(" --- 0-01:01:01") == 4  # all four of the phase's trials under Completed...
    assert "Post-Render:\n\n" in manifest  # ...none of them waiting on a render...
    assert "In Progress:\n\n" in manifest and manifest.rstrip().endswith("Queued:")  # ...none in progress, none queued
    assert slurm.ledger("sbatch") == []  # no room under the session target, no work left behind: nothing submitted
    assert events(pool, job, "no-work")[0]["outlook"] == "complete"  # it left because the pool is done, and said so

def test_a_stop_request_checkpoints_and_releases_and_the_next_worker_resumes_that_trial_first(sandbox, slurm) -> None:
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["stop"])  # the first attempt at sp trains until asked to stop
    job_a, job_b = slurm.add("vs-tunnel"), slurm.add("vs-tunnel")

    proc = sandbox.worker(pool, job_a)
    sandbox.wait_for(f"ready.{job_a}")
    for _ in range(4):  # the warning, and again, and again -- the last ones as it is already on its way out
        proc.send_signal(signal.SIGUSR1)
        time.sleep(0.1)
    assert proc.wait(timeout=120) == 0, sandbox.output(job_a)

    # one interruption: the trial checkpointed once and stopped; nothing was launched after it
    (attempt,) = sandbox.attempts()
    assert (attempt["trial"], attempt["do"], attempt["progress"]) == (SP.key, "stop", 100)
    assert len(events(pool, job_a, "stop")) == 1
    # neither a completion nor a failure: released, resumable, its retry record untouched
    state = queue.read_state(pool, SP)
    assert (state["status"], state["owner"], state["started"], state["progress"], state["stalled"], state["crash_kinds"]) == \
           ("available", None, True, 100, 0, [])
    assert json.loads((_dpath_trial(sandbox, SP) / "trial_metadata.json").read_text())["complete"] is False
    assert not (_dpath_trial(sandbox, SP) / "error.log").exists()
    assert chkpt.progress(_dpath_trial(sandbox, SP) / "chkpts" / "in_progress") == 100  # the checkpoint it stopped on
    assert queue.read_state(pool, HP)["started"] is False  # it accepted no more work once it was leaving
    # the stop file was this execution's alone, on node-local storage, and is gone with it
    assert attempt["stop_file"].startswith(str(sandbox.dpath / "tmp")) and not os.path.exists(os.path.dirname(attempt["stop_file"]))

    assert sandbox.worker(pool, job_b).wait() == 0, sandbox.output(job_b)

    resumed, new = sandbox.attempts()[1:]
    assert (resumed["trial"], resumed["do"], resumed["progress"]) == (SP.key, "complete", 200)  # resumed first, from 100
    assert new["trial"] == HP.key
    assert resumed["stop_file"] != attempt["stop_file"]  # a fresh stop path per execution
    assert queue.view(pool).outlook() == "complete"

def test_the_no_progress_retry_allowance_is_not_renewed_by_a_new_session(sandbox, slurm) -> None:
    # the study allows 2 consecutive attempts without progress (hardware.max-retries: the third is fatal). Session A
    # uses up two -- one crash, one attempt that dies with the session -- so session B gets ONE, not a fresh three
    # (queue snapshots go stale at once here: the one A took at its startup, showing A alive, is not what B judges it by)
    sandbox.configure(IDLE_EXIT_S=30.0, REPLENISH_INTERVAL_S=0.5)
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["crash", "hang", "crash", "crash", "crash"])
    job_a, job_b = slurm.add(pool.job_name), slurm.add(pool.job_name)

    proc = sandbox.worker(pool, job_a)
    sandbox.wait_for(f"ready.{job_a}")  # the crash was retried: the second attempt is up
    state = queue.read_state(pool, SP)
    assert (state["stalled"], state["crash_kinds"], state["owner"]["launched"]) == (1, ["other"], True)  # on record before the relaunch
    os.killpg(proc.pid, signal.SIGKILL)  # the session dies, its trial with it: no release, no cleanup
    proc.wait()
    slurm.set(job_a, "NODE_FAIL")

    assert sandbox.worker(pool, job_b).wait() == 0, sandbox.output(job_b)

    assert [rec["job"] for rec in sandbox.attempts(SP.key)] == [job_a, job_b]  # B made exactly one attempt at it
    state = queue.read_state(pool, SP)
    assert (state["status"], state["stalled"], state["owner"]) == ("failed", 3, None)
    assert "failure=Other" in (_dpath_trial(sandbox, SP) / "error.log").read_text()
    assert events(pool, job_b, "recovered")[0]["previous"]["job"] == job_a  # taken over on the scheduler's word, not on silence
    assert queue.read_state(pool, HP)["status"] == "complete"  # the rest of the phase still ran
    assert queue.view(pool).phases == [(0, CAMP, "camp", "screen", "incomplete")] and queue.view(pool).outlook() == "stuck"

    # failed for the life of that pool, and no longer: the next chain's pool gives the trial a fresh allowance, as a
    # relaunch of campaign_runner does -- and runs nothing again that is complete
    pool_2 = sandbox.prepare("p2", "camp")
    job_c = slurm.add("camp-h200")
    assert sandbox.worker(pool_2, job_c).wait() == 0, sandbox.output(job_c)
    assert [rec["job"] for rec in sandbox.attempts(SP.key)] == [job_a, job_b, job_c, job_c, job_c]  # two more crashes, then through
    assert [rec["job"] for rec in sandbox.attempts(HP.key)] == [job_b]
    assert queue.view(pool_2).phases == [(0, CAMP, "camp", "screen", "complete")] and queue.view(pool_2).outlook() == "complete"

def test_an_attempt_that_advanced_before_it_died_with_its_session_is_no_strike(sandbox, slurm) -> None:
    # session A's attempt commits a checkpoint -- A's heartbeat puts that on the pool's record -- and then dies with A.
    # The session that takes the trial over finds no progress past the record, and must not read that as an attempt
    # that got nowhere: the record is that attempt's own progress
    sandbox.configure(IDLE_EXIT_S=30.0, REPLENISH_INTERVAL_S=0.5)
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["hang", "hang"])
    job_a, job_b = slurm.add(pool.job_name), slurm.add(pool.job_name)

    proc = sandbox.worker(pool, job_a)
    sandbox.wait_for(f"ready.{job_a}")
    dpath_gen = _dpath_trial(sandbox, SP) / "chkpts" / "in_progress" / "gen-000001"  # the running attempt commits
    dpath_gen.mkdir(parents=True)
    (dpath_gen / "manifest.tmp").write_text(json.dumps({"gen": 1, "n_examps_seen": 100, "files": {}}))
    os.replace(dpath_gen / "manifest.tmp", dpath_gen / "manifest.json")
    deadline = time.time() + 60
    while (state := queue.read_state(pool, SP))["progress"] != 100:  # A's heartbeat verifies the commit
        assert time.time() < deadline, sandbox.output(job_a)
        time.sleep(0.05)
    assert (state["stalled"], state["owner"]["launched"], state["owner"]["advanced"]) == (0, True, True)
    os.killpg(proc.pid, signal.SIGKILL)  # the session dies, its trial with it
    proc.wait()
    slurm.set(job_a, "NODE_FAIL")

    proc = sandbox.worker(pool, job_b)
    try:
        sandbox.wait_for(f"ready.{job_b}")  # B took the trial over and relaunched it
        state = queue.read_state(pool, SP)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert (state["stalled"], state["crash_kinds"], state["progress"]) == (0, [], 100)
    assert (state["owner"]["launched"], state["owner"]["advanced"]) == (True, False)  # B's own attempt has yet to advance

def test_a_storage_failure_ends_the_worker_and_leaves_the_committed_checkpoint(sandbox, slurm) -> None:
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["progress-crash", "storage"])
    job_a, job_b = slurm.add("vs-tunnel"), slurm.add("vs-tunnel")

    assert sandbox.worker(pool, job_a).wait() == 74, sandbox.output(job_a)  # utils.stop.EXIT_STORAGE

    assert [rec["do"] for rec in sandbox.attempts()] == ["progress-crash", "storage"]  # nothing launched after the failure
    assert slurm.ledger("sbatch") == [] and slurm.ledger("scontrol", "requeue") == []  # ...and nothing submitted: it just left
    assert f"{CAMP}/camp/screen/cub/sp/base/1" in events(pool, job_a, "storage-failed")[0]["reason"]
    state = queue.read_state(pool, SP)  # a full disk is not the trial's failure: released, not counted against it
    assert (state["status"], state["owner"], state["progress"], state["stalled"]) == ("available", None, 100, 0)
    assert chkpt.progress(_dpath_trial(sandbox, SP) / "chkpts" / "in_progress") == 100  # the last committed checkpoint stands

    # nothing of it is on record pool-wide: the next session starts as any other and -- the space freed -- resumes the trial
    assert sandbox.worker(pool, job_b).wait() == 0, sandbox.output(job_b)
    assert [(rec["trial"], rec["progress"]) for rec in sandbox.attempts()[2:]] == [(SP.key, 200), (HP.key, 100)]  # resumed from 100

def test_a_full_disk_under_the_supervisors_own_writes_ends_the_worker_with_its_trial_checkpointed(sandbox, slurm) -> None:
    # not every write to the pool is a trial's or the main thread's: the supervisor stamps the worker's trials, puts
    # verified progress on record and records a rendered trial complete. A full disk under one of those is the
    # worker's storage failure like any other -- not a tick to journal and try again for as long as the allocation lasts
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["stop"])  # sp trains until it is asked to stop
    job = slurm.add("vs-tunnel")

    proc = sandbox.worker(pool, job, FAKE_FULL_DISK="1")
    sandbox.wait_for(f"ready.{job}")
    (sandbox.dpath / "disk_full").touch()  # the disk fills up under the running trial
    assert proc.wait(timeout=120) == 74, sandbox.output(job)  # utils.stop.EXIT_STORAGE

    (attempt,) = sandbox.attempts()  # the trial was asked to stop, and nothing was launched after it
    assert (attempt["trial"], attempt["do"], attempt["progress"]) == (SP.key, "stop", 100)
    state = queue.read_state(pool, SP)  # checkpointed and released: resumable, and not counted against it
    assert (state["status"], state["owner"], state["progress"], state["stalled"]) == ("available", None, 100, 0)
    assert len(events(pool, job, "storage-failed")) == 1  # said once, not once a tick
    assert slurm.ledger("sbatch") == [] and slurm.ledger("scontrol", "requeue") == []  # no successor: it just left

def test_a_chain_taken_down_is_picked_up_by_the_next_one_as_a_new_pool(sandbox, slurm) -> None:
    # `python -m job_chain_runner` run by hand, the chain taken down mid-trial (scancel: SIGTERM), and the command run
    # again later: the second chain is a new pool that plans from the study's artifacts -- what was complete is not
    # run again, what was interrupted is resumed from its checkpoint
    sandbox.queue(CAMP)
    sandbox.script(camp_screen_cub_hp_base_1=["stop"])  # sp completes; hp then trains until it is told to stop
    job_1, job_2 = slurm.add("camp-h200"), slurm.add("camp-h200")

    proc = sandbox.start(job_1)
    sandbox.wait_for(f"ready.{job_1}")
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=120) == 0, sandbox.output(job_1)

    (pool_1,) = sandbox.pools()
    assert re.fullmatch(r"pool-\d{8}-\d{6}", pool_1.pool_id)  # named by the launch, not by anyone
    assert [(rec["trial"], rec["do"], rec["progress"]) for rec in sandbox.attempts()] == [(SP.key, "complete", 100), (HP.key, "stop", 100)]
    assert slurm.ledger("sbatch") == []  # a cancellation gets its checkpoint, and no successor: the chain is down
    slurm.set(job_1, "CANCELLED")

    assert sandbox.start(job_2).wait(timeout=120) == 0, sandbox.output(job_2)

    pool_1, pool_2 = sandbox.pools(2)
    assert [(rec["trial"], rec["progress"]) for rec in sandbox.attempts()[2:]] == [(HP.key, 200)]  # hp resumed; sp left alone
    assert queue.read_state(pool_2, SP)["status"] == "complete" and queue.view(pool_2).outlook() == "complete"
    assert queue.read_state(pool_1, HP)["status"] == "available"  # the first pool's own record is simply left behind

def _wait_until_owned(sandbox: Sandbox, pool, trial: Trial, job: str) -> None:
    deadline = time.time() + 120
    while (state := queue.read_state(pool, trial)) is None or state["status"] != "owned":
        assert time.time() < deadline, sandbox.output(job)
        time.sleep(0.05)

def test_a_value_added_to_a_coord_list_under_a_running_chain_is_run_by_it(sandbox, slurm) -> None:
    # config/campaigns/CAMP/STUDY.yaml edited while the chain trains, as it may be under campaign_runner: the session
    # takes the edit up between its trials, and runs the added coord's trials in the plan's launch order -- nothing
    # that was done or under way is run again, and nothing is relaunched
    sandbox.study("camp", hpo_coords=[{"loss.sim": ["cos", "geo"]}])
    pool = sandbox.prepare("p1", "camp")
    first = Trial(CAMP, "camp", "screen", "cub", "sp", "loss.sim--cos", 1)
    sandbox.script(**{"camp_screen_cub_sp_loss.sim--cos_1": [{"do": "complete", "sleep": 3}]})
    job = slurm.add("vs-tunnel")

    proc = sandbox.worker(pool, job)
    _wait_until_owned(sandbox, pool, first, job)
    sandbox.study("camp", hpo_coords=[{"loss.sim": ["cos", "geo", "euc"]}])  # saved while the first trial trains
    assert proc.wait(timeout=120) == 0, sandbox.output(job)

    assert [rec["trial"].removeprefix(f"{CAMP}/camp/screen/cub/") for rec in sandbox.attempts()] == \
        ["sp/loss.sim--cos/1", "sp/loss.sim--geo/1", "sp/loss.sim--euc/1", "hp/loss.sim--cos/1", "hp/loss.sim--geo/1", "hp/loss.sim--euc/1"]
    view = queue.view(pool)
    assert len(view.trials) == 6 and view.outlook() == "complete" and f"study '{CAMP}/camp': edit taken up" in sandbox.output(job)

def test_a_study_added_to_the_queue_under_a_running_chain_is_run_after_those_before_it(sandbox, slurm) -> None:
    # the campaign queue's entries are read as they are when the chain gets to them, as campaign_runner re-reads them after
    # every study: an entry added while the first study runs -- a yaml saved into the queued campaign's
    # config dir -- is started once that one has nothing left to take
    sandbox.queue(CAMP)
    sandbox.script(camp_screen_cub_sp_base_1=[{"do": "complete", "sleep": 3}])
    job = slurm.add("chain-init")

    proc = sandbox.start(job)
    (pool,) = sandbox.pools()
    _wait_until_owned(sandbox, pool, SP, job)
    sandbox.study("later")
    assert proc.wait(timeout=120) == 0, sandbox.output(job)

    assert [rec["trial"] for rec in sandbox.attempts()] == [SP.key, HP.key, f"{CAMP}/later/screen/cub/sp/base/1", f"{CAMP}/later/screen/cub/hp/base/1"]
    view = queue.view(pool)
    assert view.phases == [(0, CAMP, "camp", "screen", "complete"), (1, CAMP, "later", "screen", "complete")] and view.outlook() == "complete"

def test_with_allow_mixed_gpus_a_chains_sessions_need_not_have_the_same_gpus(sandbox, slurm) -> None:
    # slurm.n-gpus (1 here) is what the chain's submissions ask for, not a condition on its sessions: with
    # allow-mixed-gpus on, a chain started in a 2-GPU allocation runs, and one started later on a single GPU of
    # another type takes the study up where that left it -- the phase launched on 2 GPUs, a trial stopped there --
    # and finishes it
    sandbox.configure(allow_mixed_gpus=True)
    sandbox.queue(CAMP)
    sandbox.script(camp_screen_cub_sp_base_1=["stop"])
    job_a, job_b, job_c = (slurm.add("camp-h200") for _ in range(3))

    proc = sandbox.start(job_a, FAKE_N_GPUS="2")
    sandbox.wait_for(f"ready.{job_a}")
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=120) == 0, sandbox.output(job_a)
    assert sandbox.start(job_b, FAKE_GPU="gpu-b").wait(timeout=120) == 0, sandbox.output(job_b)

    assert [(rec["trial"], rec["job"], rec["progress"]) for rec in sandbox.attempts()] == \
        [(SP.key, job_a, 100), (SP.key, job_b, 200), (HP.key, job_b, 100)]
    assert queue.view(sandbox.pools(2)[1]).outlook() == "complete"

    assert sandbox.start(job_c, FAKE_N_GPUS="0").wait() != 0  # no GPU at all is no session
    assert "needs a GPU" in sandbox.output(job_c) and len(list((sandbox.dpath / "_job_chain").iterdir())) == 2

def test_without_allow_mixed_gpus_a_chain_runs_on_the_gpus_its_campaign_runs_on(sandbox, slurm) -> None:
    # allow-mixed-gpus off: the campaign is held to the GPUs of its first launch -- a chain started in a 2-GPU
    # allocation. A job the chain submits that comes up on others (another count, another type) ends at its start,
    # with nothing claimed; a chain started later on others is refused before a pool is made; and one started on
    # the campaign's GPUs takes the study up where the first left it
    sandbox.configure(allow_mixed_gpus=False)
    sandbox.queue(CAMP)
    sandbox.script(camp_screen_cub_sp_base_1=["stop"])
    job_a, job_b, job_c, job_d, job_e = (slurm.add("camp-h200") for _ in range(5))

    proc = sandbox.start(job_a, FAKE_N_GPUS="2")
    sandbox.wait_for(f"ready.{job_a}")
    pool = sandbox.pools(1)[0]
    for job, env in ((job_b, {"FAKE_N_GPUS": "1"}), (job_c, {"FAKE_N_GPUS": "2", "FAKE_GPU": "gpu-b"})):
        assert sandbox.worker(pool, job, **env).wait(timeout=120) != 0
        assert f"campaign '{CAMP}' has run on 2 x gpu-a, and this session has {env['FAKE_N_GPUS']} x {env.get('FAKE_GPU', 'gpu-a')}" in sandbox.output(job)
        assert events(pool, job=job) == []  # never a session of the pool's
    assert queue.read_state(pool, HP)["status"] == "available"
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=120) == 0, sandbox.output(job_a)

    assert sandbox.start(job_d).wait(timeout=120) != 0  # the next chain, started on a single GPU
    assert "a campaign is not run on more than one GPU type or count" in sandbox.output(job_d)
    assert len(list((sandbox.dpath / "_job_chain").iterdir())) == 1
    assert sandbox.start(job_e, FAKE_N_GPUS="2").wait(timeout=120) == 0, sandbox.output(job_e)

    assert [(rec["trial"], rec["job"], rec["progress"]) for rec in sandbox.attempts()] == \
        [(SP.key, job_a, 100), (SP.key, job_e, 200), (HP.key, job_e, 100)]
    assert queue.view(sandbox.pools(2)[1]).outlook() == "complete"

def test_a_chain_is_not_started_off_a_known_cluster_nor_a_second_time_by_a_requeued_job(sandbox, slurm) -> None:
    sandbox.queue(CAMP)
    job = slurm.add("camp-h200")

    assert sandbox.start(job, SLURM_CLUSTER_NAME="some-laptop").wait() != 0
    assert "PACE ICE or HiPerGator only" in sandbox.output(job)
    # Slurm requeued the job the chain was started in (a node failure): its script must not start a second pool
    assert sandbox.start(job, restart=1).wait() != 0
    assert "has been requeued" in sandbox.output(job, 1)

    assert not (sandbox.dpath / "_job_chain").exists() and sandbox.attempts() == []

def test_a_trial_is_only_released_once_nothing_of_it_is_left_running(sandbox, slurm) -> None:
    pool = sandbox.prepare("p1", "camp")
    sandbox.script(camp_screen_cub_sp_base_1=["orphan"])  # the attempt ends leaving a detached process behind
    job = slurm.add("vs-tunnel")

    assert sandbox.worker(pool, job).wait() == 0, sandbox.output(job)

    assert not _alive(int((sandbox.dpath / "orphan.pid").read_text()))  # found and ended before the claim was given up
    assert queue.read_state(pool, SP)["status"] == "complete"

def test_a_claim_is_kept_when_a_process_of_the_trial_cannot_be_confirmed_gone(sandbox, slurm) -> None:
    pool = sandbox.prepare("p1", "camp")
    job = slurm.add("vs-tunnel")

    assert sandbox.worker(pool, job, FAKE_UNKILLABLE="1").wait() == 1, sandbox.output(job)

    state = queue.read_state(pool, SP)  # still its: only the scheduler confirming this execution over frees it
    assert state["status"] == "owned" and state["owner"]["exec"]["job"] == job
    assert [rec["event"] for rec in events(pool, job) if rec["event"] in ("released", "claim-kept", "claims-kept")] == ["claim-kept", "claims-kept"]
    assert json.loads((_dpath_trial(sandbox, SP) / "trial_metadata.json").read_text())["complete"] is False
    assert queue.read_state(pool, HP)["started"] is False  # and it took on nothing else

def test_a_full_disk_never_turns_into_a_chain_of_sessions(sandbox, slurm) -> None:
    # the storage scenario, all at once, in a chain started as one is: small writes still land (every session
    # starts and claims), every trial's checkpoint fails (exit 74), no session tells another (nothing of it is on
    # record pool-wide), and sessions already queued when the first one fails start regardless. What stops the chain
    # is the continuation budget: every submission took a unit first, and no checkpoint ever put one back
    sandbox.study("camp", n_trials_screen=3)  # 6 trials: demand never runs out
    sandbox.configure(max_jobs=3, spawn_size=2, REPLENISH_INTERVAL_S=0.5)
    budget = make_cfg(max_jobs=3).continuation_budget
    sandbox.script(default={"do": "storage", "sleep": 1.5})
    sandbox.queue(CAMP)
    first = slurm.add("camp-h200")

    proc = sandbox.start(first)
    (pool,) = sandbox.pools()
    ended = run_cluster(sandbox, pool, started={first: proc})

    n_submitted = len(slurm.ledger("sbatch"))
    assert 1 < n_submitted <= budget  # it did grow -- and never past the budget, however the sessions' checks interleaved
    assert slurm.ledger("scontrol", "requeue") == []
    assert len(ended) == 1 + n_submitted and all(code == 74 for _, _, code in ended)  # every session saw its own failure and left
    assert pool.budget() == budget - n_submitted  # each submission took its unit first, and nothing ever gave one back
    assert all(state["status"] == "available" for _, state in queue.view(pool).trials)  # no trial paid for the disk
    assert len(events(pool, event="storage-failed")) == 1 + n_submitted
    assert slurm.jobs(pool.job_name) == {}  # nothing pending, nothing running: the chain is over

def test_the_continuation_budget_follows_the_session_target_down_to_its_floor() -> None:
    assert make_cfg(max_jobs=3).continuation_budget == 8
    assert make_cfg(max_jobs=45).continuation_budget == 45

def test_spawning_stays_bounded_over_any_number_of_generations_without_progress(tmp_path, slurm, magic) -> None:
    # the same property, far past what processes can show: 300 generations of sessions, each new one starting from
    # nothing but the shared state (so nothing a session remembers can be what bounds them), each finding demand,
    # room under the target and a working scheduler, none ever verifying a checkpoint. Whether a generation fails
    # on storage or is cut off at its allocation's end and asks for a successor or a requeue, the pool's total
    # submissions + requeues never pass the budget it started with
    pool = make_pool(tmp_path / "pool", {"camp": {"screen": [("cub", "sp", f"c{i}", 1) for i in range(40)]}}, budget=7)
    magic(WARNING_MARGIN_S=0.5, SUCCESSOR_ATTEMPTS=2, RPC_BUCKET_SIZE=100_000)
    cfg = make_cfg(max_jobs=1_000, spawn_size=3)
    slurm.inject("sbatch", *["cap" if i % 5 == 4 else None for i in range(60)])  # now and then the job cap refuses one

    for generation in range(300):
        job = slurm.add(pool.job_name)
        me = ident(job, exec_id=f"gen{generation}")
        spawner = Spawner(pool, Scheduler(pool), me, Journal(pool, me))
        spawner.replenish(cfg)  # startup
        spawner.replenish(cfg)  # ...and the timer
        spawner.leaving = True  # its allocation is ending with work left behind
        spawner.handoff_tick(cfg, needed=True)
        spawner.depart(cfg, needed=True, deadline=None)
        slurm.set(job, "TIMEOUT")

    n_submitted = len([call for call in slurm.ledger("sbatch")]) + len(slurm.ledger("scontrol", "requeue"))
    assert n_submitted == 7 and pool.budget() == 0
    assert pool.reserve() == (False, "continuation budget exhausted")
    # and only verified progress -- what a worker reports with restore_budget -- lets the pool reproduce again
    pool.restore_budget(cfg.continuation_budget)
    assert pool.reserve() == (True, "") and pool.budget() == cfg.continuation_budget - 1


# ---------------------------------------------------------------------------------------------------------------
# a worker's own steps, called directly: leaving, releasing
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def worker(tmp_path, slurm, monkeypatch) -> Worker:
    """A worker of a one-trial pool, in this process: not run -- its steps are called directly."""
    monkeypatch.setenv("SLURM_JOB_ID", slurm.add("camp-h200"))
    return Worker(make_pool(tmp_path / "pool", {"camp": {"screen": [("cub", "sp", "base", 1)]}}))


@pytest.mark.parametrize("left, needed", [("the render it has in flight", True), ("a phase to close out", True), ("nothing", False)])
def test_a_departing_worker_asks_for_a_successor_whenever_it_leaves_work_behind(worker, tmp_path, left, needed) -> None:
    # at its allocation's end a worker that trains nothing and finds nothing claimable can still be leaving work
    # behind: the trial whose render it has in flight (released unfinished on its way out), or a phase transition
    # waiting on a planner (what follows it is not in the queue yet). Without a successor the chain would end there
    pool = worker.pool
    worker.fpath_stop = tmp_path / "stop"
    token, _ = queue.claim(pool, SP, worker.ident)
    if left == "the render it has in flight":
        worker.owned[SP] = token  # trained, and held for its render alone: worker.current is None
    else:
        assert queue.release(pool, SP, token, "complete") is True
        if left == "nothing":  # ...and its phase is closed out: the pool is done
            q = json.loads(pool.fpath_queue.read_text())
            q["studies"][0]["phases"]["screen"]["final"] = "complete"
            pool.fpath_queue.write_text(json.dumps(q))

    worker.request_stop("deadline")

    assert worker._needed is needed

def test_a_departing_worker_that_cannot_read_the_queue_still_asks_for_a_successor(worker, tmp_path, monkeypatch) -> None:
    worker.fpath_stop = tmp_path / "stop"
    def unreadable(pool):
        raise OSError("stale file handle")
    monkeypatch.setattr(queue, "view", unreadable)

    with pytest.raises(OSError):  # the supervisor journals it and goes on (Worker._supervise)
        worker.request_stop("deadline")

    assert worker._stop.is_set() and worker._needed is True  # unknown is not "nothing left"

def test_a_render_the_departing_worker_ends_is_not_recorded_complete(worker, monkeypatch) -> None:
    # the worker ends its in-flight render on the way out and releases that trial 'available': its render is still
    # owed, and whoever claims it next runs it. The supervisor thread is still ticking meanwhile, and a render that
    # has exited is what it records complete -- here its tick lands right after the render is ended
    pool = worker.pool
    token, _ = queue.claim(pool, SP, worker.ident)
    render = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    worker.owned[SP], worker.render = token, (render, SP, token)
    monkeypatch.setattr(worker, "_training_gone", lambda: True)  # nothing of a trial is running: no sweep of this process's children
    end_render = worker._end_render

    def end_then_tick(proc):
        end_render(proc)
        worker._reap_render()

    monkeypatch.setattr(worker, "_end_render", end_then_tick)
    worker._leave(threading.Thread())  # a supervisor thread that is not running: the tick above stands in for it

    assert render.returncode == -signal.SIGTERM
    state = queue.read_state(pool, SP)
    assert (state["status"], state["started"]) == ("available", True)

def test_a_full_disk_under_the_pool_and_the_jobs_log_at_once_does_not_end_the_supervisor(worker, tmp_path, monkeypatch) -> None:
    # a job's log is on the filesystem the pool is on, so when the supervisor's record of a rendered trial fails on a
    # full disk, the line that says so fails too. That second failure once ended the thread: no heartbeats, no watch
    # on the allocation's end, and a main thread waiting for a render nobody would record -- a session holding its
    # GPU and its claims, idle, until its time ran out. The supervisor outlives both, and the worker starts leaving
    pool = worker.pool
    worker.fpath_stop = tmp_path / "stop"
    token, _ = queue.claim(pool, SP, worker.ident)
    render = subprocess.Popen([sys.executable, "-c", "pass"])
    render.wait()
    worker.owned[SP], worker.render = token, (render, SP, token)  # trained, its render just ended
    reaps = []

    def full(*args, **kwargs):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    def release_on_a_full_disk(*args, **changes):
        reaps.append(args)
        full()

    monkeypatch.setattr(queue, "release", release_on_a_full_disk)
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(write=full))
    supervisor = threading.Thread(target=worker._supervise, daemon=True)
    supervisor.start()
    try:
        deadline = time.time() + 30
        while len(reaps) < 3:  # tick after tick: it is still up
            assert supervisor.is_alive() and time.time() < deadline
            time.sleep(0.05)
    finally:
        worker._done.set()
        supervisor.join()

    assert worker._stop.is_set() and worker.spawner.blocked  # leaving, and submitting nothing on its way out
    assert len(events(pool, event="storage-failed")) == 1  # on record, the echo lost -- and said once, not once a tick

def test_a_release_of_unknown_outcome_keeps_the_trial_until_it_is_known(worker, monkeypatch) -> None:
    # the trial's lock or state couldn't be had (a busy lock, a filesystem error): the release may not have happened,
    # and the trial may still be this worker's on record. Forgotten there, it would sit owned by a live session that
    # no longer stamps it -- quarantined until that job ends. So it is tried again, and kept (stamped) meanwhile
    pool = worker.pool
    monkeypatch.setattr(plan, "write_manifest", lambda *args: None)  # a pool laid out by hand has no plan to print
    release, held = queue.release, []

    def unknown_twice(*args, **changes):
        held.append(SP in worker.owned)
        return None if len(held) <= 2 else release(*args, **changes)

    token, prev = queue.claim(pool, SP, worker.ident)
    worker._hold(SP, token, prev)
    monkeypatch.setattr(queue, "release", unknown_twice)
    worker._release(SP, token, "available", {"started": True})
    assert held == [True, True, True] and worker.owned == {} and queue.read_state(pool, SP)["status"] == "available"

    # a worker that is leaving does not wait it out: the trial stays its own, for its way out to release (_leave)
    monkeypatch.setattr(queue, "release", release)
    token, prev = queue.claim(pool, SP, worker.ident)
    worker._hold(SP, token, prev)
    monkeypatch.setattr(queue, "release", lambda *args, **changes: None)
    worker._stop.set()
    worker._release(SP, token, "available", {"started": True})
    assert worker.owned == {SP: token} and worker.current is None and queue.read_state(pool, SP)["status"] == "owned"

def test_a_setting_of_the_wrong_type_is_a_bad_read_and_the_last_good_one_stands(worker, tmp_path, monkeypatch) -> None:
    # the job chain settings are edited under a running chain. A value left blank or mistyped mid-edit still parses, and
    # taken up it would fail where it is used -- max_jobs at the worker's next budget refill, in its main thread,
    # ending the session and, one by one, every other. It is refused at the read, like a file that doesn't parse
    good = worker.cfg
    monkeypatch.setitem(paths, "config", tmp_path)
    (tmp_path / "harness").mkdir()
    fpath = tmp_path / "harness" / "hardware.yaml"
    for text in ("pace: {job-chain: {max-jobs: null, spawn-size: 2, slurm: {gpu: [h200]}}}\n",
                 "pace: {job-chain: {max-jobs: 4x, spawn-size: 2, slurm: {gpu: [h200]}}}\n",
                 "pace: {job-chain: {max-jobs: 4, spawn-size: null, slurm: {gpu: [h200]}}}\n",
                 "pace: {job-chain: {max-jobs: 4, spawn-size: 2, slurm: null}}\n",
                 "pace: {job-chain: {max-jobs: 4, spawn-size: 2, slurm: {gpu: null}}}\n",
                 "pace: {job-chain: {max-jobs: 4, spawn-size: 2, slurm: {gpu: []}}}\n",  # no type left to ask for
                 "pace: {allow-mixed-gpus: true}\n",  # its job-chain gone mid-edit
                 "hpg: {job-chain: {max-jobs: 4, spawn-size: 2, slurm: {gpu: [h200]}}}\n"):  # this cluster's section gone mid-edit
        fpath.write_text(text)
        worker._reload_cfg()
        assert worker.cfg is good

    assert len(events(worker.pool, event="config-invalid")) == 8
    fpath.write_text("pace: {job-chain: {max-jobs: 9, spawn-size: 2, slurm: {gpu: [h200]}}}\n")
    worker._reload_cfg()
    assert worker.cfg.continuation_budget == 9  # a good read is taken up

def test_the_settings_are_read_from_the_clusters_own_section(worker, tmp_path, monkeypatch) -> None:
    # config/harness/hardware.yaml has a section per cluster (utils.config.CLUSTER_SECTIONS: pace / hpg), the job chain's
    # settings under its job-chain: a worker reads those of the cluster it runs on
    monkeypatch.setitem(paths, "config", tmp_path)
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness" / "hardware.yaml").write_text(
        "pace: {job-chain: {max-jobs: 1, spawn-size: 1, slurm: {gpu: [pace-gpu]}}}\n"
        "hpg: {job-chain: {max-jobs: 1, spawn-size: 1, slurm: {gpu: [hpg-gpu]}}}\n")
    worker._reload_cfg()  # the fakes pin the in-process cluster to ice-slurm
    assert worker.cfg.slurm["gpu"] == ["pace-gpu"]
    monkeypatch.setattr(chain_config, "cluster", "hipergator")
    worker._reload_cfg()
    assert worker.cfg.slurm["gpu"] == ["hpg-gpu"]

@pytest.mark.parametrize("found_complete", [True, False])
def test_only_a_trial_its_own_attempt_completes_refills_the_budget(worker, tmp_path, monkeypatch, found_complete) -> None:
    # a trial can be complete on disk and still claimable: its worker left with its render in flight (released, the
    # render still owed), or died before the pool heard. Whoever claims it next finishes it off -- but its completion
    # was counted when it happened. Counted again at every such claim, a render that never gets done (one that
    # outlasts every session, or takes its session down) would refill the continuation budget once a generation,
    # and the chain would go on replacing itself without training anything. A trial the worker's own attempt
    # completes is what refills it
    pool = worker.pool
    monkeypatch.setattr(cr, "paths", {**cr.paths, "artifacts": tmp_path / "artifacts"})
    dpath_trial = cr._dpath_coord(cr._dpath_phase(CAMP, "camp", "screen"), "cub", "sp", "base") / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"complete": found_complete, "render_owed": False}))
    monkeypatch.setattr(plan, "launch", lambda pool, trial: SimpleNamespace(dpath_trial=dpath_trial, max_retries=1))
    monkeypatch.setattr(plan, "write_manifest", lambda *args: None)  # a pool laid out by hand has no plan to print
    monkeypatch.setattr(worker, "_attempt", lambda launch: ("complete", None, None))  # an attempt, where one is made, finishes the trial
    pool.fpath_budget.write_text(json.dumps({"budget": 0}))  # spent, by sessions that got nowhere
    token, prev = queue.claim(pool, SP, worker.ident)

    assert worker._run_trial(*worker._hold(SP, token, prev)) is None

    assert queue.read_state(pool, SP)["status"] == "complete"
    assert pool.budget() == (0 if found_complete else worker.cfg.continuation_budget)

def test_clock_in_starts_the_sessions_clock_on_a_phase_unless_its_last_trial_was_of_that_phase(worker, tmp_path, monkeypatch) -> None:
    # a phase's duration is accumulated by its trials' checkpoint stamps, each adding the time since its own session's
    # last (time.pkl's last_updated, by session) -- right while a worker's trials of the phase run back to back. What
    # the session did before a trial of the phase -- the wait for its allocation, other phases' trials -- is not the
    # phase's: the launch starts the session's clock on the phase from now. The elapsed time is kept, and so is every
    # other session's clock: sessions on a phase side by side each add their own time
    monkeypatch.setenv(cr.ENV_SESSION, "me")
    stamped = {"last_updated": {"me": 1_000.0, "other": 2_000.0}, "elapsed": 77.0}  # as checkpoint stamps left it, long ago
    dpath_a, dpath_b, dpath_new = tmp_path / "a", tmp_path / "b", tmp_path / "new"
    for dpath_phase in (dpath_a, dpath_b):
        dpath_phase.mkdir()
        save_pickle(stamped, dpath_phase / "time.pkl")
    clock = lambda dpath_phase: load_pickle(dpath_phase / "time.pkl")
    time_before = time.time()

    def started(dpath_phase) -> bool:
        elapsed, stamps = clock(dpath_phase)["elapsed"], clock(dpath_phase)["last_updated"]
        return elapsed == 77.0 and stamps["other"] == 2_000.0 and time_before <= stamps["me"] <= time.time()

    worker._clock_in(dpath_a)  # the session's first trial
    assert started(dpath_a)
    save_pickle(stamped, dpath_a / "time.pkl")
    worker._clock_in(dpath_a)  # ...and the next, of the same phase
    assert clock(dpath_a) == stamped and clock(dpath_b) == stamped

    worker._clock_in(dpath_b)  # another phase's trial: b's first
    assert started(dpath_b) and clock(dpath_a) == stamped
    worker._clock_in(dpath_a)  # back to a
    assert started(dpath_a)

    dpath_new.mkdir()
    worker._clock_in(dpath_new)  # a phase no trial has been launched of: its elapsed time starts at zero
    assert clock(dpath_new)["elapsed"] == 0.0 and time_before <= clock(dpath_new)["last_updated"]["me"] <= time.time()

def test_a_trial_is_launched_with_its_sessions_clock_on_the_phase_started(worker, tmp_path, monkeypatch) -> None:
    # the clock-in (Worker._clock_in) comes before the trial's attempt: its first checkpoint stamp adds the time
    # since its own launch
    pool = worker.pool
    monkeypatch.setenv(cr.ENV_SESSION, "me")
    monkeypatch.setattr(cr, "paths", {**cr.paths, "artifacts": tmp_path / "artifacts"})
    dpath_phase = cr._dpath_phase(CAMP, "camp", "screen")
    dpath_trial = cr._dpath_coord(dpath_phase, "cub", "sp", "base") / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"complete": False, "render_owed": False}))
    save_pickle({"last_updated": {"me": 1_000.0}, "elapsed": 77.0}, dpath_phase / "time.pkl")  # stamped last long ago
    monkeypatch.setattr(plan, "launch", lambda pool, trial: SimpleNamespace(dpath_trial=dpath_trial, max_retries=1))
    monkeypatch.setattr(plan, "write_manifest", lambda *args: None)  # a pool laid out by hand has no plan to print
    clocks = []

    def attempt(launch):
        clocks.append(load_pickle(dpath_phase / "time.pkl"))  # the phase's clock as the trial launches
        return "complete", None, None

    monkeypatch.setattr(worker, "_attempt", attempt)
    token, prev = queue.claim(pool, SP, worker.ident)
    time_before = time.time()

    assert worker._run_trial(*worker._hold(SP, token, prev)) is None

    (clock,) = clocks
    assert clock["elapsed"] == 77.0 and time_before <= clock["last_updated"]["me"] <= time.time()


# ---------------------------------------------------------------------------------------------------------------
# the sweep for a trial's leftovers (Worker._training_gone) against what else runs under a worker
# ---------------------------------------------------------------------------------------------------------------

def test_a_slurm_client_is_never_swept_up_as_a_trials_leftover(worker, monkeypatch) -> None:
    # after every attempt the main thread kills whatever still runs under the worker that is neither a Slurm client
    # of its own nor the render -- while the supervisor thread starts such clients (a successor's submission, just as
    # the trial is stopped). A client swept up between its start and its registration was killed: a submission of
    # unknown outcome, or a queue listing that came back empty. Here the sweep arrives at exactly that point
    popen, sweeps = subprocess.Popen, []

    def start_then_sweep(*args, **kwargs):
        proc = popen(*args, **kwargs)  # the client is up, and not registered yet...
        sweeps.append(threading.Thread(target=worker._training_gone))
        sweeps[0].start()  # ...when the main thread looks for leftovers,
        sweeps[0].join(timeout=0.5)  # which has to wait for the registration
        return proc

    monkeypatch.setattr(subprocess, "Popen", start_then_sweep)
    jobs = worker.scheduler.snapshot()
    sweeps[0].join()

    assert jobs is not None and [job["job"] for job in jobs] == [os.environ["SLURM_JOB_ID"]]  # the listing came back whole


# stand-in for the post-trial render: on the cue <dir>/go it starts a worker process of its own (its pid: <dir>/pid)
_RENDER = """
import os, subprocess, sys, time
dpath = sys.argv[1]
while not os.path.exists(os.path.join(dpath, "go")):
    time.sleep(0.01)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
with open(os.path.join(dpath, "pid.tmp"), "w") as f:
    f.write(str(child.pid))
os.replace(os.path.join(dpath, "pid.tmp"), os.path.join(dpath, "pid"))
time.sleep(600)
"""


def test_what_the_render_starts_is_never_swept_up_as_a_trials_leftover(worker, tmp_path, monkeypatch) -> None:
    # the render of the trial before fans its plot jobs out over processes of its own while the next trial trains,
    # and the sweep after that trial's attempt spares them all -- one the render starts while the sweep is looking
    # included. Here it starts one right after the sweep's first look at the process table
    render = subprocess.Popen([sys.executable, "-c", _RENDER, str(tmp_path)], start_new_session=True)
    worker.render = (render, None, None)
    children, looks = psutil.Process.children, []

    def look_then_fan_out(self, recursive=False):
        found = children(self, recursive=recursive)
        looks.append(self.pid)
        if len(looks) == 1:
            (tmp_path / "go").touch()
            while not (tmp_path / "pid").exists():
                time.sleep(0.01)
        return found

    monkeypatch.setattr(psutil.Process, "children", look_then_fan_out)
    try:
        assert worker._training_gone() is True
        started = psutil.Process(int((tmp_path / "pid").read_text()))
        assert started.is_running() and started.status() != psutil.STATUS_ZOMBIE  # still at work
    finally:
        os.killpg(render.pid, signal.SIGKILL)
        render.wait()
