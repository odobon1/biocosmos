"""
A job chain worker through the ACTUAL launcher: worker -> utils.job_chain.driver -> campaign_runner.
_run_trial_subprocess -> a real `torchrun --standalone` -> a trial process -- with a stand-in trial module in place
of the training (a test-owned campaign_trial_runner.py, found first because the launch runs from the test's
sandbox), ending the ways a pool worker must tell apart. torchrun reports every failed rank as its own exit 1, so
this is the check that a requested stop (75) and a full disk (74) really do come out the far side of it, through
the driver's exit code, as what they are -- and that the worker then does the right thing with each: a stopped
trial is released resumable and uncounted, a storage failure ends the worker, a finished trial is completed.

The orchestration around it (ownership, retries, replenishment) is tests/unit/test_job_chain_*.py's, on a stand-in
driver; here the worker's study is still stubbed (tests/unit/job_chain_fakes.py), the launch path is not.
"""

import json
import signal
import sys

import pytest

if sys.platform == "win32":
    pytest.skip("POSIX-only: flock, process groups, SIGUSR1", allow_module_level=True)

from tests.unit.job_chain_fakes import CAMP, FakeSlurm, Sandbox, events
from utils import chkpt
from utils.job_chain import queue
from utils.job_chain.queue import Trial


pytestmark = pytest.mark.integration

# the stand-in trial: campaign_trial_runner's own shape -- main under exit_protocol -- with a "training" that ends as
# <sandbox>/modes.json says for its trial (default: complete). Every rank ends the same way; rank 0 alone writes.
_TRIAL = '''
import errno, json, os, shutil, time
from argparse import ArgumentParser
from pathlib import Path

from utils import stop


@stop.exit_protocol()
def main():
    parser = ArgumentParser()
    parser.add_argument("--cfg-json", required=True)
    cfg = json.loads(parser.parse_args().cfg_json)
    key = "/".join(str(v) for v in (cfg["campaign"], cfg["study"], cfg["phase"], cfg["dataset"], cfg["arm"], cfg["coord"], cfg["idx-seed"] + 1))
    mode = json.loads(Path("modes.json").read_text()).get(key, "complete")
    rank0 = os.environ.get("LOCAL_RANK", "0") == "0"
    dpath_trial = (Path("artifacts") / cfg["campaign"] / "_study" / cfg["study"] / "_phase" / cfg["phase"] / "_dataset" / cfg["dataset"]
                   / "_arm" / cfg["arm"] / "_coord" / cfg["coord"] / "_trial" / str(cfg["idx-seed"] + 1))
    dpath_chkpt = dpath_trial / "chkpts" / "in_progress"

    def commit():  # a checkpoint generation, published by its manifest (utils.chkpt's layout), 100 examples on
        gens = sorted(p for p in dpath_chkpt.iterdir() if (p / "manifest.json").exists())
        n = (json.loads((gens[-1] / "manifest.json").read_text())["n_examps_seen"] if gens else 0) + 100
        dpath_gen = dpath_chkpt / f"gen-{n // 100:06d}"
        dpath_gen.mkdir()
        (dpath_gen / "manifest.tmp").write_text(json.dumps({"gen": n // 100, "n_examps_seen": n, "files": {}}))
        os.replace(dpath_gen / "manifest.tmp", dpath_gen / "manifest.json")
        for other in gens:
            shutil.rmtree(other)

    if rank0 and not (dpath_trial / "trial_metadata.json").exists():
        dpath_chkpt.mkdir(parents=True)
        (dpath_trial / "trial_metadata.json").write_text(json.dumps(
            {"dataset": cfg["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"},
             "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 0}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    if mode == "storage":
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), "train_state.pt")
    if mode == "stop":
        if rank0:
            Path("ready." + os.environ["SLURM_JOB_ID"]).touch()
        deadline = time.time() + 300
        while not stop.stop_requested():
            if time.time() > deadline:
                raise RuntimeError("no stop request arrived")
            time.sleep(0.1)
        # torchrun starts one rank per GPU here (no GPU: one per core): the others hold on until rank 0's checkpoint
        # is committed -- torchrun ends every rank as soon as one has left
        committed = Path("committed." + os.environ["SLURM_JOB_ID"])
        if rank0:
            commit()
            committed.touch()
        while not committed.exists() and time.time() < deadline:
            time.sleep(0.05)
        raise stop.TrialStopped
    if rank0:
        commit()


if __name__ == "__main__":
    main()
'''

SP, HP = Trial(CAMP, "camp", "screen", "cub", "sp", "base", 1), Trial(CAMP, "camp", "screen", "cub", "hp", "base", 1)


def test_worker_tells_a_checkpointed_stop_a_full_disk_and_a_completion_apart_through_the_real_launcher(tmp_path, monkeypatch) -> None:
    slurm = FakeSlurm(tmp_path / "slurm", monkeypatch)
    sandbox = Sandbox(tmp_path / "sandbox", slurm, max_jobs=0)  # this is about the launch path: no sessions added
    sandbox.study("camp")  # two trials: arms sp, hp
    (sandbox.dpath / "campaign_trial_runner.py").write_text(_TRIAL)
    modes = sandbox.dpath / "modes.json"
    pool = sandbox.prepare("p1", "camp")
    dpath_chkpt = (sandbox.dpath / "artifacts" / CAMP / "_study" / "camp" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base"
                   / "_trial" / "1" / "chkpts" / "in_progress")
    job_a, job_b, job_c = (slurm.add("vs-tunnel") for _ in range(3))

    # a requested stop: the trial process checkpoints and raises TrialStopped (exit 75 under torchrun's exit 1)
    modes.write_text(json.dumps({SP.key: "stop"}))
    proc = sandbox.worker(pool, job_a, REAL_DRIVER="1")
    sandbox.wait_for(f"ready.{job_a}", timeout=600)
    proc.send_signal(signal.SIGUSR1)
    proc.send_signal(signal.SIGUSR1)  # ...twice: one stop
    assert proc.wait(timeout=600) == 0, sandbox.output(job_a)
    state = queue.read_state(pool, SP)
    assert (state["status"], state["started"], state["progress"], state["stalled"], state["crash_kinds"]) == ("available", True, 100, 0, [])
    assert events(pool, job_a, "crash") == [] and len(events(pool, job_a, "launch")) == 1  # a stop, not a crash; nothing after it
    assert chkpt.progress(dpath_chkpt) == 100
    assert f"exitcode  : {75}" in sandbox.output(job_a)  # torchrun's own report: the rank left with 75, torchrun with 1

    # a full disk under the trial's checkpoint: exit 74, the worker gone, the committed checkpoint untouched
    modes.write_text(json.dumps({SP.key: "storage"}))
    assert sandbox.worker(pool, job_b, REAL_DRIVER="1").wait(timeout=600) == 74, sandbox.output(job_b)
    state = queue.read_state(pool, SP)
    assert (state["status"], state["progress"], state["stalled"], state["crash_kinds"]) == ("available", 100, 0, [])
    assert len(events(pool, job_b, "storage-failed")) == 1 and events(pool, job_b, "crash") == []
    assert chkpt.progress(dpath_chkpt) == 100

    # ...and, the space freed, the next session resumes the trial from that checkpoint and both complete
    modes.write_text(json.dumps({}))
    assert sandbox.worker(pool, job_c, REAL_DRIVER="1").wait(timeout=600) == 0, sandbox.output(job_c)
    assert [rec["trial"] for rec in events(pool, job_c, "launch")] == [SP.key, HP.key]  # the resumable one first
    assert events(pool, job_c, "launch")[0]["progress"] == 100
    assert all(state["status"] == "complete" for _, state in queue.view(pool).trials) and queue.view(pool).outlook() == "complete"
    assert not dpath_chkpt.parent.exists()  # checkpoints deleted once the completion was on record
    metadata = json.loads((dpath_chkpt.parents[1] / "trial_metadata.json").read_text())
    assert metadata["complete"] is True
