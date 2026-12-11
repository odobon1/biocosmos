"""
python -m tools.babysit_gpus &

In-job idle-GPU diagnostics, launched in the background by the job's batch script (utils/job_chain/worker.sbatch,
or a hand-written campaign sbatch) BEFORE the runner, so it is already watching when a hang strikes. Campaign jobs
have frozen silently at trial/epoch boundaries -- every GPU at 0% and nothing in the log -- until the cluster's
idle-GPU watchdog killed the job about an hour later, leaving no evidence of where the processes were stuck.

This watcher polls nvidia-smi, and once every GPU has sat under UTIL_THRESH for IDLE_TRIGGER seconds it captures
the evidence while the job is still alive: it lists this job's python processes with their kernel state (a `D` --
uninterruptible sleep -- is itself diagnostic: that process can't even be SIGKILLed and py-spy is the only tool
that can still read it), sends SIGUSR2 to the processes that register faulthandler on it (SIGNAL_REGISTRANTS --
every rank and the runner then dump all thread stacks into this same slurm log), and runs `py-spy dump` on each
when py-spy is on PATH (native stacks too, and it works on D-state processes the signal can't reach). It only
observes and signals -- it never kills anything -- then re-arms, firing again at most once per IDLE_TRIGGER while
the idleness persists. A healthy-but-brief utilization dip costs nothing: the idle clock resets the moment any
GPU wakes up.

The job's python processes are found by SLURM_JOB_ID: every /proc/PID/environ of this user's python processes is
checked for this job's id, so co-tenant jobs on a shared node are never signalled.
"""

from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import signal
import subprocess
import time

UTIL_THRESH = 5      # %; a GPU at or under this counts as idle
IDLE_TRIGGER = 600   # seconds ALL GPUs must stay idle before a dump fires
POLL = 60            # seconds between nvidia-smi polls

# The entrypoints that register faulthandler on SIGUSR2 (campaign_runner at module level, so the job-chain
# runner gets it by import; ranks in campaign_trial_runner; DataLoader workers inherit their rank's handler
# across the fork). ONLY these are signalled: to any other process SIGUSR2 is the default action -- terminate
# -- and this watcher must never kill anything (e.g. the detached tools.regen_manifold_viz render).
SIGNAL_REGISTRANTS = ("-m campaign_runner", "-m campaign_trial_runner", "-m job_chain_runner")


def _log(msg: str) -> None:
    print(f"babysit_gpus [{time.strftime('%Y-%m-%d %H:%M:%S')}]: {msg}", flush=True)


def _gpu_utils() -> list[int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [int(line) for line in out.split()]


def _job_python_procs(job_id: str) -> list[tuple[int, str]]:
    """This job's python processes as (pid, cmdline): the runner, torchrun, ranks, DataLoader workers
    (matched on the interpreter in cmdline[0], not comm -- torch renames some processes' comm), owned by
    SLURM_JOB_ID in /proc/PID/environ; unreadable entries (other users', exited) are skipped."""
    needle = f"SLURM_JOB_ID={job_id}".encode()
    procs = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            if b"python" not in argv[0]:
                continue
            if needle in (entry / "environ").read_bytes():
                procs.append((int(entry.name), b" ".join(argv).decode(errors="replace").strip()))
        except OSError:
            continue
    return sorted(procs)


def _proc_line(pid: int, cmd: str) -> str:
    """One evidence line per process: pid, kernel state (R/S/D/Z...; a D can't be signalled at all), command line."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        state = "gone"
    return f"  pid {pid} [{state}] {cmd[:200]}"


def _dump(job_id: str, idle_trigger: int) -> None:
    procs = _job_python_procs(job_id)
    _log(f"ALL GPUS IDLE for {idle_trigger} s -- dumping stacks of {len(procs)} python processes:")
    for pid, cmd in procs:
        print(_proc_line(pid, cmd), flush=True)
    for pid, cmd in procs:  # faulthandler (SIGUSR2): each registrant dumps its thread stacks to its stderr
        if any(r in cmd for r in SIGNAL_REGISTRANTS) and "torchrun" not in cmd:
            try:
                os.kill(pid, signal.SIGUSR2)
            except OSError:
                pass
    pyspy = shutil.which("py-spy")
    if pyspy is None:
        _log("py-spy not on PATH -- native/D-state stacks unavailable (pip install py-spy to get them)")
        return
    for pid, _ in procs:
        res = subprocess.run([pyspy, "dump", "--pid", str(pid)], capture_output=True, text=True)
        print(f"--- py-spy dump pid {pid} ---\n{res.stdout or res.stderr}", flush=True)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--util-thresh", type=int, default=UTIL_THRESH)
    parser.add_argument("--idle-trigger", type=int, default=IDLE_TRIGGER)
    parser.add_argument("--poll", type=int, default=POLL)
    args = parser.parse_args()

    job_id = os.environ["SLURM_JOB_ID"]
    _log(f"watching job {job_id}: dump when all GPUs <= {args.util_thresh}% for {args.idle_trigger} s")
    idle_since = None
    while True:
        time.sleep(args.poll)
        try:
            utils = _gpu_utils()
        except (OSError, subprocess.CalledProcessError, ValueError) as e:
            # a failing nvidia-smi can accompany exactly the wedged-driver events this watcher exists
            # for -- log it and keep watching rather than die silently
            _log(f"nvidia-smi poll failed ({e!r}) -- still watching")
            continue
        if max(utils) > args.util_thresh:
            idle_since = None
            continue
        if idle_since is None:
            idle_since = time.monotonic()
        if time.monotonic() - idle_since >= args.idle_trigger:
            _dump(job_id, args.idle_trigger)
            idle_since = None  # re-arm: at most one dump per idle-trigger window


if __name__ == "__main__":
    main()
