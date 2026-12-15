"""
Test doubles for the job chain (utils/job_chain): a fake Slurm, and builders for a synthetic pool.

FakeSlurm is a directory of executables -- squeue, sbatch, sacct, scontrol -- that the pool's scheduler adapter runs
exactly as it runs the real clients (it finds them on PATH, where the fake puts itself first), backed by one json
state file. So what is tested is the adapter's real command lines and its real parsing, from any number of
processes, and nothing ever reaches the real scheduler. Every invocation is appended to a ledger the tests assert against: the fake's own
record of the traffic, independent of what the code under test believes it sent. Outcomes can be scripted per
client (inject): the documented refusal texts, an accepted submission whose reply is lost, a failed query.
"""

from pathlib import Path
import fcntl
import json
import os
import sys

import pytest

from utils.config import yaml_keys
from utils.job_chain import config, queue
from utils.job_chain.config import PoolConfig
from utils.job_chain.queue import Trial
from utils.job_chain.store import Pool


CAMP = "grp"  # the one campaign of the job chain's tests: every study they make is a study of it


_FAKE = r'''#!%(python)s
import fcntl, json, os, sys, time

DPATH = %(dpath)r
LIVE = ("PENDING", "RUNNING", "COMPLETING")
CAP = ("sbatch: error: QOSMaxSubmitJobPerUserLimit\n"
       "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy "
       "(job submit limit, user's size and/or time limits)\n")
RATE = "sbatch: error: Rate limit exceeded, please retry momentarily\n"
CONN = "%%s: error: Unable to contact slurm controller (connect failure)\n"
WEIRD = "sbatch: error: flux capacitor misaligned (code 0xBEEF)\n"

client, argv = os.path.basename(sys.argv[0]), sys.argv[1:]
with open(os.path.join(DPATH, "lock"), "w") as lockf:
    fcntl.flock(lockf, fcntl.LOCK_EX)
    with open(os.path.join(DPATH, "state.json")) as f:
        state = json.load(f)
    state["ledger"].append({"client": client, "argv": argv, "t": time.time()})
    script = state["inject"][client].pop(0) if state["inject"][client] else None
    rc, out, err = 0, "", ""

    if client == "sbatch":
        opts = dict(arg[2:].split("=", 1) for arg in argv if arg.startswith("--") and "=" in arg)
        n_live = sum(job["state"] in LIVE for job in state["jobs"].values())
        if script in ("cap", "rate", "conn", "weird"):
            rc, err = 1, {"cap": CAP, "rate": RATE, "conn": CONN %% "sbatch", "weird": WEIRD}[script]
        elif script == "ghost":  # no job, and no reply to go by
            pass
        elif script is None and n_live >= state["cap"]:
            rc, err = 1, CAP
        else:
            job = str(state["next"])
            state["next"] += 1
            after = opts["dependency"].split(":")[1] if "dependency" in opts else None
            state["jobs"][job] = {"name": opts["job-name"], "comment": opts["comment"], "state": "PENDING", "restart": 0,
                                  "gres": "gres/" + opts["gres"], "after": after, "end": "2026-11-13T00:00:00", "history": [],
                                  "argv": argv}
            if script != "lost":  # 'lost': accepted, but the reply never arrives
                out = job + "\n"
    elif client == "squeue":
        if script == "fail":
            rc, err = 1, CONN %% "squeue"
        else:
            for job, rec in state["jobs"].items():
                if rec["state"] in LIVE:
                    held = state["jobs"].get(rec["after"], {}).get("state") in LIVE  # what it waits on is still there
                    out += "%%-20s|%%-20s|%%-6d|%%-80s|%%-40s|%%-120s|%%-40s|%%-20s\n" %% (
                        job, rec["state"], rec["restart"], rec["name"], rec["gres"], rec["comment"] or "(null)",
                        "afterany:%%s(unfulfilled)" %% rec["after"] if held else "(null)", "N/A" if rec["state"] == "PENDING" else rec["end"])
    elif client == "sacct":
        if script == "fail":
            rc, err = 1, CONN %% "sacct"
        elif script != "empty":  # 'empty': accounting has not caught up
            job = argv[argv.index("-j") + 1]
            rec = state["jobs"].get(job)
            if rec is not None:
                for restart, status in rec["history"]:
                    out += "%%s|%%s|%%d|2026-11-13T00:00:00\n" %% (job, status, restart)
                live = rec["state"] in LIVE
                out += "%%s|%%s|%%d|%%s\n" %% (job, rec["state"], rec["restart"], "Unknown" if live else "2026-11-13T00:00:00")
    elif client == "scontrol" and argv[0] == "requeue":
        rec = state["jobs"][argv[1]]
        if script == "denied":
            rc, err = 1, "scontrol: error: Requeue of job %%s failed: Access/permission denied\n" %% argv[1]
        elif script == "ambiguous":
            rc, err = 1, "scontrol: error: something unheard of\n"
        else:
            rec["history"].append([rec["restart"], "REQUEUED"])
            rec["restart"] += 1
            rec["state"] = "PENDING"
    elif client == "scontrol":  # show job <id>: what utils.hardware.get_slurm_alloc reads
        out = "JobId=%%s JobName=fake\n   TRES=cpu=4,mem=16G,node=1,billing=4,gres/gpu=1\n" %% argv[2]

    with open(os.path.join(DPATH, "state.json.tmp"), "w") as f:
        json.dump(state, f)
    os.replace(os.path.join(DPATH, "state.json.tmp"), os.path.join(DPATH, "state.json"))
sys.stdout.write(out)
sys.stderr.write(err)
sys.exit(rc)
'''


class FakeSlurm:
    """A fake Slurm under `dpath` (module docstring). `bin` holds its clients, and goes first on this process's PATH
    for as long as `monkeypatch` lasts: no client the pool runs from here reaches the real scheduler."""

    def __init__(self, dpath, monkeypatch, cap: int = 50):
        self.dpath = Path(dpath)
        self.bin = self.dpath / "bin"
        self.bin.mkdir(parents=True)
        monkeypatch.setenv("PATH", f"{self.bin}{os.pathsep}{os.environ['PATH']}")
        # in-process workers and spawners run as PACE ICE, like the sandbox's processes (SLURM_CLUSTER_NAME below),
        # whatever cluster the tests themselves run on
        monkeypatch.setattr(config, "cluster", "ice-slurm")
        (self.dpath / "lock").touch()
        self._write({"next": 900001, "cap": cap, "jobs": {}, "ledger": [],
                     "inject": {"sbatch": [], "squeue": [], "sacct": [], "scontrol": []}})
        python = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
        for client in ("squeue", "sbatch", "sacct", "scontrol"):
            (self.bin / client).write_text(_FAKE % {"python": python, "dpath": str(self.dpath)})
            (self.bin / client).chmod(0o755)

    def _write(self, state: dict) -> None:
        tmp = self.dpath / "state.json.tmp"
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.dpath / "state.json")

    def state(self) -> dict:
        with open(self.dpath / "lock", "w") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            return json.loads((self.dpath / "state.json").read_text())

    def update(self, fn) -> None:
        with open(self.dpath / "lock", "w") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            state = json.loads((self.dpath / "state.json").read_text())
            fn(state)
            self._write(state)

    def add(self, name: str = "other", status: str = "RUNNING", comment: str = "", restart: int = 0, gres: str = "N/A",
            end: str = "2026-11-13T00:00:00") -> str:
        """Put a job into the queue without a submission (an unrelated job of the user's, or a worker's own
        allocation). `gres`: what it asks for per node, as squeue prints it (gres/gpu:<type>:<count>; N/A: nothing).
        `end`: when its allocation ends, as squeue prints it for a job that has started (default: the one time
        every job of the fake's ends at, unless a test says otherwise). Returns its id."""
        ids = []
        def fn(state):
            ids.append(str(state["next"]))
            state["next"] += 1
            state["jobs"][ids[0]] = {"name": name, "comment": comment, "state": status, "restart": restart, "gres": gres,
                                     "after": None, "end": end, "history": [], "argv": []}
        self.update(fn)
        return ids[0]

    def set(self, job: str, status: str) -> None:
        self.update(lambda state: state["jobs"][job].update(state=status))

    def inject(self, client: str, *scripts: str) -> None:
        """Script the next invocations of `client`, one outcome each, in order."""
        self.update(lambda state: state["inject"][client].extend(scripts))

    def ledger(self, client: str | None = None, sub: str | None = None) -> list[dict]:
        """Every invocation so far (of `client`; `sub`: of that scontrol subcommand)."""
        return [call for call in self.state()["ledger"]
                if (client is None or call["client"] == client) and (sub is None or call["argv"][:1] == [sub])]

    def jobs(self, name: str | None = None, live: bool = True) -> dict:
        return {job: rec for job, rec in self.state()["jobs"].items()
                if (name is None or rec["name"] == name) and (not live or rec["state"] in ("PENDING", "RUNNING", "COMPLETING"))}


# The chain's MAGIC params (utils.job_chain.config) as the tests run them: short timers, no wait between snapshots, a
# generous request budget.
MAGIC = dict(REPLENISH_INTERVAL_S=300.0, HEARTBEAT_INTERVAL_S=0.2, HEARTBEAT_STALE_S=1.0, WARNING_MARGIN_S=5.0, IDLE_EXIT_S=0.0,
             SUCCESSOR_ATTEMPTS=3, SNAPSHOT_MIN_INTERVAL_S=0.0, RPC_BUCKET_SIZE=1000,
             RPC_REFILL_PER_MIN=0.0, COMMAND_TIMEOUT_S=30)

@pytest.fixture(autouse=True)
def magic(monkeypatch):
    """(autouse in the test modules that import it) The MAGIC params set to the tests' values, MAGIC, for the test's
    duration. Its value changes some of them from there on: magic(NAME=value, ...)."""
    def set_(**values):
        for name, value in values.items():
            monkeypatch.setattr(config, name, value)
    set_(**MAGIC)
    return set_

def make_cfg(**overrides) -> PoolConfig:
    """A PoolConfig for tests, each setting overridable."""
    cfg = dict(max_jobs=3, spawn_size=2, slurm={"gpu": ["h200"], "n-gpus": 1, "time": "16:00:00", "cpus": 16, "mem": 512})
    cfg.update(overrides)
    return PoolConfig(**cfg)

def make_pool(dpath, trials: dict, budget: int = 8, job: str = "0") -> Pool:
    """A pool laid out by hand, with no study behind it: `trials` maps a study (of the campaign CAMP) to its published phases,
    {study: {phase: [(dataset, arm, coord, n), ...] | None}} (None: not published yet), every listed trial
    available and new. `job`: the job the chain was started in (default: one the fake Slurm has never had)."""
    pool = Pool(dpath)
    pool.create([{"campaign": CAMP, "study": study_name, "text": None, "rejected": None, "phases": {phase: None for phase in phases}}
                 for study_name, phases in trials.items()], budget, job)
    q = json.loads(pool.fpath_queue.read_text())
    for entry in q["studies"]:
        for phase, listed in trials[entry["study"]].items():
            if listed is not None:
                entry["phases"][phase] = {"plan": None, "trials": [list(trial) for trial in listed], "final": None, "stale": None}
                for trial in listed:
                    queue.init_trial(pool, Trial(CAMP, entry["study"], phase, *trial), complete=False, started=False, progress=-1)
    pool.fpath_queue.write_text(json.dumps(q))
    return pool

def ident(job: str, restart: int = 0, exec_id: str = "x") -> dict:
    """An execution identity, as store.new_execution makes them."""
    return {"job": job, "restart": restart, "exec_id": exec_id, "host": "node", "pid": 1}

def set_state(pool: Pool, trial: Trial, **changes) -> None:
    """Rewrite fields of a trial's state by hand (a test arranging a situation, not a transition)."""
    fpath = queue.dpath_ctl(pool, trial) / "state.json"
    fpath.write_text(json.dumps({**json.loads(fpath.read_text()), **changes}))

def age_heartbeat(pool: Pool, trial: Trial, seconds: float) -> None:
    """Make the trial's heartbeat `seconds` old."""
    fpath = queue.dpath_ctl(pool, trial) / "heartbeat"
    stamp = os.stat(fpath).st_mtime - seconds
    os.utime(fpath, (stamp, stamp))


# ---------------------------------------------------------------------------------------------------------------
# real worker processes over synthetic trials
# ---------------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

# Stand-in for utils.job_chain.driver (one attempt at one trial, reported by exit code): no torch, no training. What
# an attempt does is scripted in <sandbox>/script.json -- {"default": step, "trials": {trial key: [step, ...]}}, a
# trial's steps used up one per attempt -- and every attempt is logged to <sandbox>/driver.log. A step is a name or
# {"do": name, "sleep": seconds}:
#   complete         write the trial's metadata, commit a checkpoint, exit 0
#   crash            exit 1, leaving a crash report                 progress-crash   the same, after committing a checkpoint
#   storage          exit 74 (utils.stop.EXIT_STORAGE)
#   stop             run until this execution's stop file appears, commit a checkpoint, exit 75 (EXIT_STOPPED)
#   hang             run until killed
#   orphan           leave a detached process behind (its pid in <sandbox>/orphan.pid), then complete
# A checkpoint is a generation dir published by its manifest, as utils.chkpt lays them out, 100 examples on from the last.
_FAKE_DRIVER = r'''
import fcntl, json, os, shutil, subprocess, sys, time

fpath_cfg, fpath_result = sys.argv[1:]
with open(fpath_cfg) as f:
    cfg = json.load(f)
key = "/".join(str(v) for v in (cfg["campaign"], cfg["study"], cfg["phase"], cfg["dataset"], cfg["arm"], cfg["coord"], cfg["idx-seed"] + 1))
dpath_trial = os.path.join("artifacts", cfg["campaign"], "_study", cfg["study"], "_phase", cfg["phase"], "_dataset", cfg["dataset"], "_arm", cfg["arm"],
                           "_coord", cfg["coord"], "_trial", str(cfg["idx-seed"] + 1))
dpath_chkpt = os.path.join(dpath_trial, "chkpts", "in_progress")

with open("script.lock", "w") as lockf:
    fcntl.flock(lockf, fcntl.LOCK_EX)
    with open("script.json") as f:
        script = json.load(f)
    steps = script["trials"].get(key, [])
    step = steps.pop(0) if steps else script["default"]
    with open("script.json", "w") as f:
        json.dump(script, f)
if isinstance(step, str):
    step = {"do": step}
start = time.time()

def log():
    rec = {"trial": key, "do": step["do"], "job": os.environ["SLURM_JOB_ID"], "restart": int(os.environ.get("SLURM_RESTART_COUNT") or 0),
           "start": start, "end": time.time(), "stop_file": os.environ["BC_STOP_FILE"], "progress": progress()}
    with open("script.lock", "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        with open("driver.log", "a") as f:
            f.write(json.dumps(rec) + "\n")

def progress():
    if not os.path.isdir(dpath_chkpt):
        return -1
    gens = sorted(d for d in os.listdir(dpath_chkpt) if os.path.exists(os.path.join(dpath_chkpt, d, "manifest.json")))
    if not gens:
        return -1
    with open(os.path.join(dpath_chkpt, gens[-1], "manifest.json")) as f:
        return json.load(f)["n_examps_seen"]

def commit():
    n = max(progress(), 0) + 100
    dpath_gen = os.path.join(dpath_chkpt, "gen-%06d" % (n // 100))
    os.makedirs(dpath_gen, exist_ok=True)
    with open(os.path.join(dpath_gen, "manifest.tmp"), "w") as f:
        json.dump({"gen": n // 100, "n_examps_seen": n, "files": {}}, f)
    os.replace(os.path.join(dpath_gen, "manifest.tmp"), os.path.join(dpath_gen, "manifest.json"))
    for other in os.listdir(dpath_chkpt):
        if other != os.path.basename(dpath_gen):
            shutil.rmtree(os.path.join(dpath_chkpt, other))

def finish(code):
    log()
    sys.exit(code)

os.makedirs(dpath_chkpt, exist_ok=True)
if not os.path.exists(os.path.join(dpath_trial, "trial_metadata.json")):
    with open(os.path.join(dpath_trial, "trial_metadata.json"), "w") as f:
        json.dump({"dataset": cfg["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"},
                   "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 0}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
time.sleep(step.get("sleep", 0))
if step["do"] in ("crash", "progress-crash"):
    if step["do"] == "progress-crash":
        commit()
    with open(fpath_result, "w") as f:
        json.dump({"kind": "other", "stderr": "Traceback (most recent call last):\nRuntimeError: boom"}, f)
    finish(1)
if step["do"] == "storage":
    finish(74)
if step["do"] in ("stop", "hang"):
    open("ready." + os.environ["SLURM_JOB_ID"], "w").close()
    deadline = time.time() + 300
    while step["do"] == "hang" or not os.path.exists(os.environ["BC_STOP_FILE"]):
        if time.time() > deadline:
            finish(1)
        time.sleep(0.05)
    commit()
    finish(75)
if step["do"] == "orphan":
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    with open("orphan.pid", "w") as f:
        f.write(str(orphan.pid))
commit()
finish(0)
'''

# `python -m job_chain_runner` itself (entry.py run <its arguments>: job_chain_runner.main, as the command runs it), over
# a campaign_runner stubbed the way tests/unit/test_campaign_runner.py stubs it (a minimal frozen snapshot -- with the
# cluster sections of the sandbox's hardware.yaml as they read now: allow-mixed-gpus read live -- no config
# validation, no allocation lookup, a fixed refine selection), with one GPU reported (FAKE_N_GPUS: another number;
# FAKE_GPU: its type, when it is not to be the stand-in one), the
# stand-in driver in place of
# the real one, and the MAGIC params as <sandbox>/magic.json has them. entry.py prepare <pool id> CAMP STUDY lays a pool out
# the same way -- its first study CAMP/STUDY -- without becoming a session of it: for the tests that start a pool's
# workers themselves.
_ENTRY = r'''
import errno, functools, json, os, sys

import pytest
import torch

import campaign_runner as cr
import job_chain_runner
import utils.hardware
from tests.unit.test_campaign_runner import _stub_campaign_config
from utils.config import CLUSTER_SECTIONS, load_hardware_config_dict
from utils.job_chain import config, plan, queue
from utils.job_chain.config import load_pool_config
from utils.job_chain.worker import Worker

patch = pytest.MonkeyPatch()
with open("magic.json") as f:
    for name, value in json.load(f).items():
        patch.setattr(config, name, value)
_stub_campaign_config(patch)
stub = cr._load_or_build_campaign_config

def campaign_config(camp_name):
    cfg_snapshot = stub(camp_name)
    sections = {section: load_hardware_config_dict()[section] for section in CLUSTER_SECTIONS.values()}
    return {**cfg_snapshot, "hardware": {**cfg_snapshot["hardware"], **sections}}

patch.setattr(cr, "_load_or_build_campaign_config", campaign_config)
alloc = {"n_gpus": 1, "n_cpus": 4, "ram": 16}
patch.setattr(cr, "get_config_train", lambda cfg_dict: None)
patch.setattr(cr, "get_slurm_alloc", lambda: alloc)
patch.setattr(utils.hardware, "get_slurm_alloc", lambda: alloc)
patch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "base", ("hp", "cub"): "base"})
patch.setattr(torch.cuda, "device_count", lambda: int(os.environ.get("FAKE_N_GPUS", 1)))
patch.setattr(torch.cuda, "get_device_name", lambda idx: os.environ.get("FAKE_GPU", "gpu-a"))
if os.environ.get("FAKE_UNKILLABLE"):  # something of the trial outlives every attempt to end it
    patch.setattr(Worker, "_training_gone", lambda self, grace=30.0: False)
if os.environ.get("FAKE_FULL_DISK"):  # from the moment <sandbox>/disk_full exists, the worker's stamps on its trials fail on a full disk
    heartbeat = queue.heartbeat

    def heartbeat_on_a_full_disk(*args):
        if os.path.exists("disk_full"):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        return heartbeat(*args)

    patch.setattr(queue, "heartbeat", heartbeat_on_a_full_disk)
driver = [sys.executable, "fake_driver.py"] if not os.environ.get("REAL_DRIVER") else [sys.executable, "-m", "utils.job_chain.driver"]
patch.setattr(job_chain_runner, "Worker", functools.partial(Worker, driver=driver))

command, *args = sys.argv[1:]
if command == "prepare":
    pool_id, camp_name, study_name = args
    plan.prepare(pool_id, camp_name, study_name, load_pool_config().continuation_budget, os.environ["SLURM_JOB_ID"])
else:
    sys.argv = ["job_chain_runner", *args]
    job_chain_runner.main()
'''

_LIVE = ("PENDING", "RUNNING", "COMPLETING")


class Sandbox:
    """A test-owned checkout to run real worker processes in: its own artifacts/, studies (of the one campaign, CAMP), campaign queue and
    config/harness/hardware.yaml (its processes run as PACE ICE; the rest of config/ is the repo's), the stand-in driver and its script, a node-local tmp
    dir, and the fake Slurm's clients first on its processes' PATH. utils.paths roots everything at the cwd, so a
    process started here touches nothing outside it."""

    def __init__(self, dpath, slurm: FakeSlurm, **cfg):
        self.dpath, self.slurm = Path(dpath), slurm
        self.cfg = {}
        for sub in (f"config/campaigns/{CAMP}", "artifacts", "tmp"):
            (self.dpath / sub).mkdir(parents=True)
        (self.dpath / "config" / "campaigns" / CAMP / "_baseline_overrides.yaml").write_text("baseline-overrides: []\n")
        for entry in (ROOT / "config").iterdir():
            if entry.name not in ("campaigns", "campaign_queue.yaml", "harness"):
                (self.dpath / "config" / entry.name).symlink_to(entry)
        # harness/ is the repo's too, except hardware.yaml: that one is the sandbox's own (configure)
        (self.dpath / "config" / "harness").mkdir()
        for entry in (ROOT / "config" / "harness").iterdir():
            if entry.name != "hardware.yaml":
                (self.dpath / "config" / "harness" / entry.name).symlink_to(entry)
        (self.dpath / "fake_driver.py").write_text(_FAKE_DRIVER)
        (self.dpath / "entry.py").write_text(_ENTRY)
        (self.dpath / "script.json").write_text(json.dumps({"default": "complete", "trials": {}}))
        self.configure(**cfg)

    def configure(self, **cfg) -> None:
        """(Re)write config/harness/hardware.yaml (the repo's, with the tests' own pace section: the sandbox's
        processes run as PACE ICE -- make_cfg's test settings as its job-chain, and allow-mixed-gpus off unless
        `allow_mixed_gpus` says otherwise) and magic.json (the tests' MAGIC params, which
        entry.py sets in every process started here), with every `cfg` given so far laid over them: a lowercase
        name is a setting, an uppercase one a MAGIC param."""
        import yaml
        from dataclasses import asdict
        self.cfg.update(cfg)
        settings = {name: value for name, value in self.cfg.items() if not name.isupper()}
        section = {"allow-mixed-gpus": settings.pop("allow_mixed_gpus", False), "job-chain": yaml_keys(asdict(make_cfg(**settings)))}
        hardware = yaml.safe_load((ROOT / "config" / "harness" / "hardware.yaml").read_text())
        (self.dpath / "config" / "harness" / "hardware.yaml").write_text(yaml.safe_dump({**hardware, "pace": section}))
        (self.dpath / "magic.json").write_text(json.dumps({**MAGIC, **{name: value for name, value in self.cfg.items() if name.isupper()}}))

    def queue(self, *camp_names: str) -> None:
        """Write config/campaign_queue.yaml: what a chain started here runs."""
        import yaml
        (self.dpath / "config" / "campaign_queue.yaml").write_text(yaml.safe_dump({"campaigns": list(camp_names)}))

    def study(self, name: str, **spec) -> None:
        """Write config/campaigns/CAMP/STUDY.yaml: the study `name` of the campaign CAMP."""
        import yaml
        spec = {"active": True, "n_trials_screen": 1, "n_trials_refine": None, "trainval": False, "datasets": ["cub"], "baseline_overrides": [],
                "ablation_arms": [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]],
                "hpo_coords": [], **spec}
        (self.dpath / "config" / "campaigns" / CAMP / f"{name}.yaml").write_text(yaml.safe_dump(yaml_keys(spec)))

    def script(self, default: str | dict | None = None, **trials) -> None:
        """Script the stand-in driver: `default` for attempts nothing else covers, and per trial (keyword: the trial's
        key less its campaign, CAMP, with '/' and '-' written as '_', e.g. camp_screen_cub_sp_base_1) the steps of its next attempts."""
        script = json.loads((self.dpath / "script.json").read_text())
        if default is not None:
            script["default"] = default
        for name, steps in trials.items():
            script["trials"]["/".join([CAMP, *name.split("_")])] = steps
        (self.dpath / "script.json").write_text(json.dumps(script))

    def run(self, *argv, job: str = "1", restart: int = 0, end: float | None = None, **env):
        """Start `python entry.py *argv` here as (an execution of) Slurm job `job`; its output goes to
        <sandbox>/out.<job>.<restart>. Returns the Popen (its own session, so killing its group takes its trial too)."""
        import subprocess
        base = {k: v for k, v in os.environ.items() if k not in ("SLURM_JOB_END_TIME", "SLURM_RESTART_COUNT", "SLURM_TMPDIR")}
        base.update(PYTHONPATH=str(ROOT), PATH=f"{Path(sys.executable).parent}{os.pathsep}{self.slurm.bin}{os.pathsep}{os.environ['PATH']}",
                    TMPDIR=str(self.dpath / "tmp"), SLURM_JOB_ID=job, SLURM_CLUSTER_NAME="ice-slurm")
        base.update(env)
        if restart:
            base["SLURM_RESTART_COUNT"] = str(restart)
        if end is not None:
            base["SLURM_JOB_END_TIME"] = str(end)
        with open(self.dpath / f"out.{job}.{restart}", "ab") as out:
            return subprocess.Popen([sys.executable, "entry.py", *argv], cwd=self.dpath, env=base, stdout=out, stderr=out,
                                    start_new_session=True)

    def prepare(self, pool_id: str, name: str) -> Pool:
        """A pool started with study `name` (of CAMP), laid out with no session of its own (the job it names as its first,
        'prep', is none the fake Slurm has): its workers are started with worker(). What it runs after that study
        is what the campaign queue lists (queue(): none, unless a test writes one)."""
        assert self.run("prepare", pool_id, CAMP, name, job="prep").wait() == 0, self.output("prep")
        return Pool(self.dpath / "_job_chain" / pool_id)

    def start(self, job: str, **kwargs):
        """`python -m job_chain_runner`, run by hand inside job `job`: a new chain over the campaign queue."""
        return self.run("run", job=job, **kwargs)

    def worker(self, pool: Pool, job: str, **kwargs):
        """`python -m job_chain_runner --pool <id>` as job `job`: a session of `pool`, as the chain submits them."""
        return self.run("run", "--pool", pool.pool_id, job=job, **kwargs)

    def pools(self, n: int = 1, timeout: float = 120) -> list[Pool]:
        """The pools started here, oldest first, once there are `n` of them (each wholly laid out)."""
        import time
        deadline = time.time() + timeout
        while True:
            pools = sorted((Pool(dpath) for dpath in (self.dpath / "_job_chain").glob("pool-*")), key=lambda pool: pool.pool_id)
            if len(pools) >= n and all(pool.fpath_sched.exists() for pool in pools):
                return pools
            assert time.time() < deadline, f"{len(pools)} pool(s), not {n}"
            time.sleep(0.05)

    def output(self, job: str, restart: int = 0) -> str:
        return (self.dpath / f"out.{job}.{restart}").read_text()[-6000:]

    def attempts(self, trial: str | None = None) -> list[dict]:
        """The stand-in driver's log: one record per finished attempt (of `trial`), in order of ending."""
        fpath = self.dpath / "driver.log"
        records = [json.loads(line) for line in fpath.read_text().splitlines()] if fpath.exists() else []
        return [rec for rec in records if trial is None or rec["trial"] == trial]

    def wait_for(self, name: str, timeout: float = 120) -> None:
        import time
        deadline = time.time() + timeout
        while not (self.dpath / name).exists():
            assert time.time() < deadline, f"{name} never appeared"
            time.sleep(0.05)


def events(pool: Pool, job: str | None = None, event: str | None = None) -> list[dict]:
    """The workers' journal records (of job `job`; of kind `event`), in time order."""
    records = []
    for fpath in pool.dpath_execs.glob("*.jsonl"):
        if job is None or fpath.name.split(".")[0] == job:
            records += [json.loads(line) for line in fpath.read_text().splitlines()]
    return sorted((rec for rec in records if event is None or rec["event"] == event), key=lambda rec: rec["t"])

def run_cluster(sandbox: Sandbox, pool: Pool, timeout: float = 240, walltime: float | None = None, max_running: int = 4,
                started: dict | None = None, **env) -> list:
    """Play scheduler for the pool's jobs until none is left: start a worker process for every PENDING job of the
    pool whose dependency (afterany) has ended, as RUNNING; when the process exits the job is COMPLETED / FAILED. A
    job the pool requeued (back to PENDING at a higher restart count, its process still up) has that process killed,
    as Slurm does, and is started again as a new execution. `walltime`: each execution's allocation length, from its
    start. `started`: {job: its process} for sessions already running -- the one a chain was started in by hand.
    Returns [(job, restart, exit code)] in order of ending."""
    import signal
    import time
    procs, ended, deadline = {job: (proc, 0) for job, proc in (started or {}).items()}, [], time.time() + timeout
    while True:
        jobs = sandbox.slurm.state()["jobs"]
        for job, (proc, restart) in list(procs.items()):
            if jobs[job]["restart"] > restart and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if proc.poll() is not None:
                del procs[job]
                ended.append((job, restart, proc.returncode))
                if jobs[job]["restart"] == restart:
                    sandbox.slurm.set(job, "COMPLETED" if proc.returncode == 0 else "FAILED")
        jobs = sandbox.slurm.state()["jobs"]
        pending = [job for job, rec in jobs.items() if rec["name"] == pool.job_name and rec["state"] == "PENDING" and job not in procs]
        for job in pending:
            after = jobs[job]["after"]
            if len(procs) < max_running and (after is None or jobs[after]["state"] not in _LIVE):
                sandbox.slurm.set(job, "RUNNING")
                end = None if walltime is None else time.time() + walltime
                procs[job] = (sandbox.worker(pool, job, restart=jobs[job]["restart"], end=end, **env), jobs[job]["restart"])
        if not procs and not pending:
            return ended
        if time.time() > deadline:
            for proc, _ in procs.values():
                os.killpg(proc.pid, signal.SIGKILL)
            raise AssertionError(f"the pool did not quiesce in {timeout} s: running {list(procs)}, pending {pending}, ended {ended}")
        time.sleep(0.1)
