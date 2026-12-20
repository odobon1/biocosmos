"""
python -m campaign_runner

Execution is driven by the queue in config/campaign_queue.yaml: its `campaigns` list names the campaigns to run,
in order. A campaign is a group of studies: CAMP runs every study defined under its config dir --
config/campaigns/CAMP/STUDY.yaml, one study per file, in name order -- each under
artifacts/CAMP/_study/STUDY/, less those switched off (`active: false` in the study's yaml); the dir's
_baseline_overrides.yaml is no study but the campaign's own baseline overrides. The queue runs one
trial at a time, and everything is re-read before each (_Queue.next_run): the queue file, the queued campaigns' config
dirs and every study's yaml. The next trial always goes to the earliest study in that order with one left to run,
so campaigns may be queued (at any position), study yamls added to a campaign's dir, studies switched on or off and
a study's matrix edited -- arms, coords, datasets added or removed, seeds added -- while the queue runs, whichever
study is under way, as well as between launches; a study that has run to its end is watched for an edit that
changes its plan (_plan_changed) and relaunched. The runner exits once no entry has a trial left to run (main).
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime, timedelta
from typing import NamedTuple
import ctypes
import faulthandler
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import traceback
import time
import uuid
import psutil
import resource
import torch
import yaml

from utils.config import (
    CLUSTER_SECTIONS,
    CFG_PARAM_ALIASES, 
    CFG_PARAM_VALUE_ALIASES, 
    CFG_UNIVERSAL_VALUE_ALIASES,
    CAMP_BASELINE_OVERRIDES_FNAME,
    StudyConfig,
    apply_baseline_overrides,
    apply_overrides,
    apply_dev_overrides,
    inject_snapshots,
    eval_regimes,
    field_kwargs,
    freeze_aliases,
    name_value,
    thaw_aliases,
    get_config_stats,
    get_config_train, 
    load_train_config_dict, 
    load_manifold_viz_config_dict, 
    load_aliases_config_dict, 
    load_camp_baseline_overrides,
    load_model_specific_config_dict, 
    load_dataset_specific_config_dict, 
    load_hardware_config_dict, 
    load_reporting_config_dict, 
    load_dev_config_dict, 
    load_htargs_config_dict,
    live_group,
    load_live_params,
    load_snapshot,
    reread_live,
    split_snapshot,
)
from utils.data import stage_img_cache
from utils.hardware import get_gpus, get_slurm_alloc, with_gpus
from utils.report import (
    update_chkpt_selection,
    update_metric_stats,
    update_arm_metrics,
    update_best_coord,
    update_dataset_metrics,
    update_phase_metrics,
    pick_best_coords,
)
from utils.train import ArtifactManager, ENV_SESSION, dpath_eval_seq, dpath_viz_cache
from utils.utils import atomic_write, dir_lock, load_pickle, save_pickle, save_json, load_json, update_json, central_now, commit_hash, TZ_CENTRAL
from utils import chkpt, stop
from utils.paths import cluster, paths
from utils.log import PrintLog

# Trial subprocesses (torchrun) inherit this env. expandable_segments lets the CUDA caching allocator
# hand the training step's reserved-but-unallocated pool to the large O(N^2) t-SNE buffers at eval time,
# preventing combined-set OOM (e.g. leps, N~94k). setdefault so an explicit shell override still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Offline HF Hub: a model's weights and tokenizer are read off the HF cache, but without these flags every rank
# still revalidates them against the Hub at every model load. Those unauthenticated requests get rate-limited,
# and a rank stalled past the NCCL timeout (600 s) fails DDP init's param-verify allgather for the whole trial.
# A model the cache doesn't hold is still downloaded into it, offline mode lifted for that load (models._hf_cached).
# setdefault so an explicit shell override still wins.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# No core dumps (inherited by the trial subprocesses): a rank the NCCL watchdog SIGABRTs otherwise
# writes a ~3 GB core file into the repo root.
resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))

# SIGUSR2 -> dump every thread's stack to stderr. The runner itself has hung post-crash before (wedged in
# trial teardown while the GPUs sat idle), so it gets the same from-outside diagnosis hook as the ranks
# (campaign_trial_runner registers its own; tools/babysit_gpus.py signals both).
faulthandler.register(signal.SIGUSR2, all_threads=True)

# This process's session -- a campaign_runner launch or a job-chain worker, with everything it starts: its trial
# subprocesses inherit the id and stamp their phase's clock under it (_start_clock). setdefault so a process started
# by a session -- a job chain's trial driver -- stays in it.
os.environ.setdefault(ENV_SESSION, uuid.uuid4().hex)


SEED0 = 4242  # first trial seed of the screening and refine phases; a phase's trial seeds are its first seed .. its first seed + n_trials - 1
SEED0_TRAINVAL = 42  # first trial seed of the trainval phase, which trains over a seed set of its own

def _seed0(phase: str) -> int:
    """The first seed of `phase`'s seed sweep. The screening and refine phases share theirs (a refine pick's first
    trials are its screening trials, copied over: _copy_refine_picks); the trainval phase has its own, which the test
    tree -- test.py's scores of the trainval models, one trial dir per trainval trial -- is laid out over as well."""
    return SEED0_TRAINVAL if phase in ("trainval", "test") else SEED0


def _relevant_stderr(stderr: str) -> str:
    """Drop pre-crash noise (eval progress bars, warnings) by keeping the
    captured stderr from the first Python traceback onward. tqdm and warnings
    are emitted while the trial runs, so the first 'Traceback (most recent call
    last):' marks where the relevant error content begins. Falls back to the
    full text when no traceback is present (e.g. a bare SIGKILL)."""
    marker = "Traceback (most recent call last):"
    idx = stderr.find(marker)
    return stderr if idx == -1 else stderr[idx:]

def _log_trial_error(dpath_trial: Path, idx_trial: int, n_trials: int, dataset: str, arm: str, coord: str,
                     exc: Exception, failure: str) -> None:
    """Log trial error to stdout and to error.log in the trial-seed's directory. `failure` is the
    aggregate cause over the fatal retry loop's crashes -- RAM / VRAM / Other when every crash was
    that one kind, Mixed when they span kinds -- written as a 'failure=' marker that
    PrintLog.manifest parses for the Failed section."""
    dpath_trial.mkdir(parents=True, exist_ok=True)
    fpath_error = dpath_trial / "error.log"
    # Format error message with context
    error_msg = (
        f"\n[{idx_trial}/{n_trials}] TRIAL FAILED\n"
        f"  trial={dpath_trial.name}, dataset={dataset}, arm={arm}, coord={coord}, failure={failure}"
    )
    stderr_body = None
    if isinstance(exc, subprocess.CalledProcessError):
        stderr = getattr(exc, "stderr", None)
        if stderr:
            stderr_body = _relevant_stderr(stderr)
    # Print to stdout
    print(error_msg, flush=True)
    # Write to error log file
    with open(fpath_error, "w") as f:
        f.write(error_msg + "\n")
        if stderr_body is not None:
            f.write("--- stderr ---\n")
            f.write(stderr_body + "\n")
        else:
            f.write(traceback.format_exc())

def _log_crash(dpath_trial: Path, exc: Exception) -> None:
    """Write a per-crash error log under TRIAL_IDX/errors/, one file per crash (recovered *or* fatal),
    creating the dir on demand so it exists only once a crash has actually happened. Files are named
    error-<n_examps_seen>-<k>.log: <n_examps_seen> is the trial's last-checkpointed example count read from
    trial_metadata.json (the crashed subprocess is gone, so progress comes off disk; 0 before the first
    checkpoint), and <k> is the next free index for that count (0 for the first crash there, so repeated
    crashes at the same checkpoint don't clobber). The fatal crash is additionally summarized in the
    trial-root error.log by _log_trial_error, which the manifest keys the 'Failed' bucket off of."""
    fpath_meta = dpath_trial / "trial_metadata.json"
    n_examps = load_json(fpath_meta)["progress"]["n_examps_seen"] if fpath_meta.exists() else 0
    dpath_errors = dpath_trial / "errors"
    dpath_errors.mkdir(parents=True, exist_ok=True)
    idxs = [int(p.stem.rsplit("-", 1)[1]) for p in dpath_errors.glob(f"error-{n_examps}-*.log")]
    k = max(idxs) + 1 if idxs else 0
    stderr = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
    body = _relevant_stderr(stderr) if stderr else traceback.format_exc()
    (dpath_errors / f"error-{n_examps}-{k}.log").write_text(body + "\n")

def _classify_crash(exc: Exception) -> str:
    """Bucket a trial crash by cause, from the subprocess's captured stderr (falls back to the
    exception text): 'vram' = CUDA OOM (a rank raised torch.OutOfMemoryError); 'ram' = cgroup OOM
    (the kernel SIGKILLed a rank or DataLoader worker over the job's RAM limit); 'other' = the rest.
    VRAM is checked first: a CUDA OOM's teardown can drag SIGKILL noise into stderr, but the
    reverse doesn't happen (a cgroup kill leaves no CUDA OOM traceback)."""
    stderr = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
    text = stderr if stderr else str(exc)
    if "CUDA out of memory" in text or "torch.OutOfMemoryError" in text:
        return "vram"
    if "SIGKILL" in text or "killed by signal: Killed" in text:
        return "ram"
    return "other"

def _halt_code(exc: Exception) -> int | None:
    """The exit code a failed trial ends the whole run with, or None for an ordinary crash (retried): the trial
    process reported a requested stop it has checkpointed, or a confirmed storage-full failure, by its marker line
    on stderr (utils.stop.exit_protocol -- torchrun flattens the worker's own exit code to 1, so the marker is what
    gets through). A storage-full error of the runner's own, launching the trial, counts the same."""
    stderr = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
    if stderr and stop.MARKER_STOPPED in stderr:
        return stop.EXIT_STOPPED
    if (stderr and stop.MARKER_STORAGE in stderr) or stop.storage_full(exc):
        return stop.EXIT_STORAGE
    return None

def _halt(code: int, reason: str, render_proc: subprocess.Popen | None) -> None:
    """End the run here, short of its queue, for a reason that is not an interrupt (utils.stop: a requested stop, a
    full disk): terminate the in-flight render as an interrupt does, say why, and exit with `code` -- what whoever
    launched the runner tells the endings apart by."""
    if render_proc is not None and render_proc.poll() is None:
        render_proc.terminate()
    print(f"campaign_queue: {reason} -- exiting queue (exit code {code})", flush=True)
    sys.exit(code)

def _render_phase_tables(camp_name: str, study_name: str, phase: str, regimes: dict) -> None:
    """Re-render every cross-coord level's tables/plots/workbooks (arm_summary, dataset_summary, phase_summary) of
    the phase from whatever is on disk, over its recorded matrix. A trial renders its own arm's and dataset's
    pngs at its end but the phase workbooks only once its seed has completed across the whole matrix (train.py),
    so a phase that ends mid-sweep -- one interrupted, or with a (dataset, arm, coord) that never succeeds --
    would otherwise leave the workbooks a sweep behind; and a plan edit that prunes the matrix changes every
    level's rows. Checkpoint selection is NOT redone: every completed trial already reselected its own (dataset,
    arm, coord) at its own trial end."""
    if phase == "trainval":  # runs no evals -> nothing to select or aggregate
        return
    cfg_stats = get_config_stats()
    ArtifactManager.dpath_phase = _dpath_phase(camp_name, study_name, phase)
    matrix = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["matrix"]
    for dataset, arms in matrix.items():
        for arm in arms:
            update_arm_metrics(dataset, arm, regimes, cfg_stats)
        update_dataset_metrics(dataset, regimes, cfg_stats)
    update_phase_metrics(regimes, cfg_stats)

def _bump_crash_counts(dpath_trial: Path, dpath_phase: Path, kind: str) -> None:
    """Increment n_crashes[kind] ('ram' | 'vram' | 'other', see _classify_crash) at the trial,
    coord, and study levels. The three counters are bumped independently rather than re-summed
    from the trials, so the coord and study totals stay accurate even when a trial's own counts are reset
    (a trial that never checkpointed is restarted from scratch; a trial dir is deleted by hand to rerun the
    trial). Each file seeds the zeroed dict at
    creation (study at kickoff, coord/trial by the subprocess), so a bump is a plain
    read-increment-save -- one critical section per file, under the lock its other writers take (update_json);
    the coord/trial files are guarded because a crash can precede the
    subprocess writing them, whereas phase_metadata.json always exists by the time any trial runs."""
    dpath_coord = dpath_trial.parents[1]
    for fpath in (
        dpath_trial / "trial_metadata.json",
        dpath_coord / "coord_metadata.json",
        dpath_phase / "phase_metadata.json",
    ):
        if fpath.exists():
            with update_json(fpath) as metadata:
                metadata["n_crashes"][kind] += 1

def _dpath_campaign(camp_name: str) -> Path:
    """The campaign's root dir, artifacts/CAMP/ -- holds camp_metadata.json, camp_baseline_config.json and, under
    _study/, its studies' dirs."""
    return paths["artifacts"] / camp_name

def _dpath_study(camp_name: str, study_name: str) -> Path:
    """The study's root dir, artifacts/CAMP/_study/STUDY/ -- holds study_metadata.json, study_baseline_config.json
    and, under _phase/, the phase dirs (screen/, refine/, trainval/, test/)."""
    return _dpath_campaign(camp_name) / "_study" / study_name

def _dpath_phase(camp_name: str, study_name: str, phase: str) -> Path:
    """A phase's dir, artifacts/CAMP/_study/STUDY/_phase/PHASE/ ('screen' | 'refine' | 'trainval' | 'test'): the root of every artifact the runner and
    that phase's trials write (_dataset/, phase_summary/, phase_metadata.json, phase_manifest.log,
    time.pkl, nccl_traces/)."""
    return _dpath_study(camp_name, study_name) / "_phase" / phase

def _dpath_coord(dpath_phase: Path, dataset: str, arm: str, coord: str) -> Path:
    """The coord dir holding (arm, coord)'s trials on `dataset` under a phase dir:
    PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD."""
    return dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord

def _dpath_trial(dpath_phase: Path, dataset: str, arm: str, coord: str, seed: int) -> Path:
    """A trial's dir under a phase dir: its coord dir's _trial/TRIAL_IDX, n the seed's 1-based index in the phase's
    seed sweep (its first seed -> 1, the next -> 2, ...) -- the phase being the phase dir's name (_dpath_phase, _seed0)."""
    return _dpath_coord(dpath_phase, dataset, arm, coord) / "_trial" / str(seed - _seed0(dpath_phase.name) + 1)

def _check_commit(camp_name: str) -> str:
    """The repo's HEAD commit, once a campaign already started has been held to it: a campaign is not resumed under
    other code than the commit its camp_metadata.json records (SystemExit) -- whichever of its studies is being
    relaunched, launched for the first time or has been added since -- unless the campaign's
    `operational.allow-commit-change` is on: the launch then goes ahead, and moves the campaign's record to this
    commit (_study_metadata). The switch is read off the campaign's config (_load_or_build_campaign_config) like any
    other param: as config/harness/operational.yaml reads now for a campaign that has it LIVE
    (config/harness/live.yaml), as it read at the campaign's first launch for one that froze it."""
    commit = commit_hash()
    fpath = _dpath_campaign(camp_name) / "camp_metadata.json"
    if fpath.exists() and (recorded := load_json(fpath)["commit"]) != commit \
            and not _load_or_build_campaign_config(camp_name)["train"]["operational"]["allow-commit-change"]:
        raise SystemExit(f"campaign '{camp_name}' runs at commit {recorded}, and the repo is now at {commit}: a "
                         f"campaign is not resumed under a different commit. Check {recorded[:10]} out to resume it, "
                         f"run its studies under a new campaign name, or switch allow-commit-change on "
                         f"(config/harness/operational.yaml) to move it to this one.")
    return commit

def _gpus_str(gpus: list) -> str:
    """One [type, count] of a metadata file's `gpus` (utils.hardware.get_gpus), as the runners print it."""
    gpu, n_gpus = gpus
    return f"{n_gpus} x {gpu}"

def _check_gpus(camp_name: str) -> list:
    """This session's GPUs (utils.hardware.get_gpus), once a campaign already started has been held to them: a
    campaign runs on one GPU type and count, so it is not resumed (SystemExit) on other GPUs than its
    camp_metadata.json records (`gpus`), nor at all once it has run on more than one kind -- whichever of its
    studies is being relaunched, launched for the first time or has been added since, under either runner -- unless
    `allow-mixed-gpus` is on: the launch then goes ahead, and puts these GPUs on the campaign's record
    (_study_metadata). The switch is this cluster's (hardware.yaml's section of it: utils.config.CLUSTER_SECTIONS),
    read off the campaign's config (_load_or_build_campaign_config) like any other param: as
    config/harness/hardware.yaml reads now for a campaign that has it LIVE (config/harness/live.yaml), as it read at
    the campaign's first launch for one that froze it."""
    gpus = get_gpus()
    fpath = _dpath_campaign(camp_name) / "camp_metadata.json"
    if fpath.exists() and (recorded := load_json(fpath)["gpus"]) != [gpus] \
            and not _load_or_build_campaign_config(camp_name)["hardware"][CLUSTER_SECTIONS[cluster]]["allow-mixed-gpus"]:
        raise SystemExit(f"campaign '{camp_name}' has run on {' and '.join(map(_gpus_str, recorded))}, and this session has "
                         f"{_gpus_str(gpus)}: a campaign is not run on more than one GPU type or count. Run its studies "
                         f"under a new campaign name, or switch allow-mixed-gpus on (config/harness/hardware.yaml, this "
                         f"cluster's section) to resume it on mixed GPUs.")
    return gpus

def _is_dirty(camp_name: str, study_name: str) -> bool:
    """Whether the code the study runs is not exactly its campaign's recorded commit's: the repo's tracked files differ from
    HEAD (staged or unstaged edits; untracked files don't count, as with `git describe --dirty`), or the study's
    own yaml, config/campaigns/CAMP/STUDY.yaml, is untracked (a study the commit doesn't have)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    return bool(git("status", "--porcelain", "--untracked-files=no")) or not git("ls-files", "--", f"config/campaigns/{camp_name}/{study_name}.yaml")

def _fpath_camp_config(camp_name: str) -> Path:
    """The campaign's frozen config snapshot, artifacts/CAMP/camp_baseline_config.json."""
    return _dpath_campaign(camp_name) / "camp_baseline_config.json"

def _fpath_study_config(camp_name: str, study_name: str) -> Path:
    """The study's frozen config snapshot, artifacts/CAMP/_study/STUDY/study_baseline_config.json."""
    return _dpath_study(camp_name, study_name) / "study_baseline_config.json"

def _load_snapshot(fpath: Path) -> dict:
    """A frozen config snapshot (a campaign's, a study's) off disk as one config (utils.config.load_snapshot: its
    live params as they were last re-read), its alias tables rebuilt (utils.config.thaw_aliases)."""
    cfg_snapshot = load_snapshot(fpath)
    cfg_snapshot["aliases"] = thaw_aliases(cfg_snapshot["aliases"])
    return cfg_snapshot

def _freeze_snapshot(cfg_snapshot: dict, fpath: Path) -> None:
    """Freeze a config snapshot at `fpath`, unless one is frozen there already: a snapshot is written once -- at the
    first launch whose validation it passed (_study_steps) -- in its two groups, {frozen, live}
    (utils.config.split_snapshot). The frozen group is only ever read back from then on; the live one is rewritten
    whenever a live param reads differently (_refresh_live). The alias tables ride as [value, alias] pairs on disk
    (utils.config.freeze_aliases), so their non-string keys survive the json round trip."""
    if not fpath.exists():
        fpath.parent.mkdir(parents=True, exist_ok=True)
        save_json(split_snapshot({**cfg_snapshot, "aliases": freeze_aliases(cfg_snapshot["aliases"])}), fpath)

def _load_config_files(stems=None) -> dict:
    """The config files a campaign's snapshot bundles, as they read NOW, each whole under its stem (`train`:
    config/train/general.yaml and the files merged with it) -- all of them, or those of `stems` alone."""
    loaders = {
        "train": load_train_config_dict,
        "hardware": load_hardware_config_dict,
        "manifold_viz": load_manifold_viz_config_dict,
        "model_specific": load_model_specific_config_dict,
        "dataset_specific": load_dataset_specific_config_dict,
        "reporting": load_reporting_config_dict,
        "dev": load_dev_config_dict,
        "htargs": load_htargs_config_dict,
    }
    return {stem: load() for stem, load in loaders.items() if stems is None or stem in stems}

def _refresh_live(cfg_snapshot: dict, fpath: Path, check=None) -> dict:
    """Bring a frozen snapshot's LIVE params (its `live` group: utils.config) up to the config files as they read
    NOW -- at every launch of its campaign's studies, and before every trial (_phase_steps; utils.job_chain.plan.launch).
    `cfg_snapshot` is updated IN PLACE, so whoever holds it reads the new values, and the live group of the file it
    was loaded from (`fpath`) is rewritten -- the frozen group there is never touched -- so the file shows the config
    in force. `check(candidate)`, where given, validates the snapshot the new values make before they are taken up.
    A re-read that fails -- a config file caught mid-edit, a live param its file no longer declares, a value `check`
    turns down -- is printed and the values in force kept: an edit never takes a running study down. Returns
    `cfg_snapshot`."""
    try:
        fresh = reread_live(cfg_snapshot, _load_config_files(cfg_snapshot["live"]))
        if fresh is not None and check is not None:
            check(fresh)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as e:
        print(f"live config params ({fpath.parent.name}/{fpath.name}): not re-read -- keeping the values in force until "
              f"it is fixed: {type(e).__name__}: {e}", flush=True)
        return cfg_snapshot
    if fresh is not None:
        cfg_snapshot.clear()
        cfg_snapshot.update(fresh)
        save_json({**load_json(fpath), "live": fresh["live"]}, fpath)
        print(f"live config params ({fpath.parent.name}/{fpath.name}): re-read -- now {json.dumps(fresh['live'])}", flush=True)
    return cfg_snapshot

def _load_or_build_campaign_config(camp_name: str) -> dict:
    """The campaign's config snapshot: loaded once it is frozen, built -- and not written -- until then.

    A campaign's config is frozen once, at its first launch -- the first launch of any of its studies, once every
    study of the campaign that is switched on has been validated over it (_study_steps: _validate_campaign,
    _freeze_snapshot): eight config sources are bundled into a single `artifacts/CAMP/camp_baseline_config.json`,
    shared by every study of the campaign and every phase of each, under the keys `train`, `hardware`,
    `manifold_viz`, `model_specific`, `dataset_specific`, `reporting`, `dev`, `htargs`. The `train` snapshot is
    derived from `config/train/general.yaml` and the files merged with it (with `config/train/dev.yaml`'s overrides folded in when
    `dev` is on); the other seven are `config/harness/hardware.yaml`, `config/harness/manifold_viz.yaml`,
    `config/train/model_specific.yaml`, `config/train/dataset_specific.yaml`,
    `config/harness/reporting.yaml`, `config/train/dev.yaml` and `config/train/htargs.yaml`. The
    campaign's own baseline overrides (config/campaigns/CAMP/_baseline_overrides.yaml: load_camp_baseline_overrides)
    are laid over the bundle (apply_baseline_overrides) -- they reach every one of those files -- so wherever they
    set a param the snapshot holds their value, not the config file's; its `baseline_overrides` key records them.
    A study does not build its trials from this snapshot directly but from its own, cut from it at the study's
    first launch (_load_or_build_study_config) and of the same shape. Every trial
    starts from the `train` snapshot and has the sibling snapshots injected per trial (as `hw`, `manifold-viz`,
    `model-specific`, `dataset-specific`, `reporting`, `dev-overrides`, `ht`). `ht` is injected
    before the arm / coord overrides are applied, since `ht.*` is a swept dimension. Re-applying the frozen
    `dev` overrides per trial is idempotent -- they are already folded into `train` -- but keeps a later
    `config/train/dev.yaml` edit out of the campaign.
    Model-family `opt` defaults are left unresolved in `train` (kept `null`) and filled per trial from the
    `model_specific` snapshot, so a per-arm/coord `model.arch.model-type` override still picks up the matching
    family's defaults; a null `general.n-epochs` / `general.n-chkpts` is likewise left unresolved and filled per trial from the
    `dataset_specific` snapshot as per the trial's dataset. Every later launch -- a relaunch (resume or matrix extension), another study of the
    campaign, a study added to it since -- reloads that
    snapshot rather than re-reading the YAML, so edits to any config file, or to the campaign's baseline overrides,
    after a campaign's first launch never alter that campaign -- all of its studies' trials, original or added
    later, train against the same frozen config.
    The one exception is the campaign's LIVE params: those config/harness/live.yaml lists at its first launch
    (`live`: utils.config.live_group). The snapshot holds them in a group of their own (utils.config: frozen / live),
    no baseline override sets them (apply_baseline_overrides), and every load re-reads them off the config files
    (_refresh_live) -- as does every trial's launch."""
    fpath = _fpath_camp_config(camp_name)
    if fpath.exists():
        return _refresh_live(_load_snapshot(fpath), fpath)

    files = _load_config_files()
    aliases = load_aliases_config_dict()
    return apply_baseline_overrides({
        **files,
        "train": apply_dev_overrides(files["train"], files["dev"]),
        "aliases": aliases,
        "baseline_overrides": {},
        "live": live_group(files, load_live_params()),
    }, load_camp_baseline_overrides(camp_name, aliases))

def _load_or_build_study_config(camp_name: str, study_name: str, cfg_camp: dict, baseline_overrides: dict) -> dict:
    """The study's config snapshot: loaded once it is frozen (`artifacts/CAMP/_study/STUDY/study_baseline_config.json`),
    built -- and not written -- until then: its campaign's (`cfg_camp`) with the study's own `baseline_overrides`
    -- its yaml's baseline-overrides -- laid over it (apply_baseline_overrides), so where the campaign and the
    study both set a param the study's value holds. It is frozen at the study's first launch, once every arm x
    coord's config has been built over it (_study_steps). From then on it is what every trial of the study, in
    every phase, is built from (_build_trial_cfg_dict) -- its arm's and its coord's overrides laid over it in turn,
    the last word on any param they set -- and what the study's tables, renders and test run read their settings
    off. Every later launch reloads the file: as with the config files after the campaign's first launch, an edit
    of the yaml's baseline-overrides after the study's never reaches the study. Its live params are its campaign's
    (the snapshot is cut with the campaign's `live` group), re-read at every load as the campaign's are
    (_refresh_live)."""
    fpath = _fpath_study_config(camp_name, study_name)
    if fpath.exists():
        return _refresh_live(_load_snapshot(fpath), fpath)
    return apply_baseline_overrides(cfg_camp, baseline_overrides)

def _alias_tables(aliases: dict | None):
    """The three name-alias tables: a study's FROZEN aliases (its config snapshot's) when they are supplied (so its
    arm / coord names can never shift mid-campaign), else the live ones loaded at import."""
    if aliases is None:
        return CFG_PARAM_ALIASES, CFG_PARAM_VALUE_ALIASES, CFG_UNIVERSAL_VALUE_ALIASES
    cfg_aliases = aliases["config"]
    return cfg_aliases["param"], cfg_aliases["param-value"], cfg_aliases["universal-value"]

def _camp_aliases(camp_name: str) -> dict:
    """The alias tables a campaign's yamls are read under (the aliases their override keys may be written as:
    utils.config.override_key): its frozen copy once it has launched, config/harness/aliases.yaml as it reads now
    -- what its launch would freeze -- until then."""
    fpath = _fpath_camp_config(camp_name)
    return _load_snapshot(fpath)["aliases"] if fpath.exists() else load_aliases_config_dict()

def _alias_pair(k: str, v, aliases: dict | None = None) -> str:
    """Render one override as a 'key--value' name component -- a double dash between the two, since either may
    carry single ones of its own (loss.wting.focal-gamma--2.0, LR--1e-4) -- with the key mapped through
    CFG_PARAM_ALIASES and the value spelled by utils.config.name_value: through CFG_PARAM_VALUE_ALIASES (per
    original key), falling back to CFG_UNIVERSAL_VALUE_ALIASES (key-independent) when no per-key alias exists,
    e.g. ('general.batch-size', 2048) -> 'BS--2k'."""
    param, param_value, universal = _alias_tables(aliases)
    return f"{param.get(k, k)}--{name_value(k, v, param_value, universal)}"

def _derive_item_name(item: dict, aliases: dict | None = None) -> str:
    """Name an unnamed `ablation-arms` item by its overrides: _alias_pair components
    joined by '_', e.g. {'loss1.targ': 'mp', 'general.batch-size': 2048} -> 'Targ--MP_BS--2k'."""
    return "_".join(_alias_pair(k, v, aliases) for k, v in item.items())

def _item_name(item: dict, aliases: dict | None = None) -> str | None:
    """The name component an item contributes: its explicit 'name', or a name derived from its
    overrides via _derive_item_name when 'name' is absent. An explicit 'name: null' returns
    None -- the item contributes no component and is skipped when member names are joined."""
    return item["name"] if "name" in item else _derive_item_name(item, aliases)

def _expand_combo_lists(item: dict, aliases: dict | None = None) -> list[dict]:
    """Expand an item's combo lists (list-valued overrides) into scalar items, one per combination
    of list values; several combo lists in one item cross with each other, the last-listed key
    varying fastest. The chosen 'key--value' pairs always show in the name: appended to an
    explicit 'name' (e.g. {'general.batch-size': [1024, 2048], 'name': 'hp'} -> 'hp_BS--1k', 'hp_BS--2k'),
    or picked up by _derive_item_name like any other override when the item is unnamed."""
    list_keys = [k for k, v in item.items() if k != "name" and isinstance(v, list)]
    if not list_keys:
        return [item]
    expanded = []
    for values in itertools.product(*(item[k] for k in list_keys)):
        chosen = dict(zip(list_keys, values))
        scalar_item = {k: chosen.get(k, v) for k, v in item.items()}
        if item.get("name") is not None:
            scalar_item["name"] = "_".join([item["name"], *(_alias_pair(k, chosen[k], aliases) for k in list_keys)])
        expanded.append(scalar_item)
    return expanded

def _expand_combo_groups(combo_groups: list[list[dict]], param: str, aliases: dict | None = None) -> list[tuple[str, dict]]:
    """Expand the study yaml's `ablation-arms` (`param`, the name the errors give the list) from its combo
    groups into the full list of (name, overrides) members, the arms.

    The list is a list of combo groups; each combo group is a list of partial members (a dict of
    dotted-key overrides plus an optional 'name'; an item without one is named from its overrides
    via _derive_item_name, e.g. {'loss1.targ': 'mp'} -> 'Targ--MP'). An override value given as a
    list is a combo list: the item is first expanded into one partial member per combination of its
    list values, named per _expand_combo_lists. The members are the Cartesian product across combo
    groups: one partial member is drawn from each combo group and merged into one member, its name
    the parts' names joined by '_' in combo-group order (e.g. 'hp' x '2k' -> 'hp_2k'). A single
    combo group expands to its items unchanged. Combo groups are independent dimensions, so no
    override key may appear in more than one combo group -- a shared key would have two values
    fighting to define it when parts merge.

    An item may set 'name' explicitly to null: it then contributes no name component and is skipped
    in the join (e.g. 'hp' x null -> 'hp'). At most one item per combo group may be null (two would
    give two members the same name), and at least one combo group must have all its items named
    (else the all-null combination would yield an empty name)."""
    if not combo_groups:
        raise ValueError(f"{param} must list at least one combo group.")
    combo_groups = [
        [scalar_item for item in group for scalar_item in _expand_combo_lists(item, aliases)]
        for group in combo_groups
    ]
    group_keys = [
        {k for item in group for k in item if k != "name"}
        for group in combo_groups
    ]
    for (i, keys_i), (j, keys_j) in itertools.combinations(enumerate(group_keys), 2):
        shared = keys_i & keys_j
        if shared:
            raise ValueError(
                f"{param} key(s) {sorted(shared)} collide between combo groups {i} and {j}; "
                f"each override key must belong to exactly one combo group."
            )

    null_counts = [
        sum("name" in item and item["name"] is None for item in group)
        for group in combo_groups
    ]
    for i, n_null in enumerate(null_counts):
        if n_null > 1:
            raise ValueError(
                f"{param} combo group {i} has {n_null} items with `name: null`; at most one item per combo "
                f"group may set `name: null`."
            )
    if all(n_null > 0 for n_null in null_counts):
        raise ValueError(
            f"every {param} combo group has an item with `name: null`; at least one combo group must have "
            f"all its items named, else the all-null combination yields an empty name."
        )

    members = []
    seen_names: set[str] = set()
    for combo in itertools.product(*combo_groups):
        name = "_".join(
            part for item in combo if (part := _item_name(item, aliases)) is not None
        )
        if name in seen_names:
            raise ValueError(f"Duplicate {param} name: {name}")
        seen_names.add(name)
        payload = {k: deepcopy(v) for item in combo for k, v in item.items() if k != "name"}
        members.append((name, payload))
    return members

def _expand_hpo_coords(hpo_coords: list[dict], aliases: dict | None = None) -> list[tuple[str, dict]]:
    """Expand the study yaml's `hpo-coords` into the full list of (name, overrides) coords.

    The list is flat, one sweep variable per entry: a single override key assigned the list of values it takes (a
    one-value list pins it; StudyConfig checks the shape, and that no key is listed twice). The coords are the
    Cartesian product of the variables' values -- always a full grid, the first-listed variable varying slowest --
    each named by its 'key--value' pairs (_alias_pair) joined by '_' in the yaml's order, its overrides keyed in
    that order too: [{'lr.init': [2.0e-5, 2.0e-4]}, {'general.batch-size': [1024, 2048]}] -> 'LR--2e-5_BS--1k',
    'LR--2e-5_BS--2k', 'LR--2e-4_BS--1k', 'LR--2e-4_BS--2k'. A coord takes no explicit name, and no entry ties two keys'
    values together.

    An empty list is a study with no sweep: the one coord 'base', with no overrides."""
    if not hpo_coords:
        return [("base", {})]
    variables = {k: values for variable in hpo_coords for k, values in variable.items()}
    coords = []
    seen_names: set[str] = set()
    for combo in itertools.product(*variables.values()):
        payload = dict(zip(variables, deepcopy(combo)))
        name = "_".join(_alias_pair(k, v, aliases) for k, v in payload.items())
        if name in seen_names:
            raise ValueError(f"Duplicate hpo-coords name: {name}")
        seen_names.add(name)
        coords.append((name, payload))
    return coords

def _expand_matrix(ablation_arms: list[list[dict]], hpo_coords: list[dict], aliases: dict | None = None,
                   baseline_overrides: dict | None = None) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """(arms, coords): the study's arms expanded from `ablation-arms` (_expand_combo_groups) and its coords from
    `hpo-coords` (_expand_hpo_coords). Every arm is crossed with every coord and both are laid over the study's
    baseline config, which its `baseline-overrides` went into (_load_or_build_study_config) -- the three override
    sets of a study yaml merging into one trial config, so they form ONE override space: a key may appear in
    exactly one of them (a key in two would have two values fighting to define it). baseline-overrides is
    nameless -- it is not expanded and never reaches a name, so the arms and coords read exactly as they would
    with it empty."""
    arms = _expand_combo_groups(ablation_arms, "ablation-arms", aliases)
    coords = _expand_hpo_coords(hpo_coords, aliases)
    keys = {"ablation-arms": {k for _, payload in arms for k in payload},
            "hpo-coords": {k for _, payload in coords for k in payload},
            "baseline-overrides": set(baseline_overrides or {})}
    for a, b in (("ablation-arms", "hpo-coords"), ("baseline-overrides", "ablation-arms"),
                 ("baseline-overrides", "hpo-coords")):
        shared = keys[a] & keys[b]
        if shared:
            raise ValueError(
                f"override key(s) {sorted(shared)} appear in both {a} and {b}; "
                f"each override key must belong to exactly one of baseline-overrides / ablation-arms / hpo-coords."
            )
    return arms, coords

def _write_overrides(dpath_coord: Path, arm_payload: dict, coord_payload: dict) -> None:
    """The coord dir's overrides.json: the declared overrides kept apart under 'arm' / 'coord' (the stats
    overrides bands read the two sides separately; laid over the study's study_baseline_config.json they give a
    trial's effective config again -- test.py, tools.regen_learning_curves), each side's keys in declaration order
    -- the study yaml's, the arm's combo groups first to last and the coord's variables as listed
    (_expand_combo_groups' / _expand_hpo_coords' payload order)."""
    dpath_coord.mkdir(parents=True, exist_ok=True)
    with atomic_write(dpath_coord / "overrides.json", "w") as f:  # rewritten at every trial launch of the coord, under its readers
        json.dump({"arm": arm_payload, "coord": coord_payload}, f, indent=2)

def _iter_seeds(phase: str, n_trials: int) -> list[int]:
    seed0 = _seed0(phase)
    return list(range(seed0, seed0 + n_trials))

def _matrix_items(matrix: dict) -> dict[str, list]:
    """The distinct datasets / arms / coords a {dataset: {arm: [coords]}} matrix plans, each in first-seen order."""
    return {
        "datasets": list(matrix),
        "arms": list(dict.fromkeys(arm for arms in matrix.values() for arm in arms)),
        "coords": list(dict.fromkeys(coord for arms in matrix.values() for coords in arms.values() for coord in coords)),
    }

def _prune_removed(camp_name: str, study_name: str, phase: str, prev_seeds: list, seeds: list, prev: dict, matrix: dict,
                   regimes: dict) -> bool:
    """Delete the artifacts of every dataset / arm / coord / seed the phase's recorded plan (`prev_seeds`, `prev`: the
    plan last applied) has that the current plan (`seeds`, `matrix`) drops -- an item removed from the study yaml, a
    seed count lowered, or a refine pick replaced by a new screening best:
    its dir under _dataset/ (the dataset), _dataset/DATASET/_arm/ (the arm) or .../_coord/ (the coord), trials
    and stats included, or, for a seed, its trial dir (.../_trial/TRIAL_IDX) under every coord the plan keeps, so the
    tree mirrors the plan (a dir that never came to exist -- the item's trials never launched -- needs nothing). What
    the trainval phase drops goes from the study's test tree as well (artifacts/CAMP/_study/STUDY/_phase/test/, test.py's
    scores of the trainval models, laid out the same way). A coord a trial went from has its checkpoint selection and
    coord_summary redone over the trials it has left (update_chkpt_selection / update_metric_stats, as at a trial
    completion: both aggregate over the coord's completed trials, and a shrink brings no completion of its own to
    redo them at) -- not in the trainval phase, which runs no evals. Returns whether anything was dropped."""
    dpath_phase = _dpath_phase(camp_name, study_name, phase)
    roots = [dpath_phase] + ([_dpath_phase(camp_name, study_name, "test")] if phase == "trainval" else [])
    removed = []  # (label, dir relative to a phase root)
    kept = []  # the coords `prev` has that `matrix` keeps, (dataset, arm, coord)
    for dataset, arms in prev.items():
        if dataset not in matrix:
            removed.append((f"dataset {dataset}", Path("_dataset") / dataset))
            continue
        for arm, coords in arms.items():
            if arm not in matrix[dataset]:
                removed.append((f"arm {dataset}/{arm}", Path("_dataset") / dataset / "_arm" / arm))
                continue
            for coord in coords:
                if coord in matrix[dataset][arm]:
                    kept.append((dataset, arm, coord))
                else:
                    removed.append((f"coord {dataset}/{arm}/{coord}", _dpath_coord(Path(), dataset, arm, coord)))
    for label, rel in removed:
        for root in roots:
            if (root / rel).exists():
                shutil.rmtree(root / rel)
        print(f"Study: '{camp_name}/{study_name}' {phase}: removed {label}", flush=True)
    seeds_removed = [seed for seed in prev_seeds if seed not in seeds]
    shrunk = set()  # the kept coords a trial actually went from
    for seed in seeds_removed:
        for root in roots:
            for combo in kept:
                dpath_trial = _dpath_trial(root, *combo, seed)
                if dpath_trial.exists():
                    shutil.rmtree(dpath_trial)
                    shrunk.add(combo)
        print(f"Study: '{camp_name}/{study_name}' {phase}: removed seed {seed}", flush=True)
    if shrunk and phase != "trainval":
        cfg_stats = get_config_stats()
        ArtifactManager.dpath_phase = dpath_phase
        for combo in kept:
            if combo in shrunk:
                ArtifactManager.dataset = combo[0]
                ArtifactManager.dpath_coord = _dpath_coord(dpath_phase, *combo)
                update_chkpt_selection(regimes, cfg_stats)
                update_metric_stats(regimes, cfg_stats)
    return bool(removed or seeds_removed)

def _enable_child_subreaper() -> None:
    """Become the reaper for orphaned descendants. torch elastic starts each
    rank in its own session, so when a rank is SIGKILLed (e.g. OOM) its
    DataLoader workers orphan to init and escape any process-group kill from
    here. As a subreaper we inherit them instead, so _reap_subtree can find
    and kill them."""
    PR_SET_CHILD_SUBREAPER = 36
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    except OSError:
        pass

def _reap_subtree(grace: float = 10.0, spare_root: int | None = None) -> None:
    """SIGKILL and reap every descendant process (torchrun, ranks, DataLoader
    workers). Relies on _enable_child_subreaper so orphaned workers reparent
    here and show up as descendants. A background render worker (spare_root and
    its subtree) is left alone so it can keep rendering through the next trial.

    SIGINT and SIGTERM are blocked for the duration of the teardown so a second
    Ctrl-C (or a SIGTERM) arriving mid-reap can't abort the kill loop and leak
    live GPU procs into the next trial; the pending signal is held and delivered
    once the subtree is fully reaped, then propagates as usual to the handler."""
    # Arm the block as the very first action so the whole teardown is covered. Standard signals do not queue:
    # any number of SIGINT/SIGTERM that arrive while blocked coalesce to a single pending one, so triple-,
    # quadruple-, N-Ctrl-C are all handled identically -- one KeyboardInterrupt is delivered after the reap.
    try:
        prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    except (ValueError, OSError):
        prev_mask = None  # unsupported / off main thread: reap unguarded rather than fail
    try:
        parent = psutil.Process()
        spare: set[int] = set()
        if spare_root is not None:
            try:
                rp = psutil.Process(spare_root)
                spare = {rp.pid, *(c.pid for c in rp.children(recursive=True))}
            except psutil.NoSuchProcess:
                pass
        deadline = time.time() + grace
        while True:
            procs = [p for p in parent.children(recursive=True) if p.pid not in spare]
            if not procs:
                return
            for p in procs:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(procs, timeout=2)
            if time.time() >= deadline:
                return
    finally:
        if prev_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

def _stash_nccl_dumps(dpath_phase: Path) -> None:
    # Tuck any flight-recorder dump files from the phase dir into nccl_traces/,
    # creating the dir only when a dump actually exists.
    fpaths = list(dpath_phase.glob("nccl_trace_*"))
    if not fpaths:
        return
    dpath_traces = dpath_phase / "nccl_traces"
    dpath_traces.mkdir(exist_ok=True)
    for fpath in fpaths:
        try:
            fpath.rename(dpath_traces / fpath.name.removeprefix("nccl_trace_"))
        except FileNotFoundError:
            # another attempt of the phase, ending at the same moment, stashed it first (a job chain's workers
            # run several at a time, and each stashes every dump the phase dir holds)
            pass

def _build_trial_cfg_dict(cfg_snapshot: dict, camp_name: str, study_name: str, phase: str, arm: str, coord: str,
                          overrides: dict, seed: int, dataset: str, idx_seed: int,
                          idx_trial: int | None = None, n_trials_total: int | None = None, chkpt_stop: int | None = None) -> dict:
    """Effective per-trial config dict: the study's frozen snapshot (_load_or_build_study_config) + trial identity
    (incl. the phase whose tree the trial writes to) + the trainval phase's `chkpt-stop` (phase-level settings laid
    over the snapshot: the trainval partition, and the checkpoint training stops at; not overrides, so not recorded
    as such) + the merged arm + coord overrides."""
    cfg_dict = deepcopy(cfg_snapshot["train"])
    cfg_dict["campaign"] = camp_name
    cfg_dict["study"] = study_name
    cfg_dict["phase"] = phase
    cfg_dict["arm"] = arm
    cfg_dict["coord"] = coord
    cfg_dict["seed"] = seed
    cfg_dict["dataset"] = dataset
    cfg_dict["idx-seed"] = idx_seed
    cfg_dict["idx-trial"] = idx_trial
    cfg_dict["n-trials-total"] = n_trials_total
    inject_snapshots(cfg_dict, cfg_snapshot)
    cfg_dict["_overrides"] = overrides
    if chkpt_stop is not None:
        cfg_dict["split"]["train-pt"] = "trainval"
        cfg_dict["chkpt-stop"] = chkpt_stop
    return apply_overrides(cfg_dict, overrides)

def _run_trial_subprocess(cfg_dict: dict, spare_render_pid: int | None = None) -> None:
    cmd = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=auto",
        "-m",
        "campaign_trial_runner",
        "--cfg-json",
        json.dumps(cfg_dict),
    ]

    # Enable the NCCL flight recorder for this trial: a per-rank ring buffer of the most recent collectives
    # that is dumped on a watchdog timeout, so a hang leaves a trace naming which collective each rank was
    # stuck on (and its state: scheduled/started/completed) — far more than the one-line "last enqueued/
    # completed" the crash log otherwise gives. The C++ writer won't create parent dirs (a dump into a
    # missing dir is silently lost), so dumps target a prefix at the phase dir (always exists, even before
    # the trial's own dir does) and are stashed into nccl_traces/ post-trial — the dir exists only if some
    # trial actually dumped. The per-trial prefix keeps trials from clobbering each other. Analyze with
    # `torchfrtrace`.
    dpath_phase = _dpath_phase(cfg_dict["campaign"], cfg_dict["study"], cfg_dict["phase"])
    env = os.environ.copy()
    env.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")  # collectives retained per rank
    env.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
    env.setdefault(
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE",
        str(dpath_phase / f"nccl_trace_{cfg_dict['arm']}_{cfg_dict['coord']}_{cfg_dict['dataset']}_{cfg_dict['seed']}_rank"),
    )

    # start_new_session isolates torchrun from the terminal's Ctrl-C so the
    # study drives teardown itself (via _reap_subtree) rather than racing
    # torchrun's own signal handling.
    proc = subprocess.Popen(
        cmd,
        stdout=None,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env=env,
    )

    # Drain stderr in a thread: when a rank is SIGKILLed (e.g. OOM), its
    # DataLoader workers are orphaned but keep the stderr pipe's write end open,
    # so a read-until-EOF loop in this process would hang forever even after
    # torchrun itself exits.
    stderr_chunks: list[bytes] = []
    def _drain() -> None:
        assert proc.stderr is not None
        while chunk := proc.stderr.read1(4096):
            sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()
            stderr_chunks.append(chunk)

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()

    try:
        if stop.stop_enabled():
            # opt-in checkpoint-and-stop (utils.stop): wake every second to pass a stop signalled to this process
            # on to the trial, which checkpoints at its next batch boundary and exits on its own
            while True:
                try:
                    return_code = proc.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    stop.relay_stop()
        else:
            return_code = proc.wait()
    finally:
        # Tear down the entire descendant subtree on any exit from the wait.
        # Covers normal crash recovery (orphaned DataLoader workers left by a
        # SIGKILLed rank, which would otherwise keep leaking into the cgroup
        # memory budget of later trials) and Ctrl-C / SIGTERM of the study
        # (the detached trial would otherwise keep running). A process-group
        # kill is insufficient: elastic puts each rank in its own session.
        # Each step is stamped: the runner has wedged somewhere in this teardown before (job idle until
        # the cluster watchdog killed it, nothing in the log), so the last stamp pins the frozen step.
        print(f"trial_teardown: reaping subtree [{central_now()}]", flush=True)
        _reap_subtree(spare_root=spare_render_pid)
        print(f"trial_teardown: stashing nccl dumps [{central_now()}]", flush=True)
        _stash_nccl_dumps(dpath_phase)

    # Bounded: don't re-hang if a worker is wedged in uninterruptible sleep and
    # still holding the pipe; the daemon thread is torn down at interpreter exit.
    print(f"trial_teardown: joining stderr reader [{central_now()}]", flush=True)
    reader.join(timeout=30)
    print(f"trial_teardown: done [{central_now()}]", flush=True)

    if return_code != 0:
        stderr_data = b"".join(stderr_chunks)
        stderr_body = "\n".join(stderr_data.decode(errors="replace").splitlines())
        raise subprocess.CalledProcessError(return_code, cmd, stderr=stderr_body)

def _check_trial_completion(dpath_trial: Path) -> bool:
    fpath_metadata_trial = dpath_trial / "trial_metadata.json"
    if not fpath_metadata_trial.exists():
        complete = False
    else:
        metadata_trial = load_json(fpath_metadata_trial)
        complete = metadata_trial["complete"]
    return complete

def _mark_trial_complete(dpath_trial: Path) -> None:
    # marked only after a clean subprocess exit, so a mid-finalization crash never leaves a
    # trial falsely flagged complete (which would make a re-run skip it instead of resuming) -- and BEFORE its
    # recovery checkpoints are deleted (_remove_chkpts), so no crash in between leaves a finished trial that
    # reads as an unfinished one with nothing to resume from. Whether the trial has a post-trial render to get goes on
    # record with it (render_owed): the render clears that at its own end (tools.regen_manifold_viz.render_trial), so
    # one that was cut off -- the run interrupted, stopped or killed with it in flight -- is redone by the next
    # launch (_phase_steps; a job chain: utils.job_chain.plan) instead of by hand
    render_owed = _trial_has_manif_cache(dpath_trial)
    with update_json(dpath_trial / "trial_metadata.json") as metadata_trial:
        metadata_trial["complete"] = True
        metadata_trial["render_owed"] = render_owed

def _render_owed(dpath_trial: Path) -> bool:
    """Whether a completed trial's post-trial render is still to be done (_mark_trial_complete)."""
    return load_json(dpath_trial / "trial_metadata.json")["render_owed"]

def _remove_chkpts(dpath_trial: Path) -> None:
    """Delete a completed trial's recovery checkpoints (chkpts/: it only holds in_progress/ -- no weights are saved
    there). Called once the trial is recorded complete, and again whenever a completed trial is found still
    carrying them (_phase_steps), so a deletion that fails -- or a run that dies before it -- costs disk until the
    next launch, never the trial: the failure is reported and the trial stays complete."""
    try:
        shutil.rmtree(dpath_trial / "chkpts")
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"WARNING: could not delete {dpath_trial / 'chkpts'} ({e!r}) -- the trial is complete regardless; "
              f"a relaunch retries the deletion.", flush=True)

def _render_trial_rel(camp_name: str, study_name: str, phase: str, trial: tuple) -> str:
    """A trial's artifacts path relative to artifacts/, from its (dataset, arm, coord, seed) -- the form
    tools.regen_manifold_viz takes."""
    dataset, arm, coord, seed = trial
    return (f"{camp_name}/_study/{study_name}/_phase/{phase}/_dataset/{dataset}/_arm/{arm}/_coord/{coord}/_trial/"
            f"{seed - _seed0(phase) + 1}")

def _spawn_render(camp_name: str, study_name: str, phase: str, trial: tuple) -> subprocess.Popen:
    """Spawn the post-trial manifold-viz render as a detached, CPU-only process so it overlaps the next
    trial's training. It renders purely from the trial's cached projections.npz (no GPU/DDP), using the
    study's frozen config snapshot. CUDA_VISIBLE_DEVICES is cleared so it never contends for the GPUs,
    and the worker is held to a quarter of the cores so it doesn't oversubscribe the next trial's
    dataloaders -- the render has the whole next trial to finish, so it can afford to go slow. That core
    budget is enforced twice over: RENDER_MAX_WORKERS caps the plot-job process fan-out, and the
    numba/BLAS thread caps hold the UMAP stage (NN-descent + layout run numba-parallel), which runs
    single-process BEFORE that fan-out and would otherwise burst to every core.
    The returned proc carries `camp_name` / `study_name` / `phase` / `trial` (the (dataset, arm, coord, seed) it renders)
    as attributes, which _reconcile_render reads to tell whether a plan about to be applied touches the
    render's tree."""
    cmd = [sys.executable, "-m", "tools.regen_manifold_viz", _render_trial_rel(camp_name, study_name, phase, trial),
           "snapshot"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cap = str(max(1, len(os.sched_getaffinity(0)) // 4))
    for var in ("RENDER_MAX_WORKERS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, cap)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    proc.camp_name, proc.study_name, proc.phase, proc.trial = camp_name, study_name, phase, trial
    return proc

def _kill_render(render_proc: subprocess.Popen) -> None:
    """SIGKILL the render worker's whole process group (start_new_session made it a group leader, and its
    plot jobs fan out as subprocesses that a plain terminate() of the worker alone would orphan mid-write)
    and reap it. Only for a render whose output is forfeit (_reconcile_render): there is nothing worth
    letting finish, and the arm flock it may hold is released by the OS."""
    try:
        os.killpg(render_proc.pid, signal.SIGKILL)
    except ProcessLookupError:  # the group exited between the caller's poll and the kill
        pass
    render_proc.wait()

def _reconcile_render(render_proc: subprocess.Popen | None, camp_name: str, study_name: str, phase: str,
                      plans_new: list) -> subprocess.Popen | None:
    """Settle the in-flight render against the plans _phase_steps is about to apply, never parking the GPUs
    for the render's duration (~1.5 h on leps, past the cluster's 1-hour 0%-utilization cancellation).
    Another study's render rides through untouched: no plan here reaches its tree. A render of this
    study whose trial the reconciled plan of its own phase drops is killed before the prune deletes the
    dir it is writing (_prune_removed) -- its output goes with the dir anyway, and left alive its mkdirs
    would resurrect a metadata-less stub of the dir that trips every _trial_dpaths sweep after. A screen
    render whose coord the refine plan picked, with the pick-copy still ahead, gets a bounded wait
    (_copy_refine_picks must not copytree a dir being written, and the copy should carry the finished
    stills), then is killed if still running -- the copy proceeds without the remaining stills, and the
    render stays owed (render_owed, which the copy carries): the refine copy's is redone as the refine phase
    skips over it, the screen trial's own at the next launch (printed). Every other render runs on: the plans
    touch nothing it reads or writes (its trial dir and its arm's best_coord/ mirror, all in a kept trial's
    tree). Returns the render still in flight, or None when it ended here."""
    if (render_proc is None or (render_proc.camp_name, render_proc.study_name) != (camp_name, study_name)
            or render_proc.poll() is not None):
        return render_proc
    trial_rel = _render_trial_rel(camp_name, study_name, render_proc.phase, render_proc.trial)
    phases_planned = _PHASES[:len(plans_new)]
    if render_proc.phase in phases_planned:
        plan = plans_new[phases_planned.index(render_proc.phase)]
        if render_proc.trial not in plan.trials():
            print(f"render of {trial_rel} killed: the new plan prunes its trial", flush=True)
            _kill_render(render_proc)
            return None
    if phase == "refine" and render_proc.phase == "screen":
        dataset, arm, coord, _ = render_proc.trial
        rel = Path("_dataset") / dataset / "_arm" / arm / "_coord" / coord
        if coord in plans_new[-1].matrix[dataset][arm] and not (_dpath_phase(camp_name, study_name, "refine") / rel).exists():
            try:
                # half the cluster's 1-hour 0%-GPU window: a short render (CUB: minutes) finishes and the
                # pick-copy carries its stills; a long one is killed with margin to spare
                render_proc.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                print(f"render of {trial_rel} killed: its coord is a refine pick about to be copied -- it stays "
                      f"owed: the refine copy's is redone as the refine phase gets to it, its own at the next "
                      f"launch", flush=True)
                _kill_render(render_proc)
            return None
    return render_proc

def _trial_has_manif_cache(dpath_trial: Path) -> bool:
    """Whether this trial actually produced any manifold-viz cache worth post-trial rendering.

    Most trials may sit outside the manifold_viz seed window; those write no projections/embeddings, so
    spawning the detached render worker would just start Python to discover there is nothing to do.
    """
    dpath_evals = dpath_eval_seq(dpath_trial)
    if not dpath_evals.exists():
        return False
    for d in dpath_evals.iterdir():
        if any((dpath_viz_cache(d) / name).exists() for name in ("projections.npz", "embs.npz")):
            return True
    return False

def _raise_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt

def _del_base_eval_cache() -> None:
    dpath = paths["root"] / "base_eval_cache"
    if dpath.exists():
        shutil.rmtree(dpath)
        print("deleted base_eval_cache/ (del-base-eval-cache)", flush=True)

def _study_metadata(camp_name: str, study_name: str, runner: str) -> None:
    """Put a study's launch on record -- its campaign's, then its own.
    artifacts/CAMP/camp_metadata.json is created on the first launch of any study of the campaign, stamping the
    campaign's datetime_start, the `commit` it runs at (the repo's HEAD) and the GPUs it runs on (`gpus`: that
    launch's session's [type, count], utils.hardware.get_gpus). Every later launch of a study of it -- a
    relaunch, another of its studies, one added since -- has to be at that commit (_check_commit); one that the
    campaign's `operational.allow-commit-change` lets through at another moves the record to it, and says so: the
    campaign runs at the new commit from there on. Its GPUs likewise: a later launch has to be on that type and
    count (_check_gpus), and one that `allow-mixed-gpus` lets through on others adds them to the record, and says
    so -- `gpus` lists every [type, count] the campaign has been worked on with, once each, in order of first use,
    as it does at each level below, each for what was worked on there: the study's here (its launches), a phase's
    at each application of its plan (_phase_metadata), a trial's as it runs -- which puts its session's on the
    three records above it too (utils.train.ArtifactManager: save_metadata_trial, update_campaign_time), a job
    chain's sessions training studies they did not launch. So a trial resumed on other GPUs than it was started on
    lists both. It is the campaign's commit that a launch is held to; every
    level below records its own -- the commit IT last ran at: the study here, at each of its launches, a phase at
    each application of its plan (_phase_metadata), a trial at each of its launches
    (utils.train.ArtifactManager.save_metadata_trial) -- so a campaign that has moved on shows, level by level, what
    ran under which.
    artifacts/CAMP/_study/STUDY/study_metadata.json is created on the study's first launch, stamping its
    datetime_start, the `runner` launching it -- the command's module: 'campaign_runner', or 'job_chain_runner'
    (utils.job_chain.plan) -- and its `commit`. A relaunch has to be by the same runner: a study one of the two started is refused by the
    other. The
    runner is the study's, not the campaign's: a campaign's studies need not all be run by the same one.
    Each file's datetime_last_seen is refreshed from there on by every trial's checkpoint write
    (utils.train.ArtifactManager.update_campaign_time: the study's by its own trials, the campaign's by those of
    all its studies), so on a study that is over it reads as the study's completion time, and on a campaign that is
    over as the campaign's; the recorded starts are kept by every relaunch."""
    now = central_now()
    commit, gpus = _check_commit(camp_name), _check_gpus(camp_name)
    dpath_campaign = _dpath_campaign(camp_name)
    dpath_campaign.mkdir(parents=True, exist_ok=True)
    fpath_camp = dpath_campaign / "camp_metadata.json"
    with dir_lock(dpath_campaign):  # the lock its updates hold (update_json): checked and created as one section
        if not fpath_camp.exists():
            save_json({"datetime_start": now, "datetime_last_seen": now, "commit": commit, "gpus": [gpus]}, fpath_camp)
        else:
            metadata = load_json(fpath_camp)
            if metadata["commit"] != commit:  # let through (_check_commit: allow-commit-change)
                print(f"campaign '{camp_name}' ran at commit {metadata['commit']}, and the repo is now at {commit}: it moves "
                      f"to the new commit with the launch of '{camp_name}/{study_name}' (allow-commit-change)", flush=True)
            if gpus not in metadata["gpus"]:  # let through (_check_gpus: allow-mixed-gpus)
                print(f"campaign '{camp_name}' has run on {' and '.join(map(_gpus_str, metadata['gpus']))}, and this session "
                      f"has {_gpus_str(gpus)}: they go on its record with the launch of '{camp_name}/{study_name}' "
                      f"(allow-mixed-gpus)", flush=True)
            stamped = {**metadata, "commit": commit, "gpus": with_gpus(metadata["gpus"])}
            if stamped != metadata:
                save_json(stamped, fpath_camp)
    dpath_study = _dpath_study(camp_name, study_name)
    dpath_study.mkdir(parents=True, exist_ok=True)
    fpath = dpath_study / "study_metadata.json"
    with dir_lock(dpath_study):  # likewise
        if not fpath.exists():
            save_json({"datetime_start": now, "datetime_last_seen": now, "runner": runner, "commit": commit, "gpus": [gpus]}, fpath)
        else:
            metadata = load_json(fpath)
            if metadata["runner"] != runner:
                raise SystemExit(f"study '{camp_name}/{study_name}' was started with python -m {metadata['runner']}: "
                                 f"python -m {runner} can't pick it up.")
            stamped = {**metadata, "commit": commit, "gpus": with_gpus(metadata["gpus"])}
            if stamped != metadata:
                save_json(stamped, fpath)

def _phase_metadata(camp_name: str, study_name: str, phase: str, seeds: list[int], matrix: dict, coords: list,
                    regimes: dict) -> tuple[dict, Path]:
    """Load (or, on the phase's first launch, create) the phase's phase_metadata.json and record its plan: `seeds`,
    `matrix` ({dataset: {arm: [coords]}} -- the phase's planned (dataset, arm, coord) combos in study order: every
    coord under every arm for the screening phase, each arm's picked coord for the refine and trainval phases -- the
    shape the stats code keys its sweep gates and table rows off) and `coords` (the plan's (name, overrides) coords,
    recorded as {coord: overrides} with the keys and values in the study yaml's order: the variables the arms' hpo2d
    tables are gridded over, report._render_hpo2d_tables -- known for every planned coord, launched or not, and
    rewritten with every plan, so an edit of the yaml reaches the tables at their next render). A plan that differs from the recorded one (a
    relaunch, or a live edit of the study yaml) is reconciled with the tree: its additions are announced, and whatever
    the recorded plan has that it drops is deleted (_prune_removed) and the phase's cross-coord tables re-rendered
    without it. Returns (metadata, its path)."""
    n_gpus = torch.cuda.device_count()
    slurm_alloc = get_slurm_alloc()
    fpath_meta = _dpath_phase(camp_name, study_name, phase) / "phase_metadata.json"
    pruned = False
    if fpath_meta.exists():
        metadata = load_json(fpath_meta)
        prev_items, items = _matrix_items(metadata["matrix"]), _matrix_items(matrix)
        prev_items["seeds"], items["seeds"] = metadata["seeds"], seeds
        for kind in items:
            added = [v for v in items[kind] if v not in prev_items[kind]]
            if added:
                print(f"Study: '{camp_name}/{study_name}' {phase}: {kind} added: {added}", flush=True)
        pruned = _prune_removed(camp_name, study_name, phase, metadata["seeds"], seeds, metadata["matrix"], matrix, regimes)
        # record the planned matrix so the next read can tell what it added or dropped -- into the file as it reads
        # NOW, under its lock (update_json), not over the copy read above: the pruning in between can take a while,
        # and whatever a trial process added to the file meanwhile (its duration, memory, a crash count) must survive
        with update_json(fpath_meta) as metadata:
            metadata["commit"] = commit_hash()
            metadata["gpus"] = with_gpus(metadata["gpus"])
            metadata["seeds"] = seeds
            metadata["matrix"] = matrix
            metadata["coords"] = dict(coords)
    else:
        now = central_now()
        metadata = {
            "datetime_start": now,  # the phase's first launch; kept by every relaunch
            "datetime_last_seen": now,  # refreshed by every trial's checkpoint write (utils.train.ArtifactManager.update_campaign_time)
            "duration": "0-00:00:00",
            "commit": commit_hash(),  # the repo's HEAD when the phase's plan was last applied (a launch, a relaunch, a live edit of the study yaml): the commit the phase last ran at
            "dirty": _is_dirty(camp_name, study_name),  # (true) at this phase's first launch tracked files differed from the campaign's commit (camp_metadata.json), or the study yaml was untracked: the code run was not exactly the commit's
            "gpus": [get_gpus()],  # every [GPU type, count] the phase has been worked on with, once each, in order of first use: the sessions that applied its plan, and those that ran its trials (utils.train.ArtifactManager.update_campaign_time)
            "n_gpus": n_gpus,
            "n_cpus": slurm_alloc["n_cpus"],
            "ram": slurm_alloc["ram"],
            "memory": {"ram": None, "vram": None},  # peak used/total, max-merged across trials
            "n_crashes": {"ram": 0, "vram": 0, "other": 0},  # running totals of crashes across all trials, bucketed by cause (see _classify_crash / _bump_crash_counts)
            "seeds": seeds,
            "matrix": matrix,
            "coords": dict(coords),
        }
        save_json(metadata, fpath_meta)
    if pruned:  # the tables' rows changed: render them over the recorded matrix now rather than at the next trial end (the workbooks a sweep later)
        _render_phase_tables(camp_name, study_name, phase, regimes)
    return metadata, fpath_meta

def _refine_picks(camp_name: str, study_name: str, datasets: list[str], arm_names: list[str]) -> dict:
    """The refine matrix, {dataset: {arm: [coord]}}: the single coord each arm goes into the refine phase with, per
    dataset -- its current screening best, the coord with the highest across-trial mean Native Global mAP
    score at its selected checkpoint (report.pick_best_coords; every arm has one, the screening phase having
    completed in full). Every coord decision is made here, on the screening results alone: the refine phase only adds
    trials to the pick (a steadier curve for the trainval checkpoint selection), never re-ranks. A relaunch or live
    edit whose screening results have moved (coords or seeds added or removed) replaces the pick with the new best,
    the old pick's refine artifacts (and, downstream, its trainval models and test scores) deleted (_prune_removed)."""
    ArtifactManager.dpath_phase = _dpath_phase(camp_name, study_name, "screen")
    best = pick_best_coords()  # {(arm, dataset): coord}
    return {dataset: {arm: [best[(arm, dataset)]] for arm in arm_names} for dataset in datasets}

def _copy_refine_picks(camp_name: str, study_name: str, matrix: dict) -> None:
    """Seed the refine tree from the screening tree: for each pick of the refine `matrix`
    ({dataset: {arm: [coord]}}) its coord dir wholesale -- every screening
    seed's trial, config/overrides/coord_metadata and coord_summary -- so the refine tree reads as if the coord had run
    there from the start; the refine phase then tops it up to n-trials-refine seeds. Copy-once per coord: an existing
    refine coord dir (a relaunch, or an earlier plan of this run) is left as is, so only a new pick's dir (a first
    pick, or one replacing a superseded pick) comes over."""
    dpath_refine = _dpath_phase(camp_name, study_name, "refine")
    for dataset, arms in matrix.items():
        for arm, coords in arms.items():
            for coord in coords:
                rel = Path("_dataset") / dataset / "_arm" / arm / "_coord" / coord
                if not (dpath_refine / rel).exists():
                    shutil.copytree(_dpath_phase(camp_name, study_name, "screen") / rel, dpath_refine / rel)

def _trainval_stops(camp_name: str, study_name: str, matrix: dict) -> dict[tuple[str, str, str], int]:
    """{(dataset, arm, coord): checkpoint index} over the refine phase's matrix: the checkpoint each pick is trained
    up to in the trainval phase -- its refine-selected one, the argmax of the pick's across-trial mean Native
    Global mAP curve over its refine trials (report.update_chkpt_selection's sel_chkpt, read from the
    refine coord's coord_metadata.json; final once every refine trial of the pick is in). Index 0 is the base eval,
    a selection candidate like any other: a pick whose pretrained model beat its own trained checkpoints trains
    not at all in the trainval phase and delivers those base weights (train.py's _deliver_base_model)."""
    return {
        (dataset, arm, coord): load_json(
            _dpath_coord(_dpath_phase(camp_name, study_name, "refine"), dataset, arm, coord) / "coord_metadata.json"
        )["sel_chkpt"]["idx"]
        for dataset, arms in matrix.items()
        for arm, coords in arms.items()
        for coord in coords
    }

_PHASES = ("screen", "refine", "trainval")  # study order: each phase plans over the earlier ones' results

class _Plan(NamedTuple):
    """One phase's plan under one read of the study yaml (_plan_phase): `arms` / `coords` the (name, overrides)
    members its matrix draws on, `matrix` ({dataset: {arm: [coords]}}) the planned (dataset, arm, coord) combos in
    study order (see _phase_metadata), `seeds` the trial seeds, `chkpt_stops` ({(dataset, arm, coord): checkpoint
    index}) the trainval phase's stopping points (None elsewhere). Compared by value between reads: a plan that
    changed is re-applied (_apply_plan)."""
    arms: list
    coords: list
    datasets: list
    seeds: list
    matrix: dict
    chkpt_stops: dict | None

    def trials(self) -> list[tuple]:
        """Every planned (dataset, arm, coord, seed), in launch order: seed-major, then dataset, arm, coord -- the
        sweep order the phase workbooks' render keys off (report.seed_sweep_complete)."""
        return [(dataset, arm, coord, seed) for seed in self.seeds for dataset in self.datasets
                for arm, coords in self.matrix[dataset].items() for coord in coords]

def _plan_phase(camp_name: str, study_name: str, phase: str, cfg: StudyConfig, arms: list, coords: list) -> _Plan:
    """`phase`'s plan under one read of the study yaml (`cfg`, with its `arms` / `coords` expanded): the screening
    phase plans every coord under every arm on every dataset over n-trials-screen seeds; the refine phase each arm's
    pick per dataset (_refine_picks -- from the screening results, so the screening phase must be complete) over
    n-trials-refine seeds; the trainval phase the refine matrix again, over as many seeds but its own (_seed0), each
    pick stopped at its refine-selected checkpoint (_trainval_stops -- from the refine results, so the refine phase
    must be complete)."""
    datasets = list(cfg.datasets)
    arm_names = [name for name, _ in arms]
    if phase == "screen":
        matrix = {dataset: {arm: [name for name, _ in coords] for arm in arm_names} for dataset in datasets}
        return _Plan(arms, coords, datasets, _iter_seeds(phase, cfg.n_trials_screen), matrix, None)
    matrix = _refine_picks(camp_name, study_name, datasets, arm_names)
    picked = {coord for arms_ in matrix.values() for coords_ in arms_.values() for coord in coords_}
    coords_refine = [(name, payload) for name, payload in coords if name in picked]
    chkpt_stops = _trainval_stops(camp_name, study_name, matrix) if phase == "trainval" else None
    return _Plan(arms, coords_refine, datasets, _iter_seeds(phase, cfg.n_trials_refine), matrix, chkpt_stops)

def _plan_phases(camp_name: str, study_name: str, phase: str, cfg: StudyConfig, arms: list,
                 coords: list) -> list[_Plan] | None:
    """The plans of every phase up to and including `phase` -- [screening], [screening, refine] or [screening, refine,
    trainval], each derived from the earlier ones' results (_plan_phase) -- or None when `phase` can't run under
    this read of the study yaml: the read switched it off (n-trials-refine: null / trainval: false), or an earlier
    phase has a planned trial that isn't complete -- an arm, coord, dataset or seed added while a later phase ran
    needs its screening (and refine) trials before that phase can plan over it."""
    if (phase == "refine" and cfg.n_trials_refine is None) or (phase == "trainval" and not cfg.trainval):
        return None
    plans = []
    for earlier in _PHASES[:_PHASES.index(phase)]:
        plan = _plan_phase(camp_name, study_name, earlier, cfg, arms, coords)
        dpath_earlier = _dpath_phase(camp_name, study_name, earlier)
        if any(not _check_trial_completion(_dpath_trial(dpath_earlier, *trial)) for trial in plan.trials()):
            return None
        plans.append(plan)
    plans.append(_plan_phase(camp_name, study_name, phase, cfg, arms, coords))
    return plans

class _Study:
    """The study's config/campaigns/CAMP/STUDY.yaml, re-read on demand -- before every trial and at each phase transition
    (_phase_steps, _study_steps) -- so edits to a running study take effect. read() returns (cfg, arms, coords): the
    file's StudyConfig and the arms / coords it expands to (_expand_matrix). A read that differs from the last is
    checked before it is handed out: every arm x coord's effective TrainConfig is constructed for every dataset, so a
    misconfigured combination (a bad override key, a batch_size that doesn't band-shard over world_size x
    loss_chunk_size) fails here rather than at its trial's launch. A read that fails is printed and the last good
    read returned -- a file mid-edit (unparseable, an invalid field, a duplicate name, a bad override) never takes
    the running study down -- except the run's first, which raises. The queue reads a study already run the
    same way, to tell whether an edit has changed its plan (_plan_changed)."""

    def __init__(self, camp_name: str, study_name: str, cfg_snapshot: dict):
        self.camp_name = camp_name
        self.study_name = study_name
        self.cfg_snapshot = cfg_snapshot
        self.last: tuple | None = None

    def read(self) -> tuple[StudyConfig, list, list]:
        try:
            cfg = _load_study_config(self.camp_name, self.study_name, self.cfg_snapshot["aliases"])
            arms, coords = _expand_matrix(cfg.ablation_arms, cfg.hpo_coords, self.cfg_snapshot["aliases"],
                                          cfg.baseline_overrides)
            if (cfg, arms, coords) != self.last:
                self._check(cfg, arms, coords)
        except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
            if self.last is None:
                raise
            print(f"study '{self.camp_name}/{self.study_name}': config invalid -- keeping the last good read until it "
                  f"is fixed: {e}", flush=True)
            return self.last
        self.last = (cfg, arms, coords)
        return self.last

    def _check(self, cfg: StudyConfig, arms: list, coords: list) -> None:
        # Seed only needs to be representative -- config validation is seed-independent beyond requiring a non-null
        # seed -- and the phase-level injection (the trainval phase's chkpt_stop) is internal, so the
        # screening-phase config stands for every phase's.
        for dataset in cfg.datasets:
            for arm, arm_payload in arms:
                for coord, coord_payload in coords:
                    cfg_dict = _build_trial_cfg_dict(self.cfg_snapshot, self.camp_name, self.study_name, "screen", arm,
                                                     coord, {**arm_payload, **coord_payload}, SEED0, dataset, 0)
                    try:
                        get_config_train(cfg_dict=cfg_dict)
                    except Exception as e:
                        raise ValueError(f"invalid config for arm '{arm}' / coord '{coord}' on dataset '{dataset}': {e}") from e

def _apply_plan(camp_name: str, study_name: str, phase: str, cfg_snapshot: dict, plan: _Plan) -> None:
    """Bring the phase's tree in line with `plan` -- at its first application (phase entry) and again whenever a
    re-read of the study yaml changed it: the refine tree's new picks copied over from screening (_copy_refine_picks),
    phase_metadata.json reconciled (_phase_metadata: the
    seeds and matrix recorded, what the previous plan had and this one drops pruned), each arm's arm_summary/best_coord/ mirror
    reconciled (update_best_coord), the image-cache staging, and the manifest, rewritten over the planned
    trials -- with its study's and its campaign's summary manifests (_write_manifests)."""
    dpath_phase = _dpath_phase(camp_name, study_name, phase)
    if phase == "refine":
        _copy_refine_picks(camp_name, study_name, plan.matrix)
    _, fpath_meta = _phase_metadata(camp_name, study_name, phase, plan.seeds, plan.matrix, plan.coords,
                                    eval_regimes(cfg_snapshot["reporting"]))

    # a plan that grows an arm (a coord or a seed added) leaves it short of its trials again: its arm_summary/best_coord/ mirror
    # goes here, the moment the edit is applied, rather than surviving until the arm's next completed trial -- the
    # dir never outlives the completion it stands for. Rebuilt once the arm is whole again (update_arm_metrics).
    ArtifactManager.dpath_phase = dpath_phase
    for dataset, arms in plan.matrix.items():
        for arm in arms:
            update_best_coord(dataset, arm)

    # Node-local image-cache staging, up front: fail fast (before any trial) if a pack is missing, and record
    # per-dataset staging seconds. null = dataset unused this study, or img caching off in every arm and
    # coord. Effective per trial = frozen hw baseline overlaid with its arm's / coord's hw.use-img-cache
    # override, so an override-level enable is still checked/staged at startup rather than erroring
    # mid-study.
    cfg_hardware = cfg_snapshot["hardware"]
    runtime_img_cache = {ds: None for ds in sorted(paths["imgs"])}
    use_img_cache = any(
        payload.get("hw.use-img-cache", cfg_hardware["use-img-cache"]) for _, payload in [*plan.arms, *plan.coords]
    )
    if use_img_cache:
        missing = [ds for ds in plan.datasets if not (paths["img_cache"] / ds / "meta.json").exists()]
        if missing:
            raise FileNotFoundError(
                f"use-img-cache is enabled but no image pack exists for {missing} under {paths['img_cache']} "
                f"-- build first: python -m tools.build_img_cache"
            )
        for dataset in plan.datasets:
            runtime_img_cache[dataset] = round(stage_img_cache(dataset), 2)
    with update_json(fpath_meta) as metadata:  # staging can take minutes: the file is updated as it reads now, not as it read before
        metadata["runtime_img_cache"] = runtime_img_cache

    trials = plan.trials()
    print(f"Study: '{camp_name}/{study_name}' {phase} ({len(trials)} trials)")
    PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
    _write_manifests([camp_name])

def _phase_steps(camp_name: str, study_name: str, phase: str, cfg_snapshot: dict, study: _Study, done: set,
                 render_proc: subprocess.Popen | None):
    """Run one phase's trials under artifacts/CAMP/_study/STUDY/_phase/PHASE/, re-planning from the study yaml between trials -- as
    a generator: after every trial it launched it hands control back (yielding the in-flight render, and taking it back
    as its caller has it by then), so the queue can turn to another study between any two trials (main); _run_phase
    runs it back to back. Each
    round re-reads the yaml (study.read) and the study's live config params (_refresh_live), re-derives the phase's plan from it and the earlier phases' results (_plan_phases)
    and, when that differs from the plan applied, applies it (_apply_plan: the tree pruned of what was removed,
    additions recorded and staged, the manifest rewritten -- the earlier phases' trees reconciled the same way), then
    launches the first planned trial that is neither complete nor in `done` -- run-wide, the trials this run has dealt
    with: launched and then completed or failed for good, or found complete -- so a failed trial isn't relaunched
    until the next launch. Every artifact of the phase -- its phase_metadata.json, time.pkl, phase_manifest.log, the coord
    dirs, the stats trees -- lives under its dir. Returns (outcome, render_proc): outcome 'complete' once every planned trial of the phase is complete,
    'incomplete' when the run finished but some trial failed for good (the study stops at this phase -- see
    _study_steps), 'replan' when the edited yaml switched the phase off or left an earlier phase with pending trials
    (_study_steps starts over from the screening phase), 'inactive' when the edited yaml switched the study off
    (`active: false`: no further trial of it is launched, and its tree is left as it is -- switched back on, it is
    launched again and resumes: main), 'interrupted' on Ctrl-C / SIGTERM. Two endings don't return
    at all but exit the process with their own code (_halt; utils.stop): a requested stop -- between trials, or once
    the running trial has checkpointed and exited for it -- and a trial lost to a confirmed full disk.
    `render_proc` carries the one in-flight post-trial render across the phase boundary: in, a render handed over
    from outside this phase (an earlier study, or another phase of this one); out, whatever render is still
    running at exit. Every (re-)plan application first settles it (_reconcile_render: killed when the new plans
    prune its trial, a bounded wait when the refine plan is about to pick-copy its coord, untouched otherwise),
    and the phase deliberately does NOT drain it on the way out: a blocking wait parks the GPUs for the render's
    duration (~1.5 h on leps), past the cluster's 1-hour 0%-utilization cancellation, so the caller overlaps it
    with the next phase/study's trials instead."""
    dpath_phase = _dpath_phase(camp_name, study_name, phase)
    # the eval regimes every table/plot of the phase is rendered per -- off the FROZEN snapshot, the set
    # its trials actually scored, so a later reporting.yaml edit can't ask for a regime never written
    regimes = eval_regimes(cfg_snapshot["reporting"])
    plans = None  # the plans applied: the earlier phases', then this one's (_plan_phases)
    trials: list[tuple] = []

    while True:
        if stop.stop_requested():  # opt-in (utils.stop): requested between trials -- none is running, none is launched
            _halt(stop.EXIT_STOPPED, "stop requested", render_proc)
        cfg, arms, coords = study.read()
        # the study's live params, as the config files read now: the next trial is built over them, as are the
        # runner's own knobs below -- once every arm x coord's config has been constructed under the new values
        _refresh_live(cfg_snapshot, _fpath_study_config(camp_name, study_name),
                      check=lambda fresh: _Study(camp_name, study_name, fresh)._check(*study.last))
        max_retries = cfg_snapshot["hardware"]["max-retries"]  # consecutive no-progress trial retries before giving up
        del_base_eval_cache = cfg_snapshot["train"]["operational"]["del-base-eval-cache"]  # null / 'campaign' / 'trial'
        if not cfg.active:
            print(f"Study: '{camp_name}/{study_name}' {phase}: switched off (active: false) -- no further trial of "
                  f"it is launched", flush=True)
            outcome = "inactive"
            break
        plans_new = _plan_phases(camp_name, study_name, phase, cfg, arms, coords)
        if plans_new is None:
            outcome = "replan"
            break
        if plans_new != plans:
            if plans is None:  # phase entry
                dpath_phase.mkdir(parents=True, exist_ok=True)
                _start_clock(dpath_phase)
            # settle the in-flight render against the plans about to be applied: killed when they prune its
            # trial, a bounded wait when the refine plan is about to pick-copy its coord, untouched otherwise --
            # never an unconditional blocking drain (_reconcile_render)
            render_proc = _reconcile_render(render_proc, camp_name, study_name, phase, plans_new)
            for earlier, plan_earlier in zip(_PHASES, plans_new[:-1]):
                _phase_metadata(camp_name, study_name, earlier, plan_earlier.seeds, plan_earlier.matrix, plan_earlier.coords, regimes)
            plans = plans_new
            plan = plans[-1]
            _apply_plan(camp_name, study_name, phase, cfg_snapshot, plan)
            trials = plan.trials()
            arm_payloads, coord_payloads = dict(plan.arms), dict(plan.coords)
            # a pruned trial (its dir gone) is forgotten, so an item removed and re-added mid-run runs again
            done.difference_update([t for t in done if t[0] == phase and not _dpath_trial(dpath_phase, *t[1:]).exists()])

        pending = None
        for idx_trial, trial in enumerate(trials, 1):
            if (phase, *trial) in done:
                continue
            if _check_trial_completion(_dpath_trial(dpath_phase, *trial)):
                print(f"[{idx_trial}/{len(trials)}] SKIP (completed): {'/'.join(trial[:3])}/{plan.seeds.index(trial[3]) + 1}")
                _remove_chkpts(_dpath_trial(dpath_phase, *trial))  # still there if the run that completed it never got to them
                done.add((phase, *trial))
                # its post-trial render was cut off (the run that completed it was interrupted, stopped or killed with
                # the render in flight): redone here, one render in flight as ever -- unless it is the render in
                # flight itself (handed into a relaunch of its own study: main), still owed only until it ends
                if _render_owed(_dpath_trial(dpath_phase, *trial)) and not (
                        render_proc is not None and render_proc.poll() is None
                        and (render_proc.camp_name, render_proc.study_name, render_proc.phase, render_proc.trial)
                        == (camp_name, study_name, phase, trial)):
                    print(f"[{idx_trial}/{len(trials)}] RENDER (resumed): {'/'.join(trial[:3])}/{plan.seeds.index(trial[3]) + 1}")
                    if render_proc is not None and render_proc.poll() is None:
                        render_proc.wait()
                    render_proc = _spawn_render(camp_name, study_name, phase, trial)
                continue
            pending = idx_trial, trial
            break
        if pending is None:
            outcome = "done"
            break
        idx_trial, (dataset, arm, coord, seed) = pending
        n_trials_total = len(trials)
        dpath_coord = _dpath_coord(dpath_phase, dataset, arm, coord)
        dpath_trial = _dpath_trial(dpath_phase, dataset, arm, coord, seed)
        trial_id = f"{dataset}/{arm}/{coord}/{plan.seeds.index(seed) + 1}"
        # the trainval phase trains every combo on the trainval partition and stops it at its refine-selected checkpoint
        # (TrainConfig.chkpt_stop) instead of running to example_volume
        chkpt_stop = plan.chkpt_stops[(dataset, arm, coord)] if plan.chkpt_stops is not None else None

        # the coord dir (and with it the arm dir) is created here, at trial launch, not when the plan is
        # applied -- a planned arm/coord whose trials never start leaves no
        # artifacts/CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ entry
        _write_overrides(dpath_coord, arm_payloads[arm], coord_payloads[coord])

        cfg_dict = _build_trial_cfg_dict(cfg_snapshot, camp_name, study_name, phase, arm, coord,
                                         {**arm_payloads[arm], **coord_payloads[coord]},
                                         seed, dataset, plan.seeds.index(seed), idx_trial, n_trials_total, chkpt_stop=chkpt_stop)

        if dpath_trial.exists():
            print(f"[{idx_trial}/{n_trials_total}] RESUME: {trial_id}")
        else:
            print(f"[{idx_trial}/{n_trials_total}] {trial_id}")

        if del_base_eval_cache == "trial":
            _del_base_eval_cache()

        _clock_in(dpath_phase)
        PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[(dataset, arm, coord, seed)])
        spare_pid = render_proc.pid if render_proc is not None and render_proc.poll() is None else None

        # Retry-with-resume loop: a crash mid-training costs only the work since the last checkpoint,
        # not the whole trial. `stalled` counts consecutive attempts that didn't advance the
        # checkpoint; any attempt that does reset it, so distinct flakes recover indefinitely.
        # The checkpoint advances when a newer one is COMMITTED at a later training position (utils.chkpt.progress).
        dpath_chkpt = dpath_trial / "chkpts/in_progress"
        stalled = 0
        crash_kinds = []  # every crash kind across this trial's retry loop, for the fatal failure= label
        succeeded = False
        while True:
            chkpt_progress = chkpt.progress(dpath_chkpt)
            try:
                _run_trial_subprocess(cfg_dict, spare_render_pid=spare_pid)
            except KeyboardInterrupt:
                print(
                    f"\n[{idx_trial}/{n_trials_total}] INTERRUPTED — terminated trial process group; exiting study.",
                    flush=True,
                )
                if render_proc is not None and render_proc.poll() is None:
                    render_proc.terminate()
                _render_phase_tables(camp_name, study_name, phase, regimes)
                PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                return "interrupted", render_proc
            except Exception as e:
                halt = _halt_code(e)
                if halt == stop.EXIT_STOPPED:
                    # a requested stop (utils.stop): the trial has checkpointed and exited unfinished -- it is not
                    # complete, not failed and not retried; the next launch resumes it
                    PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                    _halt(halt, f"'{trial_id}' checkpointed and stopped on request", render_proc)
                if halt == stop.EXIT_STORAGE:
                    # a confirmed full disk / exceeded quota: the trial's last committed checkpoint stands, and
                    # no retry can get past it until space is freed -- nor can the next trial. The crash log is
                    # best effort: it has the same disk to land on.
                    try:
                        _log_crash(dpath_trial, e)
                        PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                    except OSError:
                        pass
                    _halt(halt, f"'{trial_id}' failed on a full disk or an exceeded quota (not retried; its last "
                                f"committed checkpoint is intact) -- free space, then relaunch", render_proc)
                _log_crash(dpath_trial, e)
                kind = _classify_crash(e)
                _bump_crash_counts(dpath_trial, dpath_phase, kind)
                crash_kinds.append(kind)
                made_progress = chkpt.progress(dpath_chkpt) > chkpt_progress
                stalled = 0 if made_progress else stalled + 1
                if stalled > max_retries:
                    # the failure label covers ALL of this loop's crashes, not just the last
                    kinds = set(crash_kinds)
                    failure = {"ram": "RAM", "vram": "VRAM", "other": "Other"}[next(iter(kinds))] if len(kinds) == 1 else "Mixed"
                    _log_trial_error(
                        dpath_trial=dpath_trial,
                        idx_trial=idx_trial,
                        n_trials=n_trials_total,
                        dataset=dataset,
                        arm=arm,
                        coord=coord,
                        exc=e,
                        failure=failure,
                    )
                    PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                    break
                if stop.stop_requested():  # the trial crashed with a stop pending: nothing is relaunched
                    PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                    _halt(1, f"'{trial_id}' crashed while a stop was requested (not retried; a relaunch resumes it "
                             f"from its last committed checkpoint)", render_proc)
                reason = "resumed past last checkpoint" if made_progress else f"no progress {stalled}/{max_retries}"
                print(
                    f"\n[{idx_trial}/{n_trials_total}] TRIAL FAILED ({reason}) — retrying with resume: {trial_id}",
                    flush=True,
                )
                PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[(dataset, arm, coord, seed)])
            else:
                # outside the try: a failure here is the runner's own, not a crash of the (finished) trial to retry
                _mark_trial_complete(dpath_trial)
                _remove_chkpts(dpath_trial)
                PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])
                succeeded = True
                break

        done.add((phase, dataset, arm, coord, seed))

        # Render this trial's manifold viz off-process (CPU-only), overlapping the next trial's
        # training, but only when this trial actually produced manifold caches. Trials outside the
        # manifold_viz seed window have nothing to render, so skip the extra Python process entirely.
        # At most one render in flight: wait on the prior one only when a new render is about to
        # start.
        if succeeded and _trial_has_manif_cache(dpath_trial):
            if render_proc is not None and render_proc.poll() is None:
                render_proc.wait()
            render_proc = _spawn_render(camp_name, study_name, phase, (dataset, arm, coord, seed))

        # a trial has ended (completed, or failed for good): control goes back to the caller, which may run another
        # study's trial before this phase's next -- the in-flight render goes out with it and comes back as the
        # caller has it by then (whichever trial's it is: one render in flight across the whole queue)
        render_proc = yield render_proc

    if plans is None:  # handed back before a plan was ever applied: nothing of the phase was touched
        return outcome, render_proc

    _render_phase_tables(camp_name, study_name, phase, regimes)
    # the last trial's render is NOT drained here -- it rides out with the outcome so the caller overlaps it
    # with the next phase/study's trials (see the docstring; main drains it when the queue ends)

    if outcome in ("replan", "inactive"):
        return outcome, render_proc
    n_failed = sum(not _check_trial_completion(_dpath_trial(dpath_phase, *trial)) for trial in trials)
    if n_failed:
        print(f"Study: '{camp_name}/{study_name}' {phase} incomplete -- {n_failed} trial(s) failed (see its phase_manifest.log); "
              f"the next phase is not started. Relaunch to resume them.", flush=True)
        return "incomplete", render_proc
    return "complete", render_proc

def _run_to_end(steps):
    """Run a study's or a phase's steps (_study_steps / _phase_steps: generators that hand control back after every
    trial) through to their end with nothing else run in between: the in-flight render each step hands out is handed
    straight back in. Returns what the steps return."""
    try:
        render_proc = next(steps)
        while True:
            render_proc = steps.send(render_proc)
    except StopIteration as e:
        return e.value

def _run_phase(camp_name: str, study_name: str, phase: str, cfg_snapshot: dict, study: _Study, done: set,
               render_proc: subprocess.Popen | None) -> tuple[str, subprocess.Popen | None]:
    """One phase's trials run back to back (_phase_steps): (outcome, render_proc)."""
    return _run_to_end(_phase_steps(camp_name, study_name, phase, cfg_snapshot, study, done, render_proc))

def _start_clock(dpath_phase: Path) -> None:
    """(at a phase's entry; under a job chain, at a trial's launch: utils.job_chain.worker.Worker._clock_in) Start this
    session's clock on the phase from now. time.pkl holds the phase's elapsed time -- zero at its first launch --
    and every session's own last stamp, by its id (ENV_SESSION): a trial's checkpoint stamp adds the time since its
    session's last (ArtifactManager.update_campaign_time). So the phase's duration (phase_metadata.json) is the time
    its sessions spent on it, added up -- job-chain sessions on it side by side each count in full -- less the time
    between a session's launches."""
    with dir_lock(dpath_phase):  # the lock a trial's read-modify-write of it holds (ArtifactManager.update_campaign_time)
        fpath = dpath_phase / "time.pkl"
        clock = load_pickle(fpath) if fpath.exists() else {"elapsed": 0.0, "last_updated": {}}
        clock["last_updated"][os.environ[ENV_SESSION]] = time.time()
        save_pickle(clock, fpath)

_clock_phase: Path | None = None  # the phase dir of the trial launched last (_clock_in)

def _clock_in(dpath_phase: Path) -> None:
    """(before a trial's launch) Keep the time spent on other phases out of this one's duration. A phase's duration
    (phase_metadata.json) is accumulated by its trials' checkpoint stamps, each adding the time since the session's
    last (utils.train.ArtifactManager.update_campaign_time over time.pkl) -- right while its trials run back to back.
    When the trial before this one was another phase's -- the queue turned to another study in between (main) --
    this session's clock on the phase is restarted from now (_start_clock), the phase's accumulated time kept."""
    global _clock_phase
    if _clock_phase not in (None, dpath_phase):
        _start_clock(dpath_phase)
    _clock_phase = dpath_phase

def _validate_campaign(camp_name: str, cfg_camp: dict) -> None:
    """(a campaign's first launch, its config built but not yet frozen: `cfg_camp`) Validate every study of the
    campaign that is switched on -- not only the one being launched -- as its own launch does (_Study.read): its
    yaml loads, its matrix expands, and every arm x coord's effective config is constructed for every dataset over
    the study's own snapshot (the campaign's under its baseline-overrides), an override of an inert param refused
    whichever level it is declared at. Raises ValueError naming every study that fails, each with its reason: the
    campaign's config is not frozen, nor a trial of it run, while a study it is about to run can't be. A study
    that is switched off is a draft and is not looked at; one switched on or added after the campaign's first
    launch is validated at its own, before its own config is frozen (_study_steps)."""
    invalid = {}
    for study_name in _study_names(camp_name):
        if _switched_off(camp_name, study_name):
            continue
        try:
            cfg = _load_study_config(camp_name, study_name, cfg_camp["aliases"])
            _Study(camp_name, study_name, _load_or_build_study_config(camp_name, study_name, cfg_camp, cfg.baseline_overrides)).read()
        except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
            invalid[study_name] = e
    if invalid:
        raise ValueError(f"campaign '{camp_name}' is not launched -- {len(invalid)} of its studies can't run as configured:\n"
                         + "\n".join(f"  {study_name}: {e}" for study_name, e in invalid.items()))

def _study_steps(camp_name: str, study_name: str, render_proc: subprocess.Popen | None):
    """Run, under artifacts/CAMP/_study/STUDY/, the study config/campaigns/CAMP/STUDY.yaml defines -- as a generator that hands
    control back after every trial (_phase_steps), so the queue can run the trials of several studies in turn
    (main); run_study runs it through to its end. The phases: the screening phase -- every arm x
    coord on every dataset for n-trials-screen seeds, under _phase/screen/ -- then, unless n-trials-refine is null, the refine
    phase under _phase/refine/: each arm's refine pick per dataset -- its current screening best, replacing any earlier pick
    (_refine_picks) -- each pick's screening trials copied over (_copy_refine_picks) and topped up to
    n-trials-refine seeds, so the refine tree reads as if n-trials-refine trials had run for each pick -- then, with
    `trainval`, the trainval phase under _phase/trainval/: every pick again over n-trials-refine seeds of its own (_seed0), each run on the trainval
    partition and stopped at the pick's refine-selected checkpoint (_trainval_stops) with its weights saved there
    (train.py); no evals.
    The yaml is re-read before every trial and at every phase transition (_Study), so it may be edited while the
    study runs, as between launches: arms, coords and datasets added or removed, seeds added (n-trials-screen /
    n-trials-refine raised), the refine and trainval phases switched on or off -- each phase re-plans between its trials
    (_phase_steps) -- and the study itself switched off (`active: false`), which ends the run at the trial in
    flight: no further trial is launched, and its tree is left as it is. An addition that needs screening (or refine) trials while a later phase runs hands the study back
    to the screening phase, which runs them (completed trials are skipped) before the later phases resume. A phase
    whose trials don't all complete (a trial failed for good) ends the study there: the next phase is not started
    until a relaunch has resumed the failed trials. Returns (outcome, render_proc): the outcome of the phase the
    study ended in (_phase_steps) -- 'complete', 'incomplete' (a trial failed for good), 'inactive' (switched off)
    or 'interrupted' (Ctrl-C / SIGTERM: the campaign queue stops on it); render_proc the last trial's still-running
    render (if any), carried in/out so it overlaps the next trials instead of idling the GPUs (_phase_steps; main
    drains it when the queue ends)."""
    # Validate the planned matrix before any side effects: every arm / coord name must be unique, and
    # no override key may be claimed by both an arm and a coord.
    cfg = _load_study_config(camp_name, study_name)
    _expand_matrix(cfg.ablation_arms, cfg.hpo_coords, baseline_overrides=cfg.baseline_overrides)

    _enable_child_subreaper()
    # Route SIGTERM (e.g. `kill`, SLURM scancel) through the same path as Ctrl-C
    # so the trial's subtree is torn down before the study exits.
    signal.signal(signal.SIGTERM, _raise_interrupt)

    # Nothing is written -- no metadata, and above all no frozen config -- before the configs it would be frozen
    # for have been built: at a campaign's first launch (its config not frozen yet) those of EVERY study of it that
    # is switched on (_validate_campaign), and at a study's own first launch its own (study.read, which raises on
    # a first read). So a campaign never freezes its config, runs some of its studies and then comes to one that
    # can't run under it; and a study that doesn't validate is fixed in its yaml and launched again, with nothing
    # frozen in its way.
    fpath_camp = _fpath_camp_config(camp_name)
    cfg_camp = _load_or_build_campaign_config(camp_name)
    if not fpath_camp.exists():
        _validate_campaign(camp_name, cfg_camp)
    # everything of the study from here on reads its own snapshot: the campaign's under the study's baseline-overrides
    cfg_snapshot = _load_or_build_study_config(camp_name, study_name, cfg_camp, cfg.baseline_overrides)
    study = _Study(camp_name, study_name, cfg_snapshot)
    study.read()

    # campaign-level fires once, when the campaign is first created -- the first launch of any of its studies. A
    # relaunch (resume/extension), or the launch of another study of the campaign, is not a new beginning, so the
    # cache the campaign's own trials built survives it
    new_campaign = not (_dpath_campaign(camp_name) / "camp_metadata.json").exists()
    _study_metadata(camp_name, study_name, "campaign_runner")
    _freeze_snapshot(cfg_camp, fpath_camp)
    _freeze_snapshot(cfg_snapshot, _fpath_study_config(camp_name, study_name))
    if new_campaign and cfg_camp["train"]["operational"]["del-base-eval-cache"] == "campaign":
        _del_base_eval_cache()

    done: set[tuple] = set()  # the (phase, dataset, arm, coord, seed) trials this run has dealt with (_phase_steps)
    while True:  # a later phase hands back ('replan') when a live edit gave an earlier phase trials to run, or switched it off
        outcome, render_proc = yield from _phase_steps(camp_name, study_name, "screen", cfg_snapshot, study, done, render_proc)
        if outcome != "complete":
            return outcome, render_proc
        cfg, _, _ = study.read()
        if cfg.n_trials_refine is None:
            return "complete", render_proc
        # the render rides into the refine phase, whose plan application settles it (_reconcile_render):
        # killed if the reconciled screen plan prunes its trial, a bounded wait if its coord is a pick about
        # to be copied (_copy_refine_picks), untouched otherwise
        outcome, render_proc = yield from _phase_steps(camp_name, study_name, "refine", cfg_snapshot, study, done, render_proc)
        if outcome == "replan":
            continue
        if outcome != "complete":
            return outcome, render_proc
        cfg, _, _ = study.read()
        if not cfg.trainval:
            return "complete", render_proc
        # trainval: the refine matrix once more, on the trainval partition -- n-trials-refine runs per pick, over the
        # phase's own seeds, each stopped at the pick's refine-selected checkpoint. The LR schedule keeps its full
        # n_epochs horizon (warmup a fraction of it, cosine over all of it), so checkpoint k sees the LR it saw in
        # train; only the epochs are longer.
        # the render rides into the trainval phase; _reconcile_render settles it at plan application (the
        # trainval entry copies nothing, so only a prune of the render's trial can touch it)
        outcome, render_proc = yield from _phase_steps(camp_name, study_name, "trainval", cfg_snapshot, study, done, render_proc)
        if outcome == "replan":
            continue
        return outcome, render_proc

def run_study(camp_name: str, study_name: str,
              render_proc: subprocess.Popen | None) -> tuple[bool, subprocess.Popen | None]:
    """One study run through to its end, its trials back to back (_study_steps). Returns (completed, render_proc):
    completed False when the run was interrupted (Ctrl-C / SIGTERM), True otherwise (the study is over -- complete,
    left with a failed trial, or switched off)."""
    outcome, render_proc = _run_to_end(_study_steps(camp_name, study_name, render_proc))
    return outcome != "interrupted", render_proc


def _fpath_study_yaml(camp_name: str, study_name: str) -> Path:
    """A study's yaml, config/campaigns/CAMP/STUDY.yaml: the file names the study, its dir the
    campaign."""
    return paths["config"] / "campaigns" / camp_name / f"{study_name}.yaml"

def _study_names(camp_name: str) -> list[str]:
    """The studies a campaign's config dir defines, in name order: one per yaml under config/campaigns/CAMP/ -- less
    _baseline_overrides.yaml, which is the campaign's own (its baseline overrides), not a study."""
    dpath = paths["config"] / "campaigns" / camp_name
    return sorted(p.stem for p in dpath.glob("*.yaml") if p.name != CAMP_BASELINE_OVERRIDES_FNAME)

def _load_study_config(camp_name: str, study_name: str | None, aliases: dict | None = None) -> StudyConfig:
    """A study's yaml as a StudyConfig, its override keys read under `aliases` -- the alias tables of a config
    snapshot the caller holds, else its campaign's (_camp_aliases). Raises SystemExit, naming what there is to
    choose from, for a campaign with no config dir (the one case `study_name` is None in: _queue_entries) and for
    a study with no yaml under it."""
    dpath = paths["config"] / "campaigns" / camp_name
    if not dpath.is_dir():
        avail = ", ".join(sorted(p.name for p in dpath.parent.iterdir() if p.is_dir()))
        raise SystemExit(f"Campaign config dir not found: {dpath}\nAvailable campaigns: {avail}")
    fpath = _fpath_study_yaml(camp_name, study_name)
    if not fpath.exists():
        avail = ", ".join(_study_names(camp_name))
        raise SystemExit(f"Study config not found: {fpath}\nAvailable studies of '{camp_name}': {avail}")
    with open(fpath) as f:
        return StudyConfig(**field_kwargs(yaml.safe_load(f)), aliases=_camp_aliases(camp_name) if aliases is None else aliases)

def _switched_off(camp_name: str, study_name: str) -> bool:
    """Whether the study is not to be run, as its yaml reads now: it says `active: false` -- or is gone. Read
    off the raw yaml, short of validating it: a study switched off is what a line commented out of the queue
    was, and the rest of its file may read as anything (a draft). A yaml that doesn't parse is not taken for one
    switched off: it stays an entry, and is validated -- and reported -- as one."""
    fpath = _fpath_study_yaml(camp_name, study_name)
    if not fpath.exists():
        return True
    try:
        with open(fpath) as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError:
        return False
    return isinstance(raw, dict) and raw.get("active") is False

def _plan_changed(camp_name: str, study_name: str) -> bool:
    """Whether the study's yaml, as it reads now, plans some phase differently from the plan that phase's
    phase_metadata.json records -- an arm, coord, dataset or seed added or removed since the study last ran, or a
    phase switched on (no record yet) -- over the phases the study can reach: a phase switched off, or an earlier
    phase left incomplete (a trial failed for good), ends the walk (_plan_phases), so a study stuck at a failure
    isn't relaunched for a phase it can't reach. The yaml is read as at a launch (_Study.read: expanded, validated);
    one that doesn't read -- mid-edit -- is reported and counts as unchanged."""
    try:
        cfg_snapshot = _load_snapshot(_fpath_study_config(camp_name, study_name))  # frozen since it first ran
        cfg, arms, coords = _Study(camp_name, study_name, cfg_snapshot).read()
    except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
        print(f"campaign_queue: '{camp_name}/{study_name}' config invalid -- not relaunched until it is fixed: {e}", flush=True)
        return False
    for phase in _PHASES:
        plans = _plan_phases(camp_name, study_name, phase, cfg, arms, coords)
        if plans is None:
            return False
        fpath_meta = _dpath_phase(camp_name, study_name, phase) / "phase_metadata.json"
        if not fpath_meta.exists():
            return True
        metadata = load_json(fpath_meta)
        if (metadata["seeds"], metadata["matrix"]) != (plans[-1].seeds, plans[-1].matrix):
            return True
    return False

def _load_queue() -> list[str]:
    """The `campaigns` list from config/campaign_queue.yaml (a blank list parses to None -> [])."""
    with open(paths["config"] / "campaign_queue.yaml") as f:
        return yaml.safe_load(f)["campaigns"] or []

def _queue_entries() -> list[tuple[str, str | None]]:
    """The (campaign, study) entries the queue calls for, as config/campaign_queue.yaml and the queued
    campaigns' config dirs read now: the queue's campaigns in order, each one's studies (the yamls under
    config/campaigns/CAMP/: _study_names) in name order, less those switched off (_switched_off). A queued campaign with no config
    dir stands in the list as (CAMP, None): an entry that can't be run, which _load_study_config raises for."""
    entries = []
    for camp_name in map(str, _load_queue()):
        dpath = paths["config"] / "campaigns" / camp_name
        if not dpath.is_dir():
            entries.append((camp_name, None))
            continue
        entries += [(camp_name, study_name) for study_name in _study_names(camp_name)
                    if not _switched_off(camp_name, study_name)]
    return entries

def _entry_name(camp_name: str, study_name: str | None) -> str:
    """A queue entry as printed: 'CAMP/STUDY' ('CAMP' for a campaign with no config dir: _queue_entries)."""
    return camp_name if study_name is None else f"{camp_name}/{study_name}"

class _Queue:
    """The campaign queue as one session of the runner works through it, a trial at a time (main).
    `runs` is the session's record per entry, keyed (campaign, study, k), k counting the times the queue names the
    study (a campaign queued twice runs each of its studies twice, the second run once the first is over): absent
    for an entry not launched yet, the study's steps (_study_steps) while it is under way, and once it has run to its
    end its yaml as it read when last looked into -- an edit that changes its plan since then relaunches it
    (_plan_changed). `entries` is the queue as last read; `reported` what has been reported already, as it then read
    (an entry that doesn't load, a queue file that doesn't read), so nothing is printed again at every trial;
    `replanned` the ended runs found to have a changed plan, with the yaml they were found so under -- a relaunch
    that has to wait its turn behind an earlier study is not worked out again before every trial."""

    def __init__(self):
        self.runs: dict = {}
        self.entries: list | None = None
        self.reported: set = set()
        self.replanned: dict = {}

    def read(self) -> list:
        """The queue's entries as they read now (_queue_entries: the queue file, the queued campaigns' config dirs
        and their studies' `active` switches). The file is read before every trial, so one caught mid-edit must not
        take the session down: a read that fails is reported and the last good one kept -- except the session's
        first, which raises."""
        try:
            self.entries = _queue_entries()
        except (OSError, yaml.YAMLError, TypeError, KeyError) as e:
            if self.entries is None:
                raise
            self._report(("queue", str(e)), f"campaign_queue: config/campaign_queue.yaml doesn't read -- keeping the last good "
                                            f"read until it is fixed: {e}")
        return self.entries

    def _report(self, what, message: str) -> None:
        if what not in self.reported:
            print(message, flush=True)
            self.reported.add(what)

    def next_run(self) -> tuple[tuple, str] | None:
        """The entry to run a trial of next: the first, in queue order -- everything read as it is NOW (read) -- that
        has work left. So the next trial always goes to the earliest study in the queue with one to run, whichever
        study the last trial was of: a study switched on, added to a campaign's dir or given more trials ahead of
        the one under way is turned to at the next trial boundary; and one switched off is not an entry, so it is
        simply not turned to while it is off -- its steps stay where they are, and go on from there once it is
        switched back on.
        Every entry not launched yet is shallow-validated on each call (a loadable, valid config yaml: StudyConfig).
        At the session's launch the entry about to run has to load, and fails hard otherwise; from then on an entry
        that doesn't load -- a file caught mid-edit, a queued campaign with no config dir -- is reported (once per
        reading) and passed over until it reads, so a bad addition never takes a running queue down.
        Returns (key, how) -- how: 'launch' | 'relaunch' | 'resume' -- or None when no entry has work left."""
        picked, seen = None, {}
        for entry in self.read():
            seen[entry] = seen.get(entry, 0) + 1
            key = (*entry, seen[entry])
            run = self.runs.get(key)
            if run is not None and not isinstance(run, str):  # its steps: under way
                picked = picked or (key, "resume")
                continue
            text = None if entry[1] is None else _fpath_study_yaml(*entry).read_text()
            if run is None:
                try:
                    _load_study_config(*entry)
                except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
                    if picked is None and not self.runs:
                        raise
                    self._report((key, text), f"campaign_queue: entry '{_entry_name(*entry)}' is invalid -- passed over until "
                                              f"it is fixed: {e}")
                    continue
                picked = picked or (key, "launch")
            elif text != run:  # it has run to its end, and its yaml reads differently from when that was last looked into
                if self.replanned.get(key) == text or _plan_changed(*entry):
                    self.replanned[key] = text
                    picked = picked or (key, "relaunch")
                else:
                    self.replanned.pop(key, None)
                    self.runs[key] = text
        if picked is not None:
            self.replanned.pop(picked[0], None)  # its turn has come: once relaunched, its plan is looked into afresh
        return picked

def _settle_render(render_proc: subprocess.Popen) -> None:
    """(a render that has ended) Rewrite the manifest of the phase its trial is in, over the phase's recorded plan,
    so the trial leaves the manifest's Post-Render section even when no trial of that phase is run any more -- the
    manifest is otherwise rewritten at its phase's own trial starts and ends."""
    dpath_phase = _dpath_phase(render_proc.camp_name, render_proc.study_name, render_proc.phase)
    metadata = load_json(dpath_phase / "phase_metadata.json")
    trials = [(dataset, arm, coord, seed) for seed in metadata["seeds"] for dataset, arms in metadata["matrix"].items()
              for arm, coords in arms.items() for coord in coords]  # launch order (_Plan.trials)
    PrintLog.manifest(dpath_phase, trials, metadata["seeds"], in_progress=[])

def _study_progress(camp_name: str, study_name: str) -> tuple[dict, tuple] | None:
    """A study's trial completion progress under its yaml AS IT READS NOW -- so arms, coords, datasets, seeds and
    phases added or pruned by an edit show at once, whether or not the edit has reached the study's tree yet:
    ({phase: (n complete, n planned)} over the phases the yaml names, in phase order, (n complete, n planned) across
    them). Planned: every arm x coord on every dataset over n-trials-screen seeds in the screening phase; each
    arm's pick per dataset over n-trials-refine seeds in the refine and the trainval phase. Complete: those of them
    complete on disk -- in the refine and trainval phases, of the picks their trees record (phase_metadata.json's
    matrix: none before the phase has been planned). The refine phase's first n-trials-screen seeds are its picks'
    screening trials, copied over (_copy_refine_picks): its own count holds them, as its tree and its manifest do,
    while the count across phases holds each of them once, as the screening trial it is. None for a yaml that
    doesn't load (one caught mid-edit, or a draft switched off)."""
    try:
        cfg = _load_study_config(camp_name, study_name)
        # the arm / coord names are their dirs': a launched study's come off its frozen aliases, one not launched yet
        # off its campaign's (_alias_tables)
        frozen = [fpath for fpath in (_fpath_study_config(camp_name, study_name), _fpath_camp_config(camp_name)) if fpath.exists()]
        aliases = _load_snapshot(frozen[0])["aliases"] if frozen else None
        arms, coords = _expand_matrix(cfg.ablation_arms, cfg.hpo_coords, aliases, cfg.baseline_overrides)
    except (SystemExit, yaml.YAMLError, TypeError, ValueError):
        return None
    datasets, arm_names = list(cfg.datasets), [name for name, _ in arms]

    def n_complete(phase, picks, seeds):  # picks: {dataset: {arm: [coords]}} -- those of the yaml's datasets and arms
        dpath_phase = _dpath_phase(camp_name, study_name, phase)
        return sum(_check_trial_completion(_dpath_trial(dpath_phase, dataset, arm, coord, seed))
                   for dataset in datasets for arm in arm_names for coord in picks.get(dataset, {}).get(arm, []) for seed in seeds)

    seeds_screen = _iter_seeds("screen", cfg.n_trials_screen)
    picks = {dataset: {arm: [name for name, _ in coords] for arm in arm_names} for dataset in datasets}
    progress = {"screen": (n_complete("screen", picks, seeds_screen), len(datasets) * len(arm_names) * len(coords) * len(seeds_screen))}
    n_total, n_planned_total = progress["screen"]
    if cfg.n_trials_refine is not None:
        n_picks = len(datasets) * len(arm_names)
        for phase in ["refine"] + (["trainval"] if cfg.trainval else []):
            fpath_meta = _dpath_phase(camp_name, study_name, phase) / "phase_metadata.json"
            picks = load_json(fpath_meta)["matrix"] if fpath_meta.exists() else {}
            seeds = _iter_seeds(phase, cfg.n_trials_refine)
            seeds_copied = seeds[:len(seeds_screen)] if phase == "refine" else []
            n_copied = n_complete(phase, picks, seeds_copied)
            n_own = n_complete(phase, picks, seeds[len(seeds_copied):])
            progress[phase] = (n_copied + n_own, n_picks * len(seeds))
            n_total += n_own
            n_planned_total += n_picks * (len(seeds) - len(seeds_copied))
    return progress, (n_total, n_planned_total)

def _write_manifests(camp_names) -> None:
    """Rewrite the summary manifests of each of `camp_names` that has been launched (it has an artifacts dir): its
    camp_manifest.log -- one line per study in its config dir, launched or not, switched on or off -- and the
    study_manifest.log of each of those studies that has been launched (PrintLog.camp_manifest / study_manifest). All
    of it under the studies' yamls as they read now (_study_progress), so an edit shows in every manifest at the next
    call, whichever study it is of: both runners call it at every plan application and after every trial."""
    for camp_name in dict.fromkeys(camp_names):
        dpath_campaign, dpath_config = _dpath_campaign(camp_name), paths["config"] / "campaigns" / camp_name
        if not (dpath_campaign.is_dir() and dpath_config.is_dir()):
            continue
        studies = []
        for study_name in _study_names(camp_name):
            progress, active = _study_progress(camp_name, study_name), not _switched_off(camp_name, study_name)
            studies.append((study_name, None if progress is None else progress[1], active))
            if _dpath_study(camp_name, study_name).is_dir():
                PrintLog.study_manifest(_dpath_study(camp_name, study_name), None if progress is None else progress[0], active)
        PrintLog.camp_manifest(dpath_campaign, studies)

@stop.exit_protocol()  # a full disk under the runner's own writes leaves as the storage marker + exit code too
def main() -> None:
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m campaign_runner (no arguments; campaigns are queued in config/campaign_queue.yaml)")
    if stop.stop_enabled():  # opt-in checkpoint-and-stop (utils.stop; README): SIGUSR1, or the stop file itself, requests it
        if not Path(os.environ[stop.ENV_STOP_FILE]).parent.is_dir():  # found out now, not when a request can't be passed on
            raise SystemExit(f"{stop.ENV_STOP_FILE}={os.environ[stop.ENV_STOP_FILE]}: its directory does not exist.")
        stop.install_stop_handler()
    time_start = time.time()
    queue = _Queue()
    n_launched = 0
    render_proc: subprocess.Popen | None = None  # the one in-flight post-trial render, carried trial to trial across studies and campaigns alike
    settled = None  # the render whose phase manifest has been rewritten since it ended (_settle_render)
    while True:
        # one trial per round: the queue is read again before each, and the trial goes to the earliest entry with one
        # to run (_Queue.next_run)
        picked = queue.next_run()
        if picked is None:
            break
        key, how = picked
        name = _entry_name(*key[:2])
        if how == "launch":
            print(f"campaign_queue: launching '{name}'", flush=True)
            n_launched += 1
        elif how == "relaunch":
            print(f"campaign_queue: relaunching '{name}' -- its plan changed since it ran", flush=True)
        try:
            if how == "resume":
                render_proc = queue.runs[key].send(render_proc)
            else:
                # the carried render rides in untouched when it is another study's (no plan here reaches its
                # tree); a relaunch of its OWN study (plan changed, or a duplicated queue entry) settles it at
                # the phase's plan application (_reconcile_render): killed if the new plan prunes its trial.
                queue.runs[key] = _study_steps(*key[:2], render_proc)
                render_proc = next(queue.runs[key])
            outcome = None  # a trial of it has ended, and it has more to do: its steps stay where they are
        except StopIteration as e:
            outcome, render_proc = e.value
        except KeyboardInterrupt:
            outcome = "interrupted"
        if outcome == "interrupted":
            if render_proc is not None and render_proc.poll() is None:
                render_proc.terminate()
            print(f"campaign_queue: '{name}' interrupted -- exiting queue", flush=True)
            return
        if outcome == "inactive":  # switched off as its own read caught it: forgotten -- switched back on, it is launched again
            del queue.runs[key]
        elif outcome is not None:  # over, complete or not: from here on it is watched for an edit that changes its plan
            queue.runs[key] = ""
        # a trial has ended, or a study has: every queued campaign's manifests are brought up to date, with whatever
        # its studies' yamls plan by now
        _write_manifests(camp_name for camp_name, _ in queue.entries)
        if render_proc is not None and render_proc is not settled and render_proc.poll() is not None:
            _settle_render(render_proc)
            settled = render_proc
    # nothing is left for the GPUs; drain the last study's render -- exiting would kill it mid-write. An
    # idle-GPU cancellation landing during this wait costs only this render (the next launch redoes it:
    # _mark_trial_complete's render_owed); every study is already complete.
    if render_proc is not None:
        try:
            render_proc.wait()
        except KeyboardInterrupt:
            render_proc.terminate()
        else:
            if render_proc is not settled:
                _settle_render(render_proc)
    print(f"campaign_queue: drained -- {n_launched} {'study' if n_launched == 1 else 'studies'} run", flush=True)
    print(f"campaign_queue: {datetime.now(TZ_CENTRAL).strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
    print(f"campaign_queue: total time {timedelta(seconds=int(time.time() - time_start))}\n", flush=True)


if __name__ == "__main__":
    main()
