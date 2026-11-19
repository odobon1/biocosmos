"""
python -m campaign_runner
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m campaign_runner

Campaign execution is driven by the queue in config/campaign_queue.yaml: its `campaigns` list names the
runs, in order -- camp.<name> runs the campaign defined by config/campaigns/<name>.yaml. The queue
file is re-read after every campaign, so entries may be added (at any position) while one runs;
the runner exits once every listed entry has been run. A campaign's own yaml is re-read before every
trial (_Camp), so its matrix can be edited -- arms, coords, datasets added or removed, seeds added -- while
it runs, as well as between launches (run_campaign), and after it has run: at every campaign's end, the
campaigns already run are checked for an edit that changed their plan (_plan_changed) and relaunched before
the queue moves on (main).
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo
import ctypes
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
import psutil
import torch
import yaml

from utils.config import (
    CFG_PARAM_ALIASES, 
    CFG_PARAM_VALUE_ALIASES, 
    CFG_UNIVERSAL_VALUE_ALIASES,
    CampaignConfig,
    apply_overrides, 
    apply_dev_overrides,
    inject_snapshots,
    eval_groups,
    fmt_name_value,
    get_config_stats,
    get_config_train, 
    load_train_config_dict, 
    load_manifold_viz_trial_config_dict, 
    load_aliases_config_dict, 
    load_model_specific_config_dict, 
    load_dataset_specific_config_dict, 
    load_hardware_config_dict, 
    load_augmentation_config_dict, 
    load_reporting_config_dict, 
    load_dev_config_dict, 
    load_htargs_config_dict
)
from utils.data import stage_img_cache
from utils.hardware import get_slurm_alloc
from utils.report import (
    update_chkpt_selection,
    update_metric_stats,
    update_arm_metrics,
    update_best_coord,
    update_dataset_metrics,
    update_phase_metrics,
    pick_best_coords,
)
from utils.train import ArtifactManager, dpath_eval_seq, dpath_viz_cache
from utils.utils import atomic_write, dir_lock, save_pickle, save_json, load_json, update_json, utc_now
from utils import chkpt, stop
from utils.paths import paths
from utils.log import PrintLog

# Trial subprocesses (torchrun) inherit this env. expandable_segments lets the CUDA caching allocator
# hand the training step's reserved-but-unallocated pool to the large O(N^2) t-SNE buffers at eval time,
# preventing combined-set OOM (e.g. lepid, N~94k). setdefault so an explicit shell override still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


SEED0 = 42  # first trial seed; trial seeds are SEED0 .. SEED0 + n_trials - 1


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
    """Write a per-crash error log under <trial>/errors/, one file per crash (recovered *or* fatal),
    creating the dir on demand so it exists only once a crash has actually happened. Files are named
    error-<n_samps_seen>-<k>.log: <n_samps_seen> is the trial's last-checkpointed sample count read from
    trial_metadata.json (the crashed subprocess is gone, so progress comes off disk; 0 before the first
    checkpoint), and <k> is the next free index for that count (0 for the first crash there, so repeated
    crashes at the same checkpoint don't clobber). The fatal crash is additionally summarized in the
    trial-root error.log by _log_trial_error, which the manifest keys the 'Failed' bucket off of."""
    fpath_meta = dpath_trial / "trial_metadata.json"
    n_samps = load_json(fpath_meta)["progress"]["n_samps_seen"] if fpath_meta.exists() else 0
    dpath_errors = dpath_trial / "errors"
    dpath_errors.mkdir(parents=True, exist_ok=True)
    idxs = [int(p.stem.rsplit("-", 1)[1]) for p in dpath_errors.glob(f"error-{n_samps}-*.log")]
    k = max(idxs) + 1 if idxs else 0
    stderr = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else None
    body = _relevant_stderr(stderr) if stderr else traceback.format_exc()
    (dpath_errors / f"error-{n_samps}-{k}.log").write_text(body + "\n")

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

def _render_phase_tables(campaign: str, phase: str, groups: dict) -> None:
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
    ArtifactManager.dpath_phase = _dpath_phase(campaign, phase)
    matrix = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["matrix"]
    for dataset, arms in matrix.items():
        for arm in arms:
            update_arm_metrics(dataset, arm, groups, cfg_stats)
        update_dataset_metrics(dataset, groups, cfg_stats)
    update_phase_metrics(groups, cfg_stats)

def _bump_crash_counts(dpath_trial: Path, dpath_phase: Path, kind: str) -> None:
    """Increment n_crashes[kind] ('ram' | 'vram' | 'other', see _classify_crash) at the trial,
    coord, and campaign levels. The three counters are bumped independently rather than re-summed
    from the trials, so the coord and campaign totals stay accurate even when a trial's own counts are reset
    (a trial that never checkpointed is restarted from scratch; a trial dir is deleted by hand to rerun the
    trial). Each file seeds the zeroed dict at
    creation (campaign at kickoff, coord/trial by the subprocess), so a bump is a plain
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

def _dpath_campaign(campaign: str) -> Path:
    """The campaign's root dir, artifacts/<campaign>/ -- holds campaign_metadata.json and, under _phase/, the phase dirs
    (screen/, refine/, trainval/, test/)."""
    return paths["artifacts"] / campaign

def _dpath_phase(campaign: str, phase: str) -> Path:
    """A phase's dir, artifacts/<campaign>/_phase/<phase>/ ('screen' | 'refine' | 'trainval' | 'test'): the root of every artifact the runner and
    that phase's trials write (_dataset/, phase_summary/, phase_metadata.json, cfg_baseline.json, manifest.log,
    time.pkl, nccl_traces/)."""
    return _dpath_campaign(campaign) / "_phase" / phase

def _dpath_coord(dpath_phase: Path, dataset: str, arm: str, coord: str) -> Path:
    """The coord dir holding (arm, coord)'s trials on `dataset` under a phase dir:
    <phase>/_dataset/<dataset>/_arm/<arm>/_coord/<coord>."""
    return dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord

def _dpath_trial(dpath_phase: Path, dataset: str, arm: str, coord: str, seed: int) -> Path:
    """A trial's dir under a phase dir: its coord dir's _trial/<n>, n the seed's 1-based index in the seed sweep
    (SEED0 -> 1, SEED0 + 1 -> 2, ...)."""
    return _dpath_coord(dpath_phase, dataset, arm, coord) / "_trial" / str(seed - SEED0 + 1)

def _get_commit_hash() -> str:
    """HEAD commit hash of the repo this runner lives in, for campaign provenance."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

def _is_dirty(name: str) -> bool:
    """Whether the code the campaign runs is not exactly the recorded commit's: the repo's tracked files differ from
    HEAD (staged or unstaged edits; untracked files don't count, as with `git describe --dirty`), or the campaign's
    own yaml, config/campaigns/<name>.yaml, is untracked (a campaign the commit doesn't have)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    return bool(git("status", "--porcelain", "--untracked-files=no")) or not git("ls-files", "--", f"config/campaigns/{name}.yaml")

def _freeze_aliases(aliases: dict) -> dict:
    """The alias tables in json-safe form for cfg_baseline.json: config.param_value's per-key tables and
    config.universal_value are keyed by override VALUES -- floats/ints (lr.init, batch_size), bools/null
    (universal_value) -- and json object keys are strings, so a plain dump would silently stringify them.
    The reloaded tables would then no longer match the values they alias: every aliased arm / coord name
    shifts on the campaign's first from-disk read, and the plan diff takes the renames for removals +
    additions (completed trials deleted and rerun). Held as [value, alias] pair lists on disk instead;
    _thaw_aliases rebuilds the dicts."""
    cfg = aliases["config"]
    return {**aliases, "config": {
        **cfg,
        "param_value": {param: [[v, a] for v, a in table.items()] for param, table in cfg["param_value"].items()},
        "universal_value": [[v, a] for v, a in cfg["universal_value"].items()],
    }}

def _thaw_aliases(aliases: dict) -> dict:
    """Inverse of _freeze_aliases: the pair-list tables back to dicts, non-string keys intact."""
    cfg = aliases["config"]
    return {**aliases, "config": {
        **cfg,
        "param_value": {param: dict(pairs) for param, pairs in cfg["param_value"].items()},
        "universal_value": dict(cfg["universal_value"]),
    }}

def _load_or_create_campaign_config(campaign: str) -> dict:
    """Load the campaign's frozen config snapshot, creating it on first launch.

    On first launch nine config sources are bundled into a single `artifacts/<campaign>/_phase/screen/cfg_baseline.json` (the refine phase carries a copy, _copy_refine_picks)
    under the keys `train`, `hardware`, `manifold_viz`, `model_specific`, `dataset_specific`, `augmentation`,
    `reporting`, `dev`, `htargs`. The `train` snapshot is derived from `config/trial/train/train.yaml` (with `config/trial/train/dev.yaml`'s
    overrides folded in when `dev` is on); the other eight are `config/trial/hardware.yaml`, `config/{trial,render}/manifold_viz.yaml`,
    `config/trial/train/model_specific.yaml`, `config/trial/train/dataset_specific.yaml`, `config/trial/train/augmentation.yaml`,
    `config/trial/reporting.yaml`, `config/trial/train/dev.yaml` and `config/trial/train/htargs.yaml` verbatim. Every trial
    starts from the `train` snapshot and has the sibling snapshots injected per trial (as `hw`, `manifold_viz`,
    `model_specific`, `dataset_specific`, `augmentation`, `reporting`, `dev_overrides`, `htarg`). `htarg` is injected
    before the arm / coord overrides are applied, since `htarg.*` is a swept dimension. Re-applying the frozen
    `dev` overrides per trial is idempotent -- they are already folded into `train` -- but keeps a later
    `config/trial/train/dev.yaml` edit out of the campaign.
    Model-family `opt` defaults are left unresolved in `train` (kept `null`) and filled per trial from the
    `model_specific` snapshot, so a per-arm/coord `model.arch.model_type` override still picks up the matching
    family's defaults; a null `n_epochs` / `n_chkpts` is likewise left unresolved and filled per trial from the
    `dataset_specific` snapshot as per the trial's dataset. The `augmentation` snapshot is read only by a trial
    whose `aug` is `custom`. Every later relaunch (resume or matrix extension) reloads that
    snapshot rather than re-reading the YAML, so edits to any config file after a campaign's first launch
    never alter that campaign -- all of its trials, original or added later, train against the same
    frozen config. The alias tables ride as [value, alias] pairs on disk and are rebuilt on load
    (_freeze_aliases / _thaw_aliases), so their non-string keys survive the json round trip."""
    fpath = _dpath_phase(campaign, "screen") / "cfg_baseline.json"
    if fpath.exists():
        cfg_snapshot = load_json(fpath)
        cfg_snapshot["aliases"] = _thaw_aliases(cfg_snapshot["aliases"])
        return cfg_snapshot

    cfg_dev = load_dev_config_dict()
    cfg_general = apply_dev_overrides(load_train_config_dict(), cfg_dev)
    cfg_snapshot = {
        "train": cfg_general,
        "hardware": load_hardware_config_dict(),
        "manifold_viz": load_manifold_viz_trial_config_dict(),
        "model_specific": load_model_specific_config_dict(),
        "dataset_specific": load_dataset_specific_config_dict(),
        "augmentation": load_augmentation_config_dict(),
        "reporting": load_reporting_config_dict(),
        "dev": cfg_dev,
        "htargs": load_htargs_config_dict(),
        "aliases": load_aliases_config_dict(),
    }
    fpath.parent.mkdir(parents=True, exist_ok=True)
    save_json({**cfg_snapshot, "aliases": _freeze_aliases(cfg_snapshot["aliases"])}, fpath)
    return cfg_snapshot

def _alias_tables(aliases: dict | None):
    """The three name-alias tables: a campaign's FROZEN aliases when one is supplied (so its arm / coord
    names can never shift mid-campaign), else the live ones loaded at import."""
    if aliases is None:
        return CFG_PARAM_ALIASES, CFG_PARAM_VALUE_ALIASES, CFG_UNIVERSAL_VALUE_ALIASES
    cfg_aliases = aliases["config"]
    return cfg_aliases["param"], cfg_aliases["param_value"], cfg_aliases["universal_value"]

def _alias_pair(k: str, v, aliases: dict | None = None) -> str:
    """Render one override as a 'key-value' name component, with the key mapped through
    CFG_PARAM_ALIASES and the value through CFG_PARAM_VALUE_ALIASES (per original key), falling
    back to CFG_UNIVERSAL_VALUE_ALIASES (key-independent) when no per-key alias exists,
    e.g. ('batch_size', 2048) -> 'bs-2k'."""
    param, param_value, universal = _alias_tables(aliases)
    if v in param_value.get(k, {}):
        v_aliased = param_value[k][v]
    # identity guard: dict lookup uses ==, and True == 1 / False == 0 would alias numeric values
    elif v is None or isinstance(v, bool):
        v_aliased = universal[v]
    else:
        v_aliased = v
    return f"{param.get(k, k)}-{fmt_name_value(v_aliased)}"

def _derive_item_name(item: dict, aliases: dict | None = None) -> str:
    """Name an unnamed `ablation_arms` / `hpo_coords` item by its overrides: _alias_pair components
    joined by '_', e.g. {'loss1.targ': 'mp', 'batch_size': 2048} -> 'Targ-MP_BS-2k'."""
    return "_".join(_alias_pair(k, v, aliases) for k, v in item.items())

def _item_name(item: dict, aliases: dict | None = None) -> str | None:
    """The name component an item contributes: its explicit 'name', or a name derived from its
    overrides via _derive_item_name when 'name' is absent. An explicit 'name: null' returns
    None -- the item contributes no component and is skipped when member names are joined."""
    return item["name"] if "name" in item else _derive_item_name(item, aliases)

def _expand_combo_lists(item: dict, aliases: dict | None = None) -> list[dict]:
    """Expand an item's combo lists (list-valued overrides) into scalar items, one per combination
    of list values; several combo lists in one item cross with each other, the last-listed key
    varying fastest. The chosen 'key-value' pairs always show in the name: appended to an
    explicit 'name' (e.g. {'batch_size': [1024, 2048], 'name': 'hp'} -> 'hp_BS-1k', 'hp_BS-2k'),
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
    """Expand one camp-yaml override list (`param`: 'ablation_arms' -> the arms, 'hpo_coords' -> the
    coords) from its combo groups into the full list of (name, overrides) members.

    The list is a list of combo groups; each combo group is a list of partial members (a dict of
    dotted-key overrides plus an optional 'name'; an item without one is named from its overrides
    via _derive_item_name, e.g. {'loss1.targ': 'mp'} -> 'Targ-MP'). An override value given as a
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

def _expand_matrix(ablation_arms: list[list[dict]], hpo_coords: list[list[dict]], aliases: dict | None = None,
                   baseline_overrides: dict | None = None) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """(arms, coords): the campaign's arms expanded from `ablation_arms` and its coords from `hpo_coords`
    (each per _expand_combo_groups). Every arm is crossed with every coord and both are laid over
    `baseline_overrides`, the three override sets merging into one trial config, so they form ONE override
    space: a key may appear in exactly one of them (a key in two would have two values fighting to define
    it). baseline_overrides is nameless -- it is not expanded and never reaches a name, so the arms and
    coords read exactly as they would with it empty."""
    arms = _expand_combo_groups(ablation_arms, "ablation_arms", aliases)
    coords = _expand_combo_groups(hpo_coords, "hpo_coords", aliases)
    keys = {"ablation_arms": {k for _, payload in arms for k in payload},
            "hpo_coords": {k for _, payload in coords for k in payload},
            "baseline_overrides": set(baseline_overrides or {})}
    for a, b in (("ablation_arms", "hpo_coords"), ("baseline_overrides", "ablation_arms"),
                 ("baseline_overrides", "hpo_coords")):
        shared = keys[a] & keys[b]
        if shared:
            raise ValueError(
                f"override key(s) {sorted(shared)} appear in both {a} and {b}; "
                f"each override key must belong to exactly one of baseline_overrides / ablation_arms / hpo_coords."
            )
    return arms, coords

def _write_overrides(dpath_coord: Path, arm_payload: dict, coord_payload: dict, baseline_payload: dict) -> None:
    """The coord dir's overrides.json: the declared overrides kept apart under 'arm' / 'coord' / 'baseline'
    (the stats overrides bands read the arm and coord sides separately; the campaign-wide baseline side is
    uniform across every row, so it names nothing -- it is recorded so test.py and tools.regen_learning_curves
    can rebuild a trial's effective config from this file alone), each side's keys in declaration order -- the camp
    yaml's, combo groups first to last (_expand_combo_groups' payload order): the arm's hpo2d tables take their axes off
    the coord side's two keys (report._render_hpo2d_tables)."""
    dpath_coord.mkdir(parents=True, exist_ok=True)
    with atomic_write(dpath_coord / "overrides.json", "w") as f:  # rewritten at every trial launch of the coord, under its readers
        json.dump({"arm": arm_payload, "coord": coord_payload, "baseline": baseline_payload}, f, indent=2)

def _iter_seeds(n_trials: int) -> list[int]:
    return list(range(SEED0, SEED0 + n_trials))

def _matrix_items(matrix: dict) -> dict[str, list]:
    """The distinct datasets / arms / coords a {dataset: {arm: [coords]}} matrix plans, each in first-seen order."""
    return {
        "datasets": list(matrix),
        "arms": list(dict.fromkeys(arm for arms in matrix.values() for arm in arms)),
        "coords": list(dict.fromkeys(coord for arms in matrix.values() for coords in arms.values() for coord in coords)),
    }

def _prune_removed(campaign: str, phase: str, prev_seeds: list, seeds: list, prev: dict, matrix: dict, groups: dict) -> bool:
    """Delete the artifacts of every dataset / arm / coord / seed the phase's recorded plan (`prev_seeds`, `prev`: the
    plan last applied) has that the current plan (`seeds`, `matrix`) drops -- an item removed from the camp yaml, a
    seed count lowered, or a refine pick replaced by a new screening best:
    its dir under _dataset/ (the dataset), _dataset/<dataset>/_arm/ (the arm) or .../_coord/ (the coord), trials
    and stats included, or, for a seed, its trial dir (.../_trial/<n>) under every coord the plan keeps, so the
    tree mirrors the plan (a dir that never came to exist -- the item's trials never launched -- needs nothing). What
    the trainval phase drops goes from the campaign's test tree as well (artifacts/<campaign>/_phase/test/, test.py's
    scores of the trainval models, laid out the same way). A coord a trial went from has its checkpoint selection and
    coord_summary redone over the trials it has left (update_chkpt_selection / update_metric_stats, as at a trial
    completion: both aggregate over the coord's completed trials, and a shrink brings no completion of its own to
    redo them at) -- not in the trainval phase, which runs no evals. Returns whether anything was dropped."""
    dpath_phase = _dpath_phase(campaign, phase)
    roots = [dpath_phase] + ([_dpath_phase(campaign, "test")] if phase == "trainval" else [])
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
        print(f"Campaign: '{campaign}' {phase}: removed {label}", flush=True)
    seeds_removed = [seed for seed in prev_seeds if seed not in seeds]
    shrunk = set()  # the kept coords a trial actually went from
    for seed in seeds_removed:
        for root in roots:
            for combo in kept:
                dpath_trial = _dpath_trial(root, *combo, seed)
                if dpath_trial.exists():
                    shutil.rmtree(dpath_trial)
                    shrunk.add(combo)
        print(f"Campaign: '{campaign}' {phase}: removed seed {seed}", flush=True)
    if shrunk and phase != "trainval":
        cfg_stats = get_config_stats()
        ArtifactManager.dpath_phase = dpath_phase
        for combo in kept:
            if combo in shrunk:
                ArtifactManager.dataset = combo[0]
                ArtifactManager.dpath_coord = _dpath_coord(dpath_phase, *combo)
                update_chkpt_selection(groups, cfg_stats)
                update_metric_stats(groups, cfg_stats)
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

def _build_trial_cfg_dict(cfg_snapshot: dict, campaign: str, phase: str, arm: str, coord: str, overrides: dict,
                          seed: int, dataset: str, idx_seed: int,
                          idx_trial: int | None = None, n_trials_total: int | None = None, chkpt_stop: int | None = None) -> dict:
    """Effective per-trial config dict: frozen campaign snapshot + trial identity (incl. the phase whose tree the
    trial writes to) + the trainval phase's `chkpt_stop` (phase-level settings laid over the snapshot: the trainval
    partition, and the checkpoint training stops at; not overrides, so not recorded as such) + the merged arm +
    coord overrides."""
    cfg_dict = deepcopy(cfg_snapshot["train"])
    cfg_dict["campaign"] = campaign
    cfg_dict["phase"] = phase
    cfg_dict["arm"] = arm
    cfg_dict["coord"] = coord
    cfg_dict["seed"] = seed
    cfg_dict["dataset"] = dataset
    cfg_dict["idx_seed"] = idx_seed
    cfg_dict["idx_trial"] = idx_trial
    cfg_dict["n_trials_total"] = n_trials_total
    inject_snapshots(cfg_dict, cfg_snapshot)
    cfg_dict["_overrides"] = overrides
    if chkpt_stop is not None:
        cfg_dict["split"]["train_pt"] = "trainval"
        cfg_dict["chkpt_stop"] = chkpt_stop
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
    dpath_phase = _dpath_phase(cfg_dict["campaign"], cfg_dict["phase"])
    env = os.environ.copy()
    env.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")  # collectives retained per rank
    env.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
    env.setdefault(
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE",
        str(dpath_phase / f"nccl_trace_{cfg_dict['arm']}_{cfg_dict['coord']}_{cfg_dict['dataset']}_{cfg_dict['seed']}_rank"),
    )

    # start_new_session isolates torchrun from the terminal's Ctrl-C so the
    # campaign drives teardown itself (via _reap_subtree) rather than racing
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
        # memory budget of later trials) and Ctrl-C / SIGTERM of the campaign
        # (the detached trial would otherwise keep running). A process-group
        # kill is insufficient: elastic puts each rank in its own session.
        _reap_subtree(spare_root=spare_render_pid)
        _stash_nccl_dumps(dpath_phase)

    # Bounded: don't re-hang if a worker is wedged in uninterruptible sleep and
    # still holding the pipe; the daemon thread is torn down at interpreter exit.
    reader.join(timeout=30)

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
    # launch (_run_phase; a job chain: utils.job_chain.plan) instead of by hand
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
    carrying them (_run_phase), so a deletion that fails -- or a run that dies before it -- costs disk until the
    next launch, never the trial: the failure is reported and the trial stays complete."""
    try:
        shutil.rmtree(dpath_trial / "chkpts")
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"WARNING: could not delete {dpath_trial / 'chkpts'} ({e!r}) -- the trial is complete regardless; "
              f"a relaunch retries the deletion.", flush=True)

def _render_trial_rel(campaign: str, phase: str, trial: tuple) -> str:
    """A trial's artifacts path relative to artifacts/, from its (dataset, arm, coord, seed) -- the form
    tools.regen_manifold_viz takes."""
    dataset, arm, coord, seed = trial
    return f"{campaign}/_phase/{phase}/_dataset/{dataset}/_arm/{arm}/_coord/{coord}/_trial/{seed - SEED0 + 1}"

def _spawn_render(campaign: str, phase: str, trial: tuple) -> subprocess.Popen:
    """Spawn the post-trial manifold-viz render as a detached, CPU-only process so it overlaps the next
    trial's training. It renders purely from the trial's cached projections.npz (no GPU/DDP), using the
    campaign's frozen config snapshot. CUDA_VISIBLE_DEVICES is cleared so it never contends for the GPUs,
    and the worker is held to a quarter of the cores so it doesn't oversubscribe the next trial's
    dataloaders -- the render has the whole next trial to finish, so it can afford to go slow. That core
    budget is enforced twice over: RENDER_MAX_WORKERS caps the plot-job process fan-out, and the
    numba/BLAS thread caps hold the UMAP stage (NN-descent + layout run numba-parallel, the pooled PCA
    runs on BLAS), which runs single-process BEFORE that fan-out and would otherwise burst to every core.
    The returned proc carries `campaign` / `phase` / `trial` (the (dataset, arm, coord, seed) it renders)
    as attributes, which _reconcile_render reads to tell whether a plan about to be applied touches the
    render's tree."""
    cmd = [sys.executable, "-m", "tools.regen_manifold_viz", _render_trial_rel(campaign, phase, trial), "snapshot"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cap = str(max(1, len(os.sched_getaffinity(0)) // 4))
    for var in ("RENDER_MAX_WORKERS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, cap)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    proc.campaign, proc.phase, proc.trial = campaign, phase, trial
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

def _reconcile_render(render_proc: subprocess.Popen | None, campaign: str, phase: str,
                      plans_new: list) -> subprocess.Popen | None:
    """Settle the in-flight render against the plans _run_phase is about to apply, never parking the GPUs
    for the render's duration (~1.5 h on lepid, past the cluster's 1-hour 0%-utilization cancellation).
    Another campaign's render rides through untouched: no plan here reaches its tree. A render of this
    campaign whose trial the reconciled plan of its own phase drops is killed before the prune deletes the
    dir it is writing (_prune_removed) -- its output goes with the dir anyway, and left alive its mkdirs
    would resurrect a metadata-less stub of the dir that trips every _trial_dpaths sweep after. A screen
    render whose coord the refine plan picked, with the pick-copy still ahead, gets a bounded wait
    (_copy_refine_picks must not copytree a dir being written, and the copy should carry the finished
    stills), then is killed if still running -- the copy proceeds without the remaining stills, and the
    render stays owed (render_owed, which the copy carries): the refine copy's is redone as the refine phase
    skips over it, the screen trial's own at the next launch (printed). Every other render runs on: the plans
    touch nothing it reads or writes (its trial dir and its arm's best_coord/ mirror, all in a kept trial's
    tree). Returns the render still in flight, or None when it ended here."""
    if render_proc is None or render_proc.campaign != campaign or render_proc.poll() is not None:
        return render_proc
    trial_rel = _render_trial_rel(campaign, render_proc.phase, render_proc.trial)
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
        if coord in plans_new[-1].matrix[dataset][arm] and not (_dpath_phase(campaign, "refine") / rel).exists():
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
        if any((dpath_viz_cache(d) / name).exists() for name in ("projections.npz", "projections_pooled.npz", "embs.npz")):
            return True
    return False

def _raise_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt

def _del_base_eval_cache() -> None:
    dpath = paths["root"] / "base_eval_cache"
    if dpath.exists():
        shutil.rmtree(dpath)
        print("deleted base_eval_cache/ (del_base_eval_cache)", flush=True)

def _campaign_metadata(campaign: str, runner: str) -> None:
    """Create artifacts/<campaign>/campaign_metadata.json on the campaign's first launch, stamping its
    datetime_start and the `runner` launching it -- the command's module: 'campaign_runner', or 'job_chain_runner'
    (utils.job_chain.plan). datetime_last_seen is refreshed from there on by every trial's checkpoint write
    (utils.train.ArtifactManager.update_campaign_time), so on a campaign that is over it reads as the
    campaign's completion time. A relaunch keeps the recorded start, and has to be by the same runner: a
    campaign one of the two started is refused by the other (they hold a campaign to different rules -- a job
    chain's sessions need not have the same number of GPUs)."""
    dpath_campaign = _dpath_campaign(campaign)
    dpath_campaign.mkdir(parents=True, exist_ok=True)
    fpath = dpath_campaign / "campaign_metadata.json"
    with dir_lock(dpath_campaign):  # the lock its updates hold (update_json): checked and created as one section
        if not fpath.exists():
            now = utc_now()
            save_json({"datetime_start": now, "datetime_last_seen": now, "runner": runner}, fpath)
        elif (started_with := load_json(fpath)["runner"]) != runner:
            raise SystemExit(f"campaign '{campaign}' was started with python -m {started_with}: python -m {runner} can't "
                             f"pick it up.")

def _phase_metadata(campaign: str, name: str, phase: str, seeds: list[int], matrix: dict, groups: dict,
                    same_gpus: bool = True) -> tuple[dict, Path]:
    """Load (or, on the phase's first launch, create) the phase's phase_metadata.json and record its plan: `seeds` and
    `matrix` ({dataset: {arm: [coords]}} -- the phase's planned (dataset, arm, coord) combos in campaign order: every
    coord under every arm for the screening phase, each arm's picked coord for the refine and trainval phases -- the
    shape the stats code keys its sweep gates and table rows off). A plan that differs from the recorded one (a
    relaunch, or a live edit of the camp yaml) is reconciled with the tree: its additions are announced, and whatever
    the recorded plan has that it drops is deleted (_prune_removed) and the phase's cross-coord tables re-rendered
    without it. The GPU count must match the phase's first launch -- unless `same_gpus` is False (a job chain, whose
    sessions need not have the same number: utils.job_chain.plan). Returns (metadata, its path)."""
    n_gpus = torch.cuda.device_count()
    slurm_alloc = get_slurm_alloc()
    fpath_meta = _dpath_phase(campaign, phase) / "phase_metadata.json"
    pruned = False
    if fpath_meta.exists():
        metadata = load_json(fpath_meta)
        if same_gpus and metadata["n_gpus"] != n_gpus:
            raise RuntimeError(
                f"GPU count mismatch: campaign '{campaign}' was run with "
                f"{metadata['n_gpus']} GPUs but current environment has {n_gpus}."
            )
        prev_items, items = _matrix_items(metadata["matrix"]), _matrix_items(matrix)
        prev_items["seeds"], items["seeds"] = metadata["seeds"], seeds
        for kind in items:
            added = [v for v in items[kind] if v not in prev_items[kind]]
            if added:
                print(f"Campaign: '{campaign}' {phase}: {kind} added: {added}", flush=True)
        pruned = _prune_removed(campaign, phase, metadata["seeds"], seeds, metadata["matrix"], matrix, groups)
        # record the planned matrix so the next read can tell what it added or dropped -- into the file as it reads
        # NOW, under its lock (update_json), not over the copy read above: the pruning in between can take a while,
        # and whatever a trial process added to the file meanwhile (its duration, memory, a crash count) must survive
        with update_json(fpath_meta) as metadata:
            metadata["seeds"] = seeds
            metadata["matrix"] = matrix
    else:
        now = utc_now()
        metadata = {
            "datetime_start": now,  # the phase's first launch; kept by every relaunch
            "datetime_last_seen": now,  # refreshed by every trial's checkpoint write (utils.train.ArtifactManager.update_campaign_time)
            "duration": "0-00:00:00",
            "commit": _get_commit_hash(),  # repo HEAD at first launch; not updated by relaunches
            "dirty": _is_dirty(name),  # (true) tracked files differed from that commit at first launch, or the camp yaml is untracked: the code run was not exactly the commit's
            "n_gpus": n_gpus,
            "n_cpus": slurm_alloc["n_cpus"],
            "ram": slurm_alloc["ram"],
            "memory": {"ram": None, "vram": None},  # peak used/total, max-merged across trials
            "n_crashes": {"ram": 0, "vram": 0, "other": 0},  # running totals of crashes across all trials, bucketed by cause (see _classify_crash / _bump_crash_counts)
            "seeds": seeds,
            "matrix": matrix,
        }
        save_json(metadata, fpath_meta)
    if pruned:  # the tables' rows changed: render them over the recorded matrix now rather than at the next trial end (the workbooks a sweep later)
        _render_phase_tables(campaign, phase, groups)
    return metadata, fpath_meta

def _refine_picks(campaign: str, datasets: list[str], arm_names: list[str]) -> dict:
    """The refine matrix, {dataset: {arm: [coord]}}: the single coord each arm goes into the refine phase with, per
    dataset -- its current screening best, the coord with the highest across-trial mean Native mAP composite All
    score at its selected checkpoint (report.pick_best_coords; every arm has one, the screening phase having
    completed in full). Every coord decision is made here, on the screening results alone: the refine phase only adds
    trials to the pick (a steadier curve for the trainval checkpoint selection), never re-ranks. A relaunch or live
    edit whose screening results have moved (coords or seeds added or removed) replaces the pick with the new best,
    the old pick's refine artifacts (and, downstream, its trainval models and test scores) deleted (_prune_removed)."""
    ArtifactManager.dpath_phase = _dpath_phase(campaign, "screen")
    best = pick_best_coords()  # {(arm, dataset): coord}
    return {dataset: {arm: [best[(arm, dataset)]] for arm in arm_names} for dataset in datasets}

def _write_phase_snapshot(dpath_phase: Path, cfg_snapshot: dict) -> None:
    """Give a later phase its own copy of the campaign's frozen config snapshot (the screening phase's
    cfg_baseline.json), so every phase tree is self-contained for the regen tools. Write-once."""
    dpath_phase.mkdir(parents=True, exist_ok=True)
    fpath = dpath_phase / "cfg_baseline.json"
    if not fpath.exists():
        save_json({**cfg_snapshot, "aliases": _freeze_aliases(cfg_snapshot["aliases"])}, fpath)

def _copy_refine_picks(campaign: str, matrix: dict, cfg_snapshot: dict) -> None:
    """Seed the refine tree from the screening tree: the campaign's frozen config snapshot (_write_phase_snapshot),
    then for each pick of the refine `matrix` ({dataset: {arm: [coord]}}) its coord dir wholesale -- every screening
    seed's trial, config/overrides/coord_metadata and coord_summary -- so the refine tree reads as if the coord had run
    there from the start; the refine phase then tops it up to n_trials_refine seeds. Copy-once per coord: an existing
    refine coord dir (a relaunch, or an earlier plan of this run) is left as is, so only a new pick's dir (a first
    pick, or one replacing a superseded pick) comes over."""
    dpath_refine = _dpath_phase(campaign, "refine")
    _write_phase_snapshot(dpath_refine, cfg_snapshot)
    for dataset, arms in matrix.items():
        for arm, coords in arms.items():
            for coord in coords:
                rel = Path("_dataset") / dataset / "_arm" / arm / "_coord" / coord
                if not (dpath_refine / rel).exists():
                    shutil.copytree(_dpath_phase(campaign, "screen") / rel, dpath_refine / rel)

def _trainval_stops(campaign: str, matrix: dict) -> dict[tuple[str, str, str], int]:
    """{(dataset, arm, coord): checkpoint index} over the refine phase's matrix: the checkpoint each pick is trained
    up to in the trainval phase -- its refine-selected one, the argmax of the pick's across-trial mean Native mAP
    composite All curve over its refine trials (report.update_chkpt_selection's sel_chkpt, read from the
    refine coord's coord_metadata.json; final once every refine trial of the pick is in). Index 0 is the base eval,
    a selection candidate like any other: a pick whose pretrained model beat its own trained checkpoints trains
    not at all in the trainval phase and delivers those base weights (train.py's _deliver_base_model)."""
    return {
        (dataset, arm, coord): load_json(
            _dpath_coord(_dpath_phase(campaign, "refine"), dataset, arm, coord) / "coord_metadata.json"
        )["sel_chkpt"]["idx"]
        for dataset, arms in matrix.items()
        for arm, coords in arms.items()
        for coord in coords
    }

_PHASES = ("screen", "refine", "trainval")  # campaign order: each phase plans over the earlier ones' results

class _Plan(NamedTuple):
    """One phase's plan under one read of the camp yaml (_plan_phase): `arms` / `coords` the (name, overrides)
    members its matrix draws on, `matrix` ({dataset: {arm: [coords]}}) the planned (dataset, arm, coord) combos in
    campaign order (see _phase_metadata), `seeds` the trial seeds, `chkpt_stops` ({(dataset, arm, coord): checkpoint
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

def _plan_phase(campaign: str, phase: str, cfg: CampaignConfig, arms: list, coords: list) -> _Plan:
    """`phase`'s plan under one read of the camp yaml (`cfg`, with its `arms` / `coords` expanded): the screening
    phase plans every coord under every arm on every dataset over n_trials_screen seeds; the refine phase each arm's
    pick per dataset (_refine_picks -- from the screening results, so the screening phase must be complete) over
    n_trials_refine seeds; the trainval phase the refine matrix again, each pick stopped at its refine-selected checkpoint
    (_trainval_stops -- from the refine results, so the refine phase must be complete)."""
    datasets = list(cfg.datasets)
    arm_names = [name for name, _ in arms]
    if phase == "screen":
        matrix = {dataset: {arm: [name for name, _ in coords] for arm in arm_names} for dataset in datasets}
        return _Plan(arms, coords, datasets, _iter_seeds(cfg.n_trials_screen), matrix, None)
    matrix = _refine_picks(campaign, datasets, arm_names)
    picked = {coord for arms_ in matrix.values() for coords_ in arms_.values() for coord in coords_}
    coords_refine = [(name, payload) for name, payload in coords if name in picked]
    chkpt_stops = _trainval_stops(campaign, matrix) if phase == "trainval" else None
    return _Plan(arms, coords_refine, datasets, _iter_seeds(cfg.n_trials_refine), matrix, chkpt_stops)

def _plan_phases(campaign: str, phase: str, cfg: CampaignConfig, arms: list, coords: list) -> list[_Plan] | None:
    """The plans of every phase up to and including `phase` -- [screening], [screening, refine] or [screening, refine,
    trainval], each derived from the earlier ones' results (_plan_phase) -- or None when `phase` can't run under
    this read of the camp yaml: the read switched it off (n_trials_refine: null / trainval: false), or an earlier
    phase has a planned trial that isn't complete -- an arm, coord, dataset or seed added while a later phase ran
    needs its screening (and refine) trials before that phase can plan over it."""
    if (phase == "refine" and cfg.n_trials_refine is None) or (phase == "trainval" and not cfg.trainval):
        return None
    plans = []
    for earlier in _PHASES[:_PHASES.index(phase)]:
        plan = _plan_phase(campaign, earlier, cfg, arms, coords)
        dpath_earlier = _dpath_phase(campaign, earlier)
        if any(not _check_trial_completion(_dpath_trial(dpath_earlier, *trial)) for trial in plan.trials()):
            return None
        plans.append(plan)
    plans.append(_plan_phase(campaign, phase, cfg, arms, coords))
    return plans

class _Camp:
    """The campaign's config/campaigns/<name>.yaml, re-read on demand -- before every trial and at each phase transition
    (_run_phase, run_campaign) -- so edits to a running campaign take effect. read() returns (cfg, arms, coords): the
    file's CampaignConfig and the arms / coords it expands to (_expand_matrix). A read that differs from the last is
    checked before it is handed out: every arm x coord's effective TrainConfig is constructed for every dataset, so a
    misconfigured combination (a bad override key, a batch_size that doesn't band-shard over world_size x
    loss_chunk_size) fails here rather than at its trial's launch. A read that fails is printed and the last good
    read returned -- a file mid-edit (unparseable, an invalid field, a duplicate name, a bad override) never takes
    the running campaign down -- except the run's first, which raises. The queue reads a campaign already run the
    same way, to tell whether an edit has changed its plan (_plan_changed)."""

    def __init__(self, campaign: str, name: str, cfg_snapshot: dict):
        self.campaign = campaign
        self.name = name
        self.cfg_snapshot = cfg_snapshot
        self.last: tuple | None = None

    def read(self) -> tuple[CampaignConfig, list, list]:
        try:
            cfg = _load_campaign_config(self.name)
            arms, coords = _expand_matrix(cfg.ablation_arms, cfg.hpo_coords, self.cfg_snapshot["aliases"],
                                          cfg.baseline_overrides)
            if (cfg, arms, coords) != self.last:
                self._check(cfg, arms, coords)
        except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
            if self.last is None:
                raise
            print(f"camp.{self.name}: config invalid -- keeping the last good read until it is fixed: {e}", flush=True)
            return self.last
        self.last = (cfg, arms, coords)
        return self.last

    def _check(self, cfg: CampaignConfig, arms: list, coords: list) -> None:
        # Seed only needs to be representative -- config validation is seed-independent beyond requiring a non-null
        # seed -- and the phase-level injection (the trainval phase's chkpt_stop) is internal, so the
        # screening-phase config stands for every phase's.
        for dataset in cfg.datasets:
            for arm, arm_payload in arms:
                for coord, coord_payload in coords:
                    cfg_dict = _build_trial_cfg_dict(self.cfg_snapshot, self.campaign, "screen", arm, coord,
                                                     {**cfg.baseline_overrides, **arm_payload, **coord_payload},
                                                     SEED0, dataset, 0)
                    try:
                        get_config_train(cfg_dict=cfg_dict)
                    except Exception as e:
                        raise ValueError(f"invalid config for arm '{arm}' / coord '{coord}' on dataset '{dataset}': {e}") from e

def _apply_plan(campaign: str, name: str, phase: str, cfg_snapshot: dict, plan: _Plan, same_gpus: bool = True) -> None:
    """Bring the phase's tree in line with `plan` -- at its first application (phase entry) and again whenever a
    re-read of the camp yaml changed it: the refine tree's new picks copied over from screening (_copy_refine_picks), the
    trainval tree's config snapshot (_write_phase_snapshot), phase_metadata.json reconciled (_phase_metadata: the
    seeds and matrix recorded, what the previous plan had and this one drops pruned), each arm's arm_summary/best_coord/ mirror
    reconciled (update_best_coord), the image-cache staging, and the manifest, rewritten over the planned
    trials."""
    dpath_phase = _dpath_phase(campaign, phase)
    if phase == "refine":
        _copy_refine_picks(campaign, plan.matrix, cfg_snapshot)
    elif phase == "trainval":
        _write_phase_snapshot(dpath_phase, cfg_snapshot)
    _, fpath_meta = _phase_metadata(campaign, name, phase, plan.seeds, plan.matrix, eval_groups(cfg_snapshot["reporting"]),
                                    same_gpus)

    # a plan that grows an arm (a coord or a seed added) leaves it short of its trials again: its arm_summary/best_coord/ mirror
    # goes here, the moment the edit is applied, rather than surviving until the arm's next completed trial -- the
    # dir never outlives the completion it stands for. Rebuilt once the arm is whole again (update_arm_metrics).
    ArtifactManager.dpath_phase = dpath_phase
    for dataset, arms in plan.matrix.items():
        for arm in arms:
            update_best_coord(dataset, arm)

    # Node-local image-cache staging, up front: fail fast (before any trial) if a pack is missing, and record
    # per-dataset staging seconds. null = dataset unused this campaign, or img caching off in every arm and
    # coord. Effective per trial = frozen hw baseline overlaid with its arm's / coord's hw.use_img_cache
    # override, so an override-level enable is still checked/staged at startup rather than erroring
    # mid-campaign.
    cfg_hardware = cfg_snapshot["hardware"]
    runtime_img_cache = {ds: None for ds in sorted(paths["imgs"])}
    use_img_cache = any(
        payload.get("hw.use_img_cache", cfg_hardware["use_img_cache"]) for _, payload in [*plan.arms, *plan.coords]
    )
    if use_img_cache:
        missing = [ds for ds in plan.datasets if not (paths["img_cache"] / ds / "meta.json").exists()]
        if missing:
            raise FileNotFoundError(
                f"use_img_cache is enabled but no image pack exists for {missing} under {paths['img_cache']} "
                f"-- build first: python -m tools.build_img_cache"
            )
        for dataset in plan.datasets:
            runtime_img_cache[dataset] = round(stage_img_cache(dataset), 2)
    with update_json(fpath_meta) as metadata:  # staging can take minutes: the file is updated as it reads now, not as it read before
        metadata["runtime_img_cache"] = runtime_img_cache

    trials = plan.trials()
    print(f"Campaign: '{campaign}' {phase} ({len(trials)} trials)")
    PrintLog.manifest(dpath_phase, trials, plan.seeds, in_progress=[])

def _run_phase(campaign: str, phase: str, cfg_snapshot: dict, camp: _Camp, done: set,
               render_proc: subprocess.Popen | None) -> tuple[str, subprocess.Popen | None]:
    """Run one phase's trials under artifacts/<campaign>/_phase/<phase>/, re-planning from the camp yaml between trials: each
    round re-reads it (camp.read), re-derives the phase's plan from it and the earlier phases' results (_plan_phases)
    and, when that differs from the plan applied, applies it (_apply_plan: the tree pruned of what was removed,
    additions recorded and staged, the manifest rewritten -- the earlier phases' trees reconciled the same way), then
    launches the first planned trial that is neither complete nor in `done` -- run-wide, the trials this run has dealt
    with: launched and then completed or failed for good, or found complete -- so a failed trial isn't relaunched
    until the next launch. Every artifact of the phase -- its phase_metadata.json, time.pkl, manifest.log, the coord
    dirs, the stats trees -- lives under its dir. Returns 'complete' once every planned trial of the phase is complete,
    'incomplete' when the run finished but some trial failed for good (the campaign stops at this phase -- see
    run_campaign), 'replan' when the edited yaml switched the phase off or left an earlier phase with pending trials
    (run_campaign starts over from the screening phase), 'interrupted' on Ctrl-C / SIGTERM. Two endings don't return
    at all but exit the process with their own code (_halt; utils.stop): a requested stop -- between trials, or once
    the running trial has checkpointed and exited for it -- and a trial lost to a confirmed full disk.
    `render_proc` carries the one in-flight post-trial render across the phase boundary: in, a render handed over
    from outside this phase (an earlier campaign, or another phase of this one); out, whatever render is still
    running at exit. Every (re-)plan application first settles it (_reconcile_render: killed when the new plans
    prune its trial, a bounded wait when the refine plan is about to pick-copy its coord, untouched otherwise),
    and the phase deliberately does NOT drain it on the way out: a blocking wait parks the GPUs for the render's
    duration (~1.5 h on lepid), past the cluster's 1-hour 0%-utilization cancellation, so the caller overlaps it
    with the next phase/campaign's trials instead."""
    dpath_phase = _dpath_phase(campaign, phase)
    max_retries = cfg_snapshot["hardware"]["max_retries"]  # consecutive no-progress trial retries before giving up
    del_base_eval_cache = cfg_snapshot["train"]["operational"]["del_base_eval_cache"]  # null / 'campaign' / 'trial'
    # the eval groups every table/plot of the phase is rendered per -- off the FROZEN snapshot, the set
    # its trials actually scored, so a later reporting.yaml edit can't ask for a group never written
    groups = eval_groups(cfg_snapshot["reporting"])
    plans = None  # the plans applied: the earlier phases', then this one's (_plan_phases)
    trials: list[tuple] = []

    while True:
        if stop.stop_requested():  # opt-in (utils.stop): requested between trials -- none is running, none is launched
            _halt(stop.EXIT_STOPPED, "stop requested", render_proc)
        cfg, arms, coords = camp.read()
        plans_new = _plan_phases(campaign, phase, cfg, arms, coords)
        if plans_new is None:
            outcome = "replan"
            break
        if plans_new != plans:
            if plans is None:  # phase entry
                dpath_phase.mkdir(parents=True, exist_ok=True)
                with dir_lock(dpath_phase):  # the lock a trial's read-modify-write of it holds (ArtifactManager.update_campaign_time)
                    save_pickle({"last_updated": time.time(), "elapsed": 0.0}, dpath_phase / "time.pkl")
            # settle the in-flight render against the plans about to be applied: killed when they prune its
            # trial, a bounded wait when the refine plan is about to pick-copy its coord, untouched otherwise --
            # never an unconditional blocking drain (_reconcile_render)
            render_proc = _reconcile_render(render_proc, campaign, phase, plans_new)
            for earlier, plan_earlier in zip(_PHASES, plans_new[:-1]):
                _phase_metadata(campaign, camp.name, earlier, plan_earlier.seeds, plan_earlier.matrix, groups)
            plans = plans_new
            plan = plans[-1]
            _apply_plan(campaign, camp.name, phase, cfg_snapshot, plan)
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
                # flight itself (handed into a relaunch of its own campaign: main), still owed only until it ends
                if _render_owed(_dpath_trial(dpath_phase, *trial)) and not (
                        render_proc is not None and render_proc.poll() is None
                        and (render_proc.campaign, render_proc.phase, render_proc.trial) == (campaign, phase, trial)):
                    print(f"[{idx_trial}/{len(trials)}] RENDER (resumed): {'/'.join(trial[:3])}/{plan.seeds.index(trial[3]) + 1}")
                    if render_proc is not None and render_proc.poll() is None:
                        render_proc.wait()
                    render_proc = _spawn_render(campaign, phase, trial)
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
        # (TrainConfig.chkpt_stop) instead of running to sample_volume
        chkpt_stop = plan.chkpt_stops[(dataset, arm, coord)] if plan.chkpt_stops is not None else None

        # the coord dir (and with it the arm dir) is created here, at trial launch, not when the plan is
        # applied -- a planned arm/coord whose trials never start leaves no
        # artifacts/<campaign>/_phase/<phase>/_dataset/<dataset>/_arm/ entry
        _write_overrides(dpath_coord, arm_payloads[arm], coord_payloads[coord], cfg.baseline_overrides)

        cfg_dict = _build_trial_cfg_dict(cfg_snapshot, campaign, phase, arm, coord,
                                         {**cfg.baseline_overrides, **arm_payloads[arm], **coord_payloads[coord]},
                                         seed, dataset, plan.seeds.index(seed), idx_trial, n_trials_total, chkpt_stop=chkpt_stop)

        if dpath_trial.exists():
            print(f"[{idx_trial}/{n_trials_total}] RESUME: {trial_id}")
        else:
            print(f"[{idx_trial}/{n_trials_total}] {trial_id}")

        if del_base_eval_cache == "trial":
            _del_base_eval_cache()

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
                    f"\n[{idx_trial}/{n_trials_total}] INTERRUPTED — terminated trial process group; exiting campaign.",
                    flush=True,
                )
                if render_proc is not None and render_proc.poll() is None:
                    render_proc.terminate()
                _render_phase_tables(campaign, phase, groups)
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
        if not succeeded:
            continue

        # Render this trial's manifold viz off-process (CPU-only), overlapping the next trial's
        # training, but only when this trial actually produced manifold caches. Trials outside the
        # manifold_viz seed window have nothing to render, so skip the extra Python process entirely.
        # At most one render in flight: wait on the prior one only when a new render is about to
        # start.
        if _trial_has_manif_cache(dpath_trial):
            if render_proc is not None and render_proc.poll() is None:
                render_proc.wait()
            render_proc = _spawn_render(campaign, phase, (dataset, arm, coord, seed))

    if plans is None:  # handed back before a plan was ever applied: nothing of the phase was touched
        return outcome, render_proc

    _render_phase_tables(campaign, phase, groups)
    # the last trial's render is NOT drained here -- it rides out with the outcome so the caller overlaps it
    # with the next phase/campaign's trials (see the docstring; main drains it when the queue ends)

    if outcome == "replan":
        return outcome, render_proc
    n_failed = sum(not _check_trial_completion(_dpath_trial(dpath_phase, *trial)) for trial in trials)
    if n_failed:
        print(f"Campaign: '{campaign}' {phase} incomplete -- {n_failed} trial(s) failed (see its manifest.log); "
              f"the next phase is not started. Relaunch to resume them.", flush=True)
        return "incomplete", render_proc
    return "complete", render_proc

def run_campaign(campaign: str, name: str, render_proc: subprocess.Popen | None) -> tuple[bool, subprocess.Popen | None]:
    """Run, under artifacts/<campaign>/, the campaign config/campaigns/<name>.yaml defines: the screening phase -- every arm x
    coord on every dataset for n_trials_screen seeds, under _phase/screen/ -- then, unless n_trials_refine is null, the refine
    phase under _phase/refine/: each arm's refine pick per dataset -- its current screening best, replacing any earlier pick
    (_refine_picks) -- each pick's screening trials copied over (_copy_refine_picks) and topped up to
    n_trials_refine seeds, so the refine tree reads as if n_trials_refine trials had run for each pick -- then, with
    `trainval`, the trainval phase under _phase/trainval/: every pick again over the refine seeds, each run on the trainval
    partition and stopped at the pick's refine-selected checkpoint (_trainval_stops) with its weights saved there
    (train.py); no evals.
    The yaml is re-read before every trial and at every phase transition (_Camp), so it may be edited while the
    campaign runs, as between launches: arms, coords and datasets added or removed, seeds added (n_trials_screen /
    n_trials_refine raised), the refine and trainval phases switched on or off -- each phase re-plans between its trials
    (_run_phase). An addition that needs screening (or refine) trials while a later phase runs hands the campaign back
    to the screening phase, which runs them (completed trials are skipped) before the later phases resume. A phase
    whose trials don't all complete (a trial failed for good) ends the campaign there: the next phase is not started
    until a relaunch has resumed the failed trials. Returns (completed, render_proc): completed False when the run
    was interrupted (Ctrl-C / SIGTERM) -- the campaign queue stops on it -- True otherwise (the campaign is over,
    complete or not); render_proc the last trial's still-running render (if any), carried in/out so it overlaps
    the next campaign's trials instead of idling the GPUs (_run_phase; main drains it when the queue ends)."""
    # Validate the planned matrix before any side effects: every arm / coord name must be unique, and
    # no override key may be claimed by both an arm and a coord.
    cfg = _load_campaign_config(name)
    _expand_matrix(cfg.ablation_arms, cfg.hpo_coords, baseline_overrides=cfg.baseline_overrides)

    _enable_child_subreaper()
    # Route SIGTERM (e.g. `kill`, SLURM scancel) through the same path as Ctrl-C
    # so the trial's subtree is torn down before the campaign exits.
    signal.signal(signal.SIGTERM, _raise_interrupt)

    # campaign-level fires once, when the campaign is first created -- a relaunch (resume/extension)
    # is not a new beginning, so the cache the campaign's own trials built survives it
    first_launch = not (_dpath_phase(campaign, "screen") / "phase_metadata.json").exists()
    _campaign_metadata(campaign, "campaign_runner")
    cfg_snapshot = _load_or_create_campaign_config(campaign)
    if first_launch and cfg_snapshot["train"]["operational"]["del_base_eval_cache"] == "campaign":
        _del_base_eval_cache()

    camp = _Camp(campaign, name, cfg_snapshot)
    done: set[tuple] = set()  # the (phase, dataset, arm, coord, seed) trials this run has dealt with (_run_phase)
    while True:  # a later phase hands back ('replan') when a live edit gave an earlier phase trials to run, or switched it off
        outcome, render_proc = _run_phase(campaign, "screen", cfg_snapshot, camp, done, render_proc)
        if outcome != "complete":
            return outcome != "interrupted", render_proc
        cfg, _, _ = camp.read()
        if cfg.n_trials_refine is None:
            return True, render_proc
        # the render rides into the refine phase, whose plan application settles it (_reconcile_render):
        # killed if the reconciled screen plan prunes its trial, a bounded wait if its coord is a pick about
        # to be copied (_copy_refine_picks), untouched otherwise
        outcome, render_proc = _run_phase(campaign, "refine", cfg_snapshot, camp, done, render_proc)
        if outcome == "replan":
            continue
        if outcome != "complete":
            return outcome != "interrupted", render_proc
        cfg, _, _ = camp.read()
        if not cfg.trainval:
            return True, render_proc
        # trainval: the refine matrix once more, on the trainval partition -- one run per refine seed, each stopped at the
        # pick's refine-selected checkpoint. The LR schedule keeps its full n_epochs horizon (warmup a fraction of it,
        # cosine over all of it), so checkpoint k sees the LR it saw in train; only the epochs are longer.
        # the render rides into the trainval phase; _reconcile_render settles it at plan application (the
        # trainval entry copies nothing, so only a prune of the render's trial can touch it)
        outcome, render_proc = _run_phase(campaign, "trainval", cfg_snapshot, camp, done, render_proc)
        if outcome == "replan":
            continue
        return outcome != "interrupted", render_proc


def _load_campaign_config(name: str) -> CampaignConfig:
    fpath = paths["config"] / "campaigns" / f"{name}.yaml"
    if not fpath.exists():
        avail = ", ".join(sorted(p.stem for p in (paths["config"] / "campaigns").glob("*.yaml")))
        raise SystemExit(f"Campaign config not found: {fpath}\nAvailable campaigns: {avail}")
    with open(fpath) as f:
        return CampaignConfig(**yaml.safe_load(f))

def _resolve_campaign(name: str) -> str:
    """The artifacts dir the campaign config/campaigns/<name>.yaml runs under: `<name>-<suffix>` (`<name>` with
    suffix null). A launch under an existing name always resumes/extends that campaign. Resolved once, at the
    queue entry's launch (main) -- a later edit of `suffix` doesn't rename a running campaign, and the queue's
    relaunches of the campaign resume this same dir."""
    cfg = _load_campaign_config(name)
    return f"{name}-{cfg.suffix}" if cfg.suffix is not None else name

class _Run(NamedTuple):
    """One queue entry's campaign, as launched: `spec` the entry (camp.<name>), `campaign` the artifacts dir it
    resolved to (_resolve_campaign), `name` that of its yaml, config/campaigns/<name>.yaml."""
    spec: str
    campaign: str
    name: str

def _plan_changed(run: _Run) -> bool:
    """Whether the campaign's yaml, as it reads now, plans some phase differently from the plan that phase's
    phase_metadata.json records -- an arm, coord, dataset or seed added or removed since the campaign last ran, or a
    phase switched on (no record yet) -- over the phases the campaign can reach: a phase switched off, or an earlier
    phase left incomplete (a trial failed for good), ends the walk (_plan_phases), so a campaign stuck at a failure
    isn't relaunched for a phase it can't reach. The yaml is read as at a launch (_Camp.read: expanded, validated);
    one that doesn't read -- mid-edit -- is reported and counts as unchanged."""
    try:
        cfg, arms, coords = _Camp(run.campaign, run.name, _load_or_create_campaign_config(run.campaign)).read()
    except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
        print(f"campaign_queue: '{run.spec}' config invalid -- not relaunched until it is fixed: {e}", flush=True)
        return False
    for phase in _PHASES:
        plans = _plan_phases(run.campaign, phase, cfg, arms, coords)
        if plans is None:
            return False
        fpath_meta = _dpath_phase(run.campaign, phase) / "phase_metadata.json"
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

def _validate_queue_entry(spec: str) -> None:
    """Shallow fail-fast check of one queue entry: the camp. prefix and a loadable, valid config yaml (CampaignConfig)."""
    kind, _, name = spec.partition(".")
    if kind != "camp":
        raise SystemExit(f"Invalid campaign_queue.yaml entry '{spec}': entries take the form camp.<name>.")
    _load_campaign_config(name)

def _next_queue_entry(executed: list[str]) -> str | None:
    """Re-read campaign_queue.yaml and return the first entry not yet run this session, or None when
    the queue is drained. Each executed entry consumes one matching occurrence from the list, so
    entries may be added at any position while a campaign runs (and a duplicated name queues a
    second run). Every pending entry is validated on each call: the one about to run hard-fails,
    later ones only warn -- the file is re-read anyway, so a bad late addition can be fixed in
    place before it is reached."""
    pending = _load_queue()
    for spec in executed:
        if spec in pending:
            pending.remove(spec)  # first occurrence
    for spec in pending[1:]:
        try:
            _validate_queue_entry(spec)
        except (SystemExit, yaml.YAMLError, TypeError, ValueError) as e:
            print(f"campaign_queue: pending entry '{spec}' is invalid -- fix before it is reached: {e}", flush=True)
    if not pending:
        return None
    _validate_queue_entry(pending[0])
    return pending[0]

@stop.exit_protocol()  # a full disk under the runner's own writes leaves as the storage marker + exit code too
def main() -> None:
    if sys.argv[1:]:
        raise SystemExit("Usage: python -m campaign_runner (no arguments; campaigns are queued in config/campaign_queue.yaml)")
    if stop.stop_enabled():  # opt-in checkpoint-and-stop (utils.stop; README): SIGUSR1, or the stop file itself, requests it
        if not Path(os.environ[stop.ENV_STOP_FILE]).parent.is_dir():  # found out now, not when a request can't be passed on
            raise SystemExit(f"{stop.ENV_STOP_FILE}={os.environ[stop.ENV_STOP_FILE]}: its directory does not exist.")
        stop.install_stop_handler()
    time_start = time.time()
    runs: list[_Run] = []
    render_proc: subprocess.Popen | None = None  # the one in-flight post-trial render, carried campaign to campaign
    while True:
        # a campaign already run whose yaml has since changed its plan is relaunched -- the earliest such first --
        # before the queue's next entry is launched
        run = next((r for r in runs if _plan_changed(r)), None)
        if run is None:
            spec = _next_queue_entry([r.spec for r in runs])
            if spec is None:
                break
            print(f"campaign_queue: launching '{spec}'", flush=True)
            _, _, name = spec.partition(".")
            run = _Run(spec, _resolve_campaign(name), name)
            runs.append(run)
        else:
            print(f"campaign_queue: relaunching '{run.spec}' -- its plan changed since it ran", flush=True)
        try:
            # the carried render rides in untouched when it is another campaign's (no plan here reaches its
            # tree); a relaunch of its OWN campaign (plan changed, or a duplicated queue entry) settles it at
            # the phase's plan application (_reconcile_render): killed if the new plan prunes its trial.
            completed, render_proc = run_campaign(run.campaign, run.name, render_proc)
        except KeyboardInterrupt:
            completed = False
        if not completed:
            if render_proc is not None and render_proc.poll() is None:
                render_proc.terminate()
            print(f"campaign_queue: '{run.spec}' interrupted -- exiting queue", flush=True)
            return
    # nothing is left for the GPUs; drain the last campaign's render -- exiting would kill it mid-write. An
    # idle-GPU cancellation landing during this wait costs only this render (the next launch redoes it:
    # _mark_trial_complete's render_owed); every campaign is already complete.
    if render_proc is not None:
        try:
            render_proc.wait()
        except KeyboardInterrupt:
            render_proc.terminate()
    print(f"campaign_queue: drained -- {len(runs)} campaign(s) run", flush=True)
    print(f"campaign_queue: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
    print(f"campaign_queue: total time {timedelta(seconds=int(time.time() - time_start))}\n", flush=True)


if __name__ == "__main__":
    main()
