"""
torchrun --standalone --nproc-per-node=auto -m test CAMP

Test-partition evaluation of a campaign's trainval models -- its studies' final scores: every study of the campaign
with a trainval phase on disk (artifacts/CAMP/_study/STUDY/_phase/trainval/) is tested, in name order, the others
skipped; errors when none has one. Each study is planned and validated before any GPU work, so a problem in a later
one fails the run at kickoff. Per study, every model
saved there (the phase's matrix x seeds, each trial's model.pt) is rebuilt from its study's frozen
config snapshot + its coord's recorded overrides, its weights loaded, and evaluated once on the split's
TEST partitions (test_id/test_ood, EvaluationPipeline with eval_pt="test"; n-shot buckets from the
split's "trainval/test" view -- test_id classes by their trainval shot counts). Per-trial scores land as
artifacts/CAMP/_study/STUDY/_phase/test/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX/eval/sel/{scores,secondary/scores_REGIME}.json
(the regime's scores subtree; the tables' Chkpt column reads the coord's config.json copy); trials whose score files are all
present are skipped, so a relaunch resumes (and a fully-scored study just re-renders the tables).
Every trial also gets the test partitions' manifold viz (no seed window here, unlike train.py's gate): PCA + the
sharded t-SNE in the eval loop (collective), cached with the raw embeddings under the trial's eval/sel/viz/cache/,
then -- once every study's evals are done, on rank 0 -- the UMAP fits and the stills under eval/sel/viz/
(tools.regen_manifold_viz.render_test_trial; a relaunch renders whichever trials still lack stills). The run ends with the test workbooks, one per eval regime at artifacts/CAMP/_study/STUDY/_phase/test/
phase_summary/arms/CAMP_STUDY_test-arms.xlsx (+ secondary/CAMP_STUDY_test-arms_REGIME.xlsx), plus per-dataset score tables at
_dataset/DATASET/dataset_summary/performance/{scores,secondary/scores_REGIME}.png
(report.update_test_stats), styled per the live config/render/stats.yaml, and each arm's
_dataset/DATASET/_arm/ARM/arm_summary/best_coord/TRIAL_IDX/eval/sel/ mirror of its trials' score files + stills
(report.update_test_best_coord).
"""

import shutil
import sys
import time
from datetime import datetime, timedelta

import torch
import torch.distributed as dist

from campaign_runner import _build_trial_cfg_dict
from tools.regen_manifold_viz import render_test_trial
from utils.config import eval_regimes, get_config_stats, get_config_train, regime_path, load_snapshot
from utils.data import stage_img_cache
from utils.ddp import setup_ddp, cleanup_ddp, rank0
from utils.eval import EvaluationPipeline
from utils.hardware import apply_backend_flags
from utils.manifold_viz import compute_projections
from utils.report import update_test_best_coord, update_test_stats
from utils.train import ArtifactManager, dpath_viz_cache, format_scores, viz_plot_dirs
from utils.utils import load_json, save_json, TZ_CENTRAL
from utils.paths import paths
from utils.text import get_text_template

import pdb


def _dpath_study(camp_name, study_name):
    return paths["artifacts"] / camp_name / "_study" / study_name

def _dpath_coord(dpath_phase, dataset, arm, coord):
    return dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord

def _plan(camp_name, study_name):
    """(cfg_snapshot, metadata, combos): the study's frozen config snapshot, its trainval phase's
    phase_metadata.json, and its planned (dataset, arm, coord) combos in study order. Raises
    when the study has no trainval phase on disk -- there are then no models to test."""
    dpath_trainval = _dpath_study(camp_name, study_name) / "_phase" / "trainval"
    if not dpath_trainval.exists():
        raise FileNotFoundError(
            f"{dpath_trainval} does not exist -- test evaluates the trainval phase's saved models; run the "
            f"study through its trainval phase first (study config trainval: true)."
        )
    cfg_snapshot = load_snapshot(_dpath_study(camp_name, study_name) / "study_baseline_config.json")
    metadata = load_json(dpath_trainval / "phase_metadata.json")
    combos = [(dataset, arm, coord)
              for dataset, arms in metadata["matrix"].items()
              for arm, coords in arms.items()
              for coord in coords]
    return cfg_snapshot, metadata, combos

def _pending(dpath_test, combos, seeds, regimes):
    """{(dataset, arm, coord): [seeds]} of the trials still to score: those whose test score files
    (_trial/TRIAL_IDX/eval/sel/ scores.json + secondary/scores_REGIME.json, every eval regime the study has in play) aren't all on disk. Computed
    once up front, before anything is written, so every rank derives the identical eval sequence
    (evaluate() is collective)."""
    pending = {}
    for dataset, arm, coord in combos:
        for seed in seeds:
            dpath_scores = _dpath_coord(dpath_test, dataset, arm, coord) / "_trial" / str(seeds.index(seed) + 1) / "eval" / "sel"
            if not all(regime_path(dpath_scores, regime_key, "scores", ".json").exists() for regime_key in regimes):
                pending.setdefault((dataset, arm, coord), []).append(seed)
    return pending

@rank0
def _seed_test_tree(dpath_test, dpath_trainval, metadata, combos):
    """Make the test tree self-contained for table and viz rendering: phase_metadata.json (the trainval
    phase's planned matrix, which update_test_stats keys its rows off, plus its seeds) plus every
    planned coord's config.json + overrides.json copied over from the trainval tree (the overrides bands read
    them). Refreshed each run, so a matrix grown by a study relaunch carries over."""
    dpath_test.mkdir(parents=True, exist_ok=True)
    save_json({key: metadata[key] for key in ("seeds", "matrix")},
              dpath_test / "phase_metadata.json")
    for dataset, arm, coord in combos:
        dpath_dst = _dpath_coord(dpath_test, dataset, arm, coord)
        dpath_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "overrides.json"):
            shutil.copyfile(_dpath_coord(dpath_trainval, dataset, arm, coord) / fname, dpath_dst / fname)

@rank0
def _save_test_scores(dpath_scores, eval_metrics):
    """The trial's test score files under its eval/sel/, one per eval regime (scores.json for native, secondary/scores_REGIME.json
    for the rest): the regime's scores subtree, the shape report._collect_test_scores reads. All regimes are
    written together, so any one file's presence marks the trial scored."""
    formatted = format_scores(eval_metrics["scores"])
    for regime_key, scores_regime in formatted.items():
        fpath = regime_path(dpath_scores, regime_key, "scores", ".json")
        fpath.parent.mkdir(parents=True, exist_ok=True)
        save_json(scores_regime, fpath)

@rank0
def _render_manifold_viz(dpath_test, combos, seeds, cfg_manifold_viz):
    """The UMAP fits + stills of every trial (every one scored by now, its eval/sel/viz/cache/ on disk) not yet
    rendered (no stills under its eval/sel/viz/): CPU work, run once every study's evals are done rather than after each, so
    no rank waits in a collective while rank 0 draws. A trial's render also rebuilds its arm's best_coord/ mirror."""
    for dataset, arm, coord in combos:
        for trial_num in range(1, len(seeds) + 1):
            dpath_trial = _dpath_coord(dpath_test, dataset, arm, coord) / "_trial" / str(trial_num)
            if not viz_plot_dirs(dpath_trial / "eval" / "sel"):
                print(f"manifold viz: {dataset}/{arm}/{coord}/{trial_num}", flush=True)
                render_test_trial(dpath_trial, cfg_manifold_viz)

def _study_names(camp_name):
    """The campaign's studies to test: those with a trainval phase on disk
    (artifacts/CAMP/_study/STUDY/_phase/trainval/), in name order. Raises when there is none -- there are then no
    models to test."""
    dpath_studies = paths["artifacts"] / camp_name / "_study"
    study_names = sorted(p.name for p in dpath_studies.glob("*") if (p / "_phase" / "trainval").exists())
    if not study_names:
        raise FileNotFoundError(
            f"no study under {dpath_studies} has a trainval phase -- test evaluates the trainval phases' saved models; "
            f"run a study of the campaign through its trainval phase first (study config trainval: true)."
        )
    return study_names

def _prepare(camp_name, study_name):
    """Everything a study's test run is decided on, before any GPU work -- so a problem in any study of the campaign
    fails the run at kickoff, and every rank derives the identical eval sequence (nothing has been written yet): its
    plan (_plan), the trials still to score (_pending), each one's trainval model on disk, and every pending combo's
    effective config. Returns what _test_study runs on."""
    dpath_trainval = _dpath_study(camp_name, study_name) / "_phase" / "trainval"
    dpath_test = _dpath_study(camp_name, study_name) / "_phase" / "test"

    cfg_snapshot, metadata, combos = _plan(camp_name, study_name)
    seeds = metadata["seeds"]
    regimes = eval_regimes(cfg_snapshot["reporting"])  # the eval regimes the study has in play (frozen)
    pending = _pending(dpath_test, combos, seeds, regimes)

    # fail fast, before any GPU work: every still-unscored trial needs its trainval model on disk -- a
    # missing one means the trainval phase is incomplete (relaunch the study to finish it)
    missing = [f"{dataset}/{arm}/{coord}/{seed}"
               for (dataset, arm, coord), combo_seeds in pending.items()
               for seed in combo_seeds
               if not (_dpath_coord(dpath_trainval, dataset, arm, coord) / "_trial" / str(seeds.index(seed) + 1) / "model.pt").exists()]
    if missing:
        raise FileNotFoundError(
            f"no trainval model.pt for {len(missing)} trial(s) of study '{camp_name}/{study_name}': {missing} -- "
            f"the trainval phase is incomplete; relaunch the study to finish it before testing."
        )

    # every pending combo's effective config, built now so a bad one errors at kickoff (mirrors
    # _run_phase's fail-fast validation); the combo's first pending seed stands in for cfg.seed,
    # which nothing on the eval path reads
    cfgs = {}
    for (dataset, arm, coord), combo_seeds in pending.items():
        dpath_coord_tv = _dpath_coord(dpath_trainval, dataset, arm, coord)
        overrides = load_json(dpath_coord_tv / "overrides.json")
        chkpt_stop = load_json(dpath_coord_tv / "config.json")["chkpt-stop"]
        cfg_dict = _build_trial_cfg_dict(
            cfg_snapshot, camp_name, study_name, "trainval", arm, coord,
            {**overrides["arm"], **overrides["coord"]},
            combo_seeds[0], dataset, seeds.index(combo_seeds[0]),
            chkpt_stop=chkpt_stop,
        )
        cfgs[(dataset, arm, coord)] = get_config_train(cfg_dict=cfg_dict)
    return dpath_trainval, dpath_test, cfg_snapshot, metadata, combos, seeds, regimes, pending, cfgs

def _test_study(camp_name, study_name, prepared, device):
    """Score one study's pending trainval models on the test partitions (module docstring; COLLECTIVE -- every rank
    enters): `prepared` is the study's _prepare."""
    from models import VLMWrapper  # local: models pulls open_clip/transformers, too heavy for module import
    from utils.loss import configure_phylo_targs  # local: utils.loss pulls torch/biopython (same reason)

    dpath_trainval, dpath_test, cfg_snapshot, metadata, combos, seeds, regimes, pending, cfgs = prepared
    _seed_test_tree(dpath_test, dpath_trainval, metadata, combos)

    n_evals = sum(len(combo_seeds) for combo_seeds in pending.values())
    n_scored = len(combos) * len(seeds) - n_evals
    if dist.get_rank() == 0:
        print(f"Study: '{camp_name}/{study_name}' test ({n_evals} evals" + (f"; {n_scored} already scored)" if n_scored else ")"),
              flush=True)

    # node-local image-cache staging (single node under --standalone); flock-guarded, so every rank
    # calls it -- the first stages while the rest block, then take the fast path
    for dataset in sorted({dataset for (dataset, _, _), cfg in cfgs.items() if cfg.use_img_cache}):
        stage_img_cache(dataset)

    idx_eval = 0
    for combo in combos:
        if combo not in pending:
            continue
        dataset, arm, coord = combo
        cfg = cfgs[combo]
        cfg.device = device
        apply_backend_flags(cfg.hw)
        # the wrapper resolves a pos-prevalence bias init at build (overwritten by the checkpoint below),
        # which under a phylo target needs the run's phylo-target params set, as in train.py
        configure_phylo_targs(cfg.split["split"], cfg.split["train-pt"], cfg.general["batch-size"],
                              cfg.ht["kernel"], cfg.ht["exp"]["beta"], cfg.ht["shuffle"], cfg.seed)
        modelw = VLMWrapper.build(cfg, verbose=(dist.get_rank() == 0))
        text_template_eval = get_text_template(cfg.general["text-template"]["eval"], dataset=dataset)
        eval_pipe = EvaluationPipeline(cfg, text_template_eval, modelw.img_pp_inf, eval_pt="test")
        for seed in pending[combo]:
            idx_eval += 1
            trial_num = seeds.index(seed) + 1
            dpath_trial_tv = _dpath_coord(dpath_trainval, dataset, arm, coord) / "_trial" / str(trial_num)
            state = torch.load(dpath_trial_tv / "model.pt", map_location="cpu", weights_only=True)
            modelw._unwrapped_model.load_state_dict(state)
            # manifold viz for every trial (no seed window, unlike train.py's gate): PCA + the sharded t-SNE here
            # (COLLECTIVE -- every rank enters), cached with the raw embeddings under the trial's eval/sel/viz/cache/;
            # the UMAP fits + stills follow once every eval is done (_render_manifold_viz)
            eval_metrics, time_eval, eval_bundles, _ = eval_pipe.evaluate(modelw, loss_flag=False, collect_eval_bundles=True)
            dpath_sel = _dpath_coord(dpath_test, dataset, arm, coord) / "_trial" / str(trial_num) / "eval" / "sel"
            torch.cuda.empty_cache()  # return the eval's reserved-but-unallocated pool before the t-SNE's transient buffers allocate
            compute_projections(eval_bundles["id"], eval_bundles["ood"], dpath_viz_cache(dpath_sel), cfg.manifold_viz,
                                1 << cfg.hw.eval["tsne-chunk-log2"])
            _save_test_scores(dpath_sel, eval_metrics)  # last: a scored trial's viz cache is complete
            if dist.get_rank() == 0:
                score = float(eval_metrics["scores"]["native"]["comp"]["map"]["global"])
                print(f"[{idx_eval}/{n_evals}] {dataset}/{arm}/{coord}/{seed} (chkpt {cfg.chkpt_stop}): "
                      f"native comp mAP {score:.4f} ({time_eval:.0f}s)", flush=True)

@rank0
def _render_study(prepared):
    """Render one scored study's test tree (module docstring) -- its tables and workbooks, its trials' manifold viz,
    its arms' best_coord/ mirrors: `prepared` is the study's _prepare. Rank 0 alone and long (the UMAP fits + stills),
    so main runs it once every study's evals are done: a rank left waiting in the next study's collective eval
    while rank 0 draws would be aborted by the process group's timeout."""
    _, dpath_test, cfg_snapshot, metadata, combos, seeds, regimes, _, _ = prepared
    ArtifactManager.dpath_phase = dpath_test
    update_test_stats(regimes, get_config_stats())
    # the viz render reads the study's frozen manifold_viz.yaml, as the study's render worker does
    # (tools.regen_manifold_viz's snapshot mode)
    _render_manifold_viz(dpath_test, combos, seeds, cfg_snapshot["manifold_viz"])
    for dataset, arms in metadata["matrix"].items():
        for arm in arms:
            update_test_best_coord(dataset, arm)

def main():
    time_start = time.time()
    if len(sys.argv) != 2:
        raise SystemExit("usage: torchrun --standalone --nproc-per-node=auto -m test CAMP")
    camp_name = sys.argv[1].strip("/")
    prepared = {study_name: _prepare(camp_name, study_name) for study_name in _study_names(camp_name)}

    rank, device = setup_ddp()
    for study_name in prepared:
        _test_study(camp_name, study_name, prepared[study_name], device)
    dist.barrier()  # every trial's score files + viz caches on disk before rank 0 renders
    for study_name in prepared:
        _render_study(prepared[study_name])
    cleanup_ddp()
    if rank == 0:
        print(f"test: {datetime.now(TZ_CENTRAL).strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
        print(f"test: total time {timedelta(seconds=int(time.time() - time_start))}\n", flush=True)


if __name__ == "__main__":
    main()
