"""
Re-render a campaign's (or one trial's) manifold-viz plots from cached projections -- no train/eval rerun.
Reads each eval's projections.npz under <trial_dir>/eval/all/ and regenerates the plots using the
CURRENT config/harness/manifold_viz.yaml (so edits to colors/bg-color/gif.frame-dur/orient.ema-tau,
to the plot-2panel/plot-7panel/plot-6panel group toggles and to the stills gate (all/marked: which evals get
per-eval stills) take effect; the cached PCA/t-SNE/UMAP coords are reused, so tsne.* / umap.* cannot change
here -- a refit needs the raw embeddings (embs.npz), gone under store-cache: false, plus deleting the coords).

This is also where UMAP is FIT (from each eval's cached embs.npz) on the first pass, since it has no
sharded GPU implementation and this process is CPU-only; PCA and t-SNE are computed in the training
loop. The fits are skipped once their coords are cached.

And it is where `manifold-viz.store-cache: false` takes effect: a FULL render's last step deletes each
eval's embs.npz (a partial render -- evo_only/no_evo -- leaves them for the half it skipped). The fitted
projections stay, so such a trial can still be RE-RENDERED here -- only refit is off the table.

A test trial (test.py's, under _phase/test/) has one eval, its eval/sel/, cached under eval/sel/viz/cache/: its UMAP
is fit and its stills drawn there (render_test_trial) -- no evolving GIFs and no pooled frame, a single eval having
no sequence -- and the arm's test best_coord/ mirror, which copies the stills, is rebuilt. test.py runs this itself at
the end of a run for the trials it scored; re-running it by hand re-renders under edited render settings.

python -m tools.regen_manifold_viz CAMP
python -m tools.regen_manifold_viz CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX [evo_only|no_evo] [snapshot]

CAMP        e.g. dev -- re-render every trial of every launched study of the campaign (artifacts/CAMP/_study/STUDY/, in
            name order), phase by phase (screen/, and refine/ and test/ when
            they exist) from each phase's phase_metadata.json matrix x seeds; trials that never ran (or, in test/,
            aren't scored yet) are skipped
CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX  e.g.
            dev/_study/dev40/_phase/screen/_dataset/cub/_arm/mp/_coord/LR--1e-5/_trial/1 -- one trial (its path under
            artifacts/). This is the form the study render worker spawns per completed trial.
evo_only    re-render only the cross-eval evolving GIFs (per-eval plots left as-is; test trials, which have none, skipped)
no_evo      render only the per-eval plots, skip the cross-eval evolving GIFs
snapshot    use each study's frozen config snapshot (artifacts/CAMP/_study/STUDY/study_baseline_config.json),
            reading its manifold_viz field, instead of the live config/harness/manifold_viz.yaml --
            used by the study render worker. Omit it to pick up edits to config/harness/manifold_viz.yaml, which is the
            point of re-rendering by hand.
"""

from pathlib import Path
import sys

from utils.config import load_manifold_viz_config_dict, load_snapshot
from utils.manifold_viz import (compute_umap_eval, compute_umap_projections, compute_umap_pooled, render_eval,
                             render_evolution, render_test_eval, VizContext, _eval_marks, _ordered_eval_dirs)
from utils.report import coord_complete, update_best_coord, update_test_best_coord
from utils.train import ArtifactManager, arm_lock, copy_viz, dpath_eval_seq, dpath_viz_cache, dpath_viz_dyn, dpath_viz_plots
from utils.utils import load_json, update_json
from utils.paths import paths


def _viz_context(dpath_trial):
    # dataset/split from the trial metadata, arm/coord from the path
    # (CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX).
    # Training manifold viz is only produced for eval-enabled trials (train_pt="train").
    meta = load_json(dpath_trial / "trial_metadata.json")
    return VizContext(
        arm=dpath_trial.parents[3].name,
        coord=dpath_trial.parents[1].name,
        dataset=meta["dataset"],
        split=meta["split"],
        eval_pt="val",
    )

def trial_viz_cached(dpath_trial):
    """Whether a test trial ran: test.py caches every trial's projections under eval/sel/viz/cache/ (before its score
    files, so a scored trial's cache is complete). The projections outlive a store-cache: false render (only the
    embeddings are dropped), so a rendered trial stays re-renderable here; only one that never ran is skipped."""
    return (dpath_viz_cache(dpath_trial / "eval" / "sel") / "projections.npz").exists()

def render_test_trial(dpath_trial, cfg_manifold_viz=None):
    """A test trial (CAMP/_study/STUDY/_phase/test/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX): fit the UMAP
    of its one eval (eval/sel/, from its cached embs.npz -- idempotent, as render_trial's fits) and draw its stills
    under eval/sel/viz/vanilla/, titled by the trainval checkpoint the model was saved at (the coord's chkpt_stop).
    No evolving GIFs or pooled frame: a single eval has no sequence. The arm's test best_coord/ mirror copies the
    stills, so it is rebuilt after."""
    if cfg_manifold_viz is None:
        cfg_manifold_viz = load_manifold_viz_config_dict()
    dpath_eval = dpath_trial / "eval" / "sel"
    dpath_phase = dpath_trial.parents[7]
    # the split from the study's frozen config snapshot: the coord's config.json copy prunes split.split (an inert
    # param there, train.ArtifactManager.save_metadata_coord), and its chkpt_stop names the eval in the titles
    split = load_snapshot(dpath_phase.parents[1] / "study_baseline_config.json")["train"]["split"]["split"]  # STUDY/_phase/PHASE
    chkpt_stop = load_json(dpath_trial.parents[1] / "config.json")["chkpt-stop"]
    viz_context = VizContext(
        arm=dpath_trial.parents[3].name,
        coord=dpath_trial.parents[1].name,
        dataset=dpath_trial.parents[5].name,
        split=split,
        eval_pt="test",
    )
    compute_umap_eval(dpath_eval, cfg_manifold_viz["umap"])
    render_test_eval(dpath_eval, cfg_manifold_viz, viz_context, f"Chkpt {chkpt_stop}")
    ArtifactManager.dpath_phase = dpath_phase
    update_test_best_coord(dpath_trial.parents[5].name, dpath_trial.parents[3].name)

    # delete-after-use, as in render_trial: the UMAP is fit, so the lone eval's raw embeddings have no
    # consumer left (a test trial has no partial-render modes); the projections stay re-renderable
    fpath_embs = dpath_viz_cache(dpath_eval) / "embs.npz"
    if not cfg_manifold_viz["store-cache"] and fpath_embs.exists():
        fpath_embs.unlink()

def render_trial(dpath_trial, evo_only=False, skip_evo=False, cfg_manifold_viz=None):
    dpath_evals = dpath_eval_seq(dpath_trial)
    if cfg_manifold_viz is None:
        cfg_manifold_viz = load_manifold_viz_config_dict()
    viz_context = _viz_context(dpath_trial)
    # (CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX)
    ArtifactManager.dpath_phase = dpath_trial.parents[7]
    # the titles mark the trial's own-best eval at the chkpt recorded now (None until the coord has selected: a hand
    # render mid-trial) and its selected eval only once the coord's pick is final (every planned trial complete) --
    # the pick moves as trials land, and a mark baked earlier would go stale; the earlier trials pick the mark up on a
    # re-render (the study sweep)
    chkpt = load_json(dpath_trial / "trial_metadata.json")["chkpt"]
    if not coord_complete(dpath_trial.parents[5].name, dpath_trial.parents[3].name, dpath_trial.parents[1].name):
        chkpt = {**chkpt, "sel": None}

    # UMAP is fit here, on CPU, rather than in the training loop: it has no sharded GPU implementation,
    # and this process is CUDA-free (detached, when the render worker spawns it). Idempotent, so a
    # re-render reuses the cached layouts instead of refitting.
    compute_umap_projections(dpath_evals, cfg_manifold_viz)
    if cfg_manifold_viz["pooled"]["enabled"]:
        compute_umap_pooled(dpath_evals, cfg_manifold_viz)

    # stills: marked draws only the marked evals (base / the trial's own best / the coord's selected once final --
    # _eval_marks); a pick that later lands on an unmarked eval is drawn on demand (report.update_chkpt_selection).
    # The evolving GIFs below sweep every eval regardless -- they render their own frames from the caches.
    stills_all = cfg_manifold_viz["stills"] == "all"
    if not evo_only:
        for d in _ordered_eval_dirs(dpath_evals):
            if stills_all or _eval_marks(d.name, chkpt):
                render_eval(dpath_evals, d.name, cfg_manifold_viz, viz_context, chkpt)
    if not skip_evo:
        render_evolution(dpath_evals, dpath_viz_dyn(dpath_trial, pooled=False), cfg_manifold_viz, viz_context, chkpt)

    # pooled shared-frame plots: one t-SNE/PCA fit over all thresholds pooled, each threshold rendered as
    # a masked subset of the single layout (no orientation), under viz/pooled/ (GIFs: viz_dyn/pooled/). Present only when the
    # end-of-trial pooled compute wrote projections_pooled.npz (manifold-viz.pooled.enabled).
    if cfg_manifold_viz["pooled"]["enabled"]:
        if not evo_only:
            for d in _ordered_eval_dirs(dpath_evals, "projections_pooled.npz"):
                if stills_all or _eval_marks(d.name, chkpt):
                    render_eval(dpath_evals, d.name, cfg_manifold_viz, viz_context, chkpt, orient=False, fname="projections_pooled.npz")
        if not skip_evo:
            render_evolution(dpath_evals, dpath_viz_dyn(dpath_trial, pooled=True), cfg_manifold_viz, viz_context, chkpt, orient=False, fname="projections_pooled.npz")

    # the trial's selected / own-best evals carry copies of their eval's viz/ stills (eval/{sel,best}/viz/); the
    # selection is written at trial end, before this (detached) render has drawn them, so they're re-copied here, at
    # the evals trial_metadata.json's chkpt records (None until the coord has selected: a hand render mid-trial) --
    # report.update_chkpt_selection re-copies them whenever a later trial of the coord moves the selection. Under the
    # arm's lock, which that reselection (in the next trial's process, overlapping this render) also holds, so the
    # chkpt read here is never one it is midway through moving
    # (PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX)
    dpath_arm = dpath_trial.parents[3]
    with arm_lock(dpath_arm):
        chkpt = load_json(dpath_trial / "trial_metadata.json")["chkpt"]
        for name in ("sel", "best"):
            if chkpt[name] is not None:
                copy_viz(dpath_evals / str(chkpt[name]), dpath_trial / "eval" / name)
    # the arm's best_coord/ mirror copies those eval/{sel,best}/ dirs, and the trial end's rebuild of it predates
    # the stills: rebuilt now (a no-op unless the arm is complete)
    update_best_coord(dpath_trial.parents[5].name, dpath_arm.name)

    # delete-after-use: this render's UMAP fits are the raw embeddings' last consumer, so a study that
    # doesn't keep them (store_cache false) drops each eval's embs.npz here -- only after a FULL render, since
    # a partial one (evo_only / no_evo) still needs them for the half it skipped. The fitted projections
    # (+ orientation refs) stay, so any eval's stills can still be re-rendered (a moved selection's on-demand
    # draw, a hand regen) -- only refits under new tsne.*/umap.* params are off the table.
    if not (evo_only or skip_evo) and not cfg_manifold_viz["store-cache"]:
        for d in dpath_evals.iterdir():
            fpath_embs = dpath_viz_cache(d) / "embs.npz"
            if fpath_embs.exists():
                fpath_embs.unlink()

    # a FULL render is this trial's post-trial render done: no runner owes it one any more (a runner whose render
    # was cut off before this line redoes it at its next launch -- campaign_runner._mark_trial_complete)
    if not (evo_only or skip_evo):
        with update_json(dpath_trial / "trial_metadata.json") as metadata_trial:
            metadata_trial["render_owed"] = False

def render_study(camp_name, study_name, evo_only=False, skip_evo=False, cfg_manifold_viz=None):
    """Re-render every trial in a study, sweeping each phase's planned matrix from its phase_metadata.json
    the way the other regen_* tools do. Trials that never ran (or never reached an eval) have no
    trial_metadata.json and are skipped rather than erroring, so this works on a partially-run study. The test
    tree's trials (render_test_trial) are swept the same way, those not scored yet (no cache) skipped -- and all of
    them under evo_only, having no evolving GIFs."""
    for phase in ("screen", "refine", "test"):  # the trainval phase runs no evals: nothing to select, aggregate or render
        dpath_phase = paths["artifacts"] / camp_name / "_study" / study_name / "_phase" / phase
        if not dpath_phase.exists() or (phase == "test" and evo_only):  # no refine phase: n-trials-refine null, or not reached yet; no test run yet
            continue
        metadata = load_json(dpath_phase / "phase_metadata.json")
        for dataset, arms in metadata["matrix"].items():
            for arm, coords in arms.items():
                for coord in coords:
                    for trial_num in range(1, len(metadata["seeds"]) + 1):
                        dpath_trial = dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord / "_trial" / str(trial_num)
                        if not (trial_viz_cached(dpath_trial) if phase == "test" else (dpath_trial / "trial_metadata.json").exists()):
                            continue
                        # a study sweep is a long foreground job, so it reports per trial -- unlike the
                        # single-trial invocation, which the render worker runs detached alongside the next
                        # trial's progress bar and so stays silent
                        print(f"{phase}/{dataset}/{arm}/{coord}/{trial_num}", flush=True)
                        if phase == "test":
                            render_test_trial(dpath_trial, cfg_manifold_viz)
                        else:
                            render_trial(dpath_trial, evo_only, skip_evo, cfg_manifold_viz)

def _study_names(camp_name):
    """The campaign's launched studies -- those with an artifacts dir, artifacts/CAMP/_study/STUDY/ -- in name order."""
    dpath_studies = paths["artifacts"] / camp_name / "_study"
    if not dpath_studies.is_dir():
        sys.exit(f"no such campaign: {dpath_studies.parent}")
    return sorted(p.name for p in dpath_studies.iterdir() if p.is_dir())

def main():
    args = sys.argv[1:]
    flags = {a for a in args if a in ("evo_only", "no_evo", "snapshot")}
    targets = [a for a in args if a not in flags]
    parts = Path(targets[0].strip("/")).parts if len(targets) == 1 else ()
    if len(parts) not in (1, 13):  # CAMP | a trial path, CAMP/_study/STUDY/.../_trial/TRIAL_IDX
        sys.exit("usage: python -m tools.regen_manifold_viz "
                 "CAMP | CAMP/_study/STUDY/_phase/PHASE/_dataset/DATASET/_arm/ARM/_coord/COORD/_trial/TRIAL_IDX "
                 "[evo_only|no_evo] [snapshot]")
    target = targets[0].strip("/")
    evo_only, skip_evo = "evo_only" in flags, "no_evo" in flags
    camp_name = parts[0]

    def cfg_manifold_viz(study_name):  # `snapshot`: the study's frozen manifold-viz config
        if "snapshot" not in flags:
            return None
        return load_snapshot(paths["artifacts"] / camp_name / "_study" / study_name / "study_baseline_config.json")["manifold_viz"]

    if len(parts) == 1:  # a bare name: the whole campaign
        for study_name in _study_names(camp_name):
            print(f"{camp_name}/{study_name}", flush=True)
            render_study(camp_name, study_name, evo_only, skip_evo, cfg_manifold_viz(study_name))
    elif parts[4] == "test":  # else a trial path, CAMP/_study/STUDY/_phase/PHASE/...
        render_test_trial(paths["artifacts"] / target, cfg_manifold_viz(parts[2]))
    else:
        render_trial(paths["artifacts"] / target, evo_only, skip_evo, cfg_manifold_viz(parts[2]))


if __name__ == "__main__":
    main()
