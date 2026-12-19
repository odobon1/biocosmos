"""
python -m tools.regen_stats CAMP

Regenerate the stats artifacts of every launched study of a campaign (artifacts/CAMP/_study/STUDY/, in name order) --
per study, phase by phase (screen/, and refine/ when it exists), from its completed
trials -- no train/eval rerun. Reselects, per run (dataset, arm, coord) of the phase's matrix, the checkpoint its
trials are scored at (argmax of the across-trial mean Native curve) and rewrites every completed trial's
eval/sel/ ({scores,secondary/scores_REGIME}.json + viz/) to that checkpoint and its
eval/best/ to its own best, plus
_dataset/DATASET/_arm/ARM/_coord/COORD/coord_summary/{scores_agg.json, scores_trials.json, chkpt_means.pkl,
chkpt_means.png} (+ secondary/{scores_agg,scores_trials,chkpt_means}_REGIME.*) and coord_metadata.json's sel_chkpt, and re-renders every
cross-coord level: _dataset/DATASET/_arm/ARM/arm_summary/performance/
({scores,convergence}.png + secondary/{scores,convergence}_REGIME.png; in screen/, a scores-hpo2d_VAR1_VAR2.png
per pair of swept hpo-coords variables too) and
_dataset/DATASET/dataset_summary/performance/ ({scores,convergence}.png + secondary/{scores,convergence}_REGIME.png) and
phase_summary/{armcoords,arms}/CAMP_STUDY_PHASE-<kind>.xlsx (+ secondary/CAMP_STUDY_PHASE-<kind>_REGIME.xlsx; arms/ only in refine/).
(Native, the primary eval regime, takes the plain name; every other regime sits under secondary/.) Each
arm's _arm/ARM/arm_summary/coord_strips/ (its coords' logit-scale and pair-entropy panels stacked), its
arm_summary/{scale,logscale}/{trials/TRIAL_IDX,agg}/convergence.png (the coords' logit scales overlaid, coloured by lr.init; a
lr.init x loss.logits.scalars.scale.init sweep only) and, when the arm is
complete, its arm_summary/best_coord/ copy of the best coord's learning curves + eval/{best,sel}/ are rebuilt with its arm_summary/. All using
the CURRENT config/render/stats.yaml settings (spread-type/bold-high/ordered/heatmap/supp-scores/overrides/dpi), so edits to any
of them take effect for an already-run study,  Each trial's cached per-checkpoint
eval/all/EVAL_IDX/ metrics files are reused and re-aggregated exactly as on the trial-completion path in train.py
(update_chkpt_selection -> update_metric_stats -> update_arm_metrics -> update_dataset_metrics -> update_phase_metrics) --
except that the phase workbooks render unconditionally here, rather than only at the end of a full seed sweep.
A tqdm bar per phase tracks its (dataset, arm, coord) runs.
"""

import sys

from tqdm import tqdm

from utils.config import eval_regimes, get_config_stats, load_snapshot
from utils.report import (
    update_metric_stats,
    update_chkpt_selection,
    update_arm_metrics,
    update_dataset_metrics,
    update_phase_metrics,
)
from utils.train import ArtifactManager
from utils.utils import load_json
from utils.paths import paths


def regen_study(camp_name, study_name, cfg_stats):
    # the eval regimes the study has in play, off its frozen snapshot -- the set its trials actually
    # scored, so the live reporting.yaml having moved on can't ask for a regime that was never written
    dpath_study = paths["artifacts"] / camp_name / "_study" / study_name
    regimes = eval_regimes(load_snapshot(dpath_study / "study_baseline_config.json")["reporting"])
    for phase in ("screen", "refine"):  # the trainval phase runs no evals: nothing to select, aggregate or render
        ArtifactManager.dpath_phase = dpath_study / "_phase" / phase
        if not ArtifactManager.dpath_phase.exists():  # no refine phase: n-trials-refine null, or not reached yet
            continue
        matrix = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["matrix"]
        n_coords = sum(len(coords) for arms in matrix.values() for coords in arms.values())
        with tqdm(total=n_coords, desc=phase, unit="coord") as pbar:
            for dataset, arms in matrix.items():
                ArtifactManager.dataset = dataset
                for arm, coords in arms.items():
                    # per (dataset, arm, coord) reselection + aggregations; skip combos with no trial dir (they iterdir() it)
                    for coord in coords:
                        ArtifactManager.dpath_coord = (ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm
                                                       / "_coord" / coord)
                        if ArtifactManager.dpath_coord.exists():
                            update_chkpt_selection(regimes, cfg_stats)
                            update_metric_stats(regimes, cfg_stats)
                        pbar.update(1)
                    update_arm_metrics(dataset, arm, regimes, cfg_stats)
                update_dataset_metrics(dataset, regimes, cfg_stats)
        update_phase_metrics(regimes, cfg_stats)

def _study_names(camp_name):
    """The campaign's launched studies -- those with an artifacts dir, artifacts/CAMP/_study/STUDY/ -- in name order."""
    dpath_studies = paths["artifacts"] / camp_name / "_study"
    if not dpath_studies.is_dir():
        sys.exit(f"no such campaign: {dpath_studies.parent}")
    return sorted(p.name for p in dpath_studies.iterdir() if p.is_dir())

def main():
    args = sys.argv[1:]
    if len(args) != 1:
        sys.exit("usage: python -m tools.regen_stats CAMP")
    camp_name, cfg_stats = args[0].strip("/"), get_config_stats()
    for study_name in _study_names(camp_name):
        print(f"{camp_name}/{study_name}", flush=True)
        regen_study(camp_name, study_name, cfg_stats)


if __name__ == "__main__":
    main()
