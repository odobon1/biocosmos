"""
python -m tools.regen_learning_curves CAMP

For every launched study of a campaign (artifacts/CAMP/_study/STUDY/, in name order), re-render every trial's learning-curve plots (learning_curves/scores.png for the native eval regime + learning_curves/secondary/scores_REGIME.png, one per other eval regime the study has in play + learning_curves/{optim,sim_targ_train,sim_targ_val_{id,ood,comb},emb_energy,emb_var,scale,logscale,KL,bias,unitless_loss_blend}.png, each where the trial records its series; the trainval phase has no scores.png / secondary/), in
every phase of the study (screen/, and refine/ + trainval/ when they exist), from its persisted data_trial.pkl using the
CURRENT utils/report.py plotting code and config/render/learning_curves.yaml settings (dpi) -- no train/eval rerun -- so
styling/layout edits take effect for an
already-run study. Each trial's config is rebuilt exactly as on the study launch path (its study's frozen
study_baseline_config.json snapshot + the coord's overrides.json, arm + coord overrides merged, against the SLURM alloc
recorded in phase_metadata.json rather than a live one -- so no SLURM job is needed) to recover examps_per_epoch
(the plots' epoch axis) and the split whose n-shot bucket names label the n-shot panels. Trials without a
data_trial.pkl (never checkpointed) are skipped; a tqdm bar per phase tracks the rest. Each complete arm's arm_summary/best_coord/ mirror (screen/ and refine/) is
re-copied from the re-rendered originals, so it never lags them.
"""

import pickle
import sys
from copy import deepcopy
from types import SimpleNamespace

from tqdm import tqdm

import utils.hardware
from utils.config import eval_regimes, get_config_train, inject_snapshots, load_learning_curves_config_dict, load_snapshot
from utils.report import plot_metrics, update_best_coord
from utils.train import ArtifactManager
from utils.utils import load_json, load_split
from utils.paths import paths


def regen_learning_curves(camp_name, study_name):
    dpi = load_learning_curves_config_dict()["dpi"]
    dpath_study = paths["artifacts"] / camp_name / "_study" / study_name
    for phase in ("screen", "refine", "trainval"):
        ArtifactManager.dpath_phase = dpath_study / "_phase" / phase
        if not ArtifactManager.dpath_phase.exists():  # phase not configured (n-trials-refine null / trainval false), or not reached yet
            continue
        cfg_snapshot = load_snapshot(dpath_study / "study_baseline_config.json")
        metadata = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")
        # TrainConfig sizes its dataloader workers against the live SLURM alloc; hand it the alloc the phase
        # recorded at launch instead, so the rebuild matches the launch path and the tool also runs outside a job
        utils.hardware.get_slurm_alloc = lambda: {key: metadata[key] for key in ("n_gpus", "n_cpus", "ram")}

        # every trial of the phase's matrix with a data_trial.pkl to re-render from
        trials = [
            (dataset, arm, coord, trial_num, seed)
            for dataset, arms in metadata["matrix"].items()
            for arm, coords in arms.items()
            for coord in coords
            for trial_num, seed in enumerate(metadata["seeds"], 1)
            if (ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord / "_trial"
                / str(trial_num) / "data_trial.pkl").exists()
        ]
        for dataset, arm, coord, trial_num, seed in tqdm(trials, desc=phase, unit="trial"):
            ArtifactManager.dpath_coord = (ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm
                                           / "_coord" / coord)
            dpath_trial = ArtifactManager.dpath_coord / "_trial" / str(trial_num)
            overrides = load_json(ArtifactManager.dpath_coord / "overrides.json")

            # effective trial config as on the study launch path (_build_trial_cfg_dict):
            # frozen snapshot + trial identity + the merged arm/coord overrides (applied by get_config_train)
            cfg_dict = deepcopy(cfg_snapshot["train"])
            cfg_dict["campaign"] = camp_name
            cfg_dict["study"] = study_name
            cfg_dict["phase"] = phase
            cfg_dict["arm"] = arm
            cfg_dict["coord"] = coord
            cfg_dict["seed"] = seed
            cfg_dict["dataset"] = dataset
            inject_snapshots(cfg_dict, cfg_snapshot)
            cfg_dict["_overrides"] = {**overrides["arm"], **overrides["coord"]}
            if phase == "trainval":  # the runner's phase-level injection; chkpt_stop doesn't touch the epoch axis
                cfg_dict["split"]["train-pt"] = "trainval"
            cfg = get_config_train(cfg_dict)

            ArtifactManager.dataset = dataset
            with open(dpath_trial / "data_trial.pkl", "rb") as f:
                data_tracker = SimpleNamespace(data=pickle.load(f))
            # mirrors train.py's call: bucket names from the split when eval ran, else []
            nshot_bucket_names = (
                list(load_split(cfg.dataset, cfg.split["split"]).nshot["names"])
                if cfg.split["train-pt"] != "trainval"
                else []
            )
            plot_metrics(data_tracker, dpath_trial, nshot_bucket_names, cfg.examps_per_epoch,
                         cfg.reporting["learning-curves"]["hpsm"], eval_regimes(cfg.reporting), dpi)
        # each arm's arm_summary/best_coord/ mirror is a copy of curves just re-rendered: re-copy it rather than leave
        # it on the old renders
        for dataset, arms in metadata["matrix"].items():
            for arm in arms:
                update_best_coord(dataset, arm)

def _study_names(camp_name):
    """The campaign's launched studies -- those with an artifacts dir, artifacts/CAMP/_study/STUDY/ -- in name order."""
    dpath_studies = paths["artifacts"] / camp_name / "_study"
    if not dpath_studies.is_dir():
        sys.exit(f"no such campaign: {dpath_studies.parent}")
    return sorted(p.name for p in dpath_studies.iterdir() if p.is_dir())

def main():
    args = sys.argv[1:]
    if len(args) != 1:
        sys.exit("usage: python -m tools.regen_learning_curves CAMP")
    camp_name = args[0].strip("/")
    for study_name in _study_names(camp_name):
        print(f"{camp_name}/{study_name}", flush=True)
        regen_learning_curves(camp_name, study_name)


if __name__ == "__main__":
    main()
