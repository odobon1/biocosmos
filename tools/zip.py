"""
python -m tools.zip [CAMP | CAMP/STUDY ...]

Bundle a snapshot of the source tree -- every git-tracked file (per the index, so staged adds count and a `git rm`
drops out; a tracked file deleted from disk without staging is skipped too), plus the untracked files
config/render/zip.yaml lists -- and, optionally, whole campaigns (CAMP: artifacts/CAMP/, every study of it) or
single studies (CAMP/STUDY: artifacts/CAMP/_study/STUDY/, with the campaign's camp_baseline_config.json) -- every phase incl. test/, per-dataset results
only for the datasets in DATASETS -- into one zip
under temp/:
temp/biocosmos_<YYYYMMDD-HHMMSS>[_CAMP | _CAMP_STUDY ...].zip, laid out as a checkout (everything under a top-level
biocosmos/ dir, studies at biocosmos/artifacts/CAMP/_study/STUDY/). Which of a study's bulky contents ship is
governed by config/render/zip.yaml's toggles (weights, manifold-viz, manifold-viz-cache, batch-logs); the rest of a study --
metrics, metadata, stats tables and plots, learning curves, the epoch/eval/init logs -- is always included.
.pkl files are never included.
"""

from pathlib import Path
import subprocess
import sys
from datetime import datetime
import zipfile

from utils.config import load_zip_config_dict
from utils.paths import paths
from utils.utils import TZ_CENTRAL


MANIF_VIZ_CACHE = ("embs.npz", "projections.npz", "projections_pooled.npz", "orient_ref.pkl")

DATASETS = ("cub",)

def _bulky_toggle(rel):
    """The zip.yaml toggle governing a study file at path `rel` (relative to its bundled dir), or None for a file that is
    always included. Bulky contents all live inside trial dirs (.../_trial/TRIAL_IDX/) or their arm_summary/best_coord/TRIAL_IDX/
    mirrors, so the match is on the trial-relative path."""
    parts = rel.parts
    roots = [i for i, part in enumerate(parts) if part in ("_trial", "best_coord")]
    if not roots:
        return None
    sub = parts[roots[0] + 2:]  # trial-relative
    if sub[0] in ("model.pt", "chkpts"):  # trainval product weights; in-progress resume state (model + optimizer)
        return "weights"
    if sub[0] == "eval" and sub[-2:-1] == ("cache",) and sub[-1] in MANIF_VIZ_CACHE:  # eval/all/EVAL_IDX/viz/cache/, a test trial's eval/sel/viz/cache/ (the eval/{sel,best}/viz/ copies + mirrors carry no cache/)
        return "manifold-viz-cache"
    if "viz" in sub[:-1] or sub[0] == "viz_dyn":  # per-eval plots (eval/all/EVAL_IDX/viz/{vanilla,pooled}/, a test trial's eval/sel/viz/vanilla/, their eval/{sel,best}/viz/ copies + best_coord/ mirrors of those) + evolving GIFs (TRIAL_IDX/viz_dyn/{vanilla,pooled}/)
        return "manifold-viz"
    if sub[:2] == ("logs", "batch"):
        return "batch-logs"
    return None

def source_files(cfg_zip):
    """Root-relative paths of the source snapshot: every git-tracked file still on disk, plus zip.yaml's `untracked`
    entries -- each a file, or a dir taken whole."""
    out = subprocess.run(["git", "ls-files", "-z"], cwd=paths["root"], check=True, capture_output=True).stdout
    files = [Path(p) for p in out.decode().split("\0") if p and (paths["root"] / p).exists()]  # skip an unstaged deletion: still in the index, gone from disk
    for entry in cfg_zip["untracked"]:
        p = paths["root"] / entry
        if not p.exists():
            raise FileNotFoundError(f"zip.yaml untracked entry not found: {entry}")
        files += [q.relative_to(paths["root"]) for q in ([p] if p.is_file() else sorted(p.rglob("*"))) if q.is_file()]
    return files

def campaign_files(target, cfg_zip):
    """Root-relative paths of the contents of a campaign (`target` CAMP: every study of it, with its
    camp_metadata.json, manifest and frozen config) or of one study (CAMP/STUDY: its own dir, and its campaign's
    camp_baseline_config.json -- the frozen config the study's own was cut from), minus the bulky categories zip.yaml switches off
    and the _dataset/ results of datasets not in DATASETS."""
    camp_name, *study_name = target.split("/")
    dpath = paths["artifacts"].joinpath(camp_name, *(["_study", *study_name] if study_name else []))
    if not dpath.is_dir():
        sys.exit(f"no such campaign / study: {dpath}")
    files = []
    for f in sorted(dpath.rglob("*")):
        if f.is_file():
            rel = f.relative_to(dpath)
            if "_dataset" in rel.parts and rel.parts[rel.parts.index("_dataset") + 1] not in DATASETS:
                continue
            toggle = _bulky_toggle(rel)
            if toggle is None or cfg_zip[toggle]:
                files.append(f.relative_to(paths["root"]))
    if study_name:
        files.append((paths["artifacts"] / camp_name / "camp_baseline_config.json").relative_to(paths["root"]))
    return files

def zip_snapshot(targets):
    cfg_zip = load_zip_config_dict()
    files = source_files(cfg_zip)
    for target in targets:
        files += campaign_files(target, cfg_zip)
    files = [f for f in files if f.suffix != ".pkl"]
    dpath_out = paths["root"] / "temp"
    dpath_out.mkdir(exist_ok=True)
    fpath_zip = dpath_out / ("_".join(["biocosmos", datetime.now(TZ_CENTRAL).strftime("%Y%m%d-%H%M%S"), *(t.replace("/", "_") for t in targets)]) + ".zip")
    with zipfile.ZipFile(fpath_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(paths["root"] / rel, f"biocosmos/{rel.as_posix()}")
    return fpath_zip, len(files)

def main():
    fpath_zip, n_files = zip_snapshot([c.strip("/") for c in sys.argv[1:]])
    print(f"{fpath_zip} -- {n_files} files, {fpath_zip.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
