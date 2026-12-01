import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from tools import zip as zip_tool


STUDY = "artifacts/camp/_study/study"
TRIAL = f"{STUDY}/_phase/screen/_dataset/cub/_arm/mp/_coord/LR--1e-5/_trial/1"
BEST = f"{STUDY}/_phase/screen/_dataset/cub/_arm/mp/arm_summary/best_coord/1"  # the arm's mirror of a trial
TEST = f"{STUDY}/_phase/test/_dataset/cub/_arm/mp/_coord/LR--1e-5/_trial/1"  # a test trial: one eval, eval/sel/
TEST_BEST = f"{STUDY}/_phase/test/_dataset/cub/_arm/mp/arm_summary/best_coord/1"
CORE = {  # always included, whatever the toggles
    "artifacts/camp/camp_metadata.json",
    f"{STUDY}/study_metadata.json",
    f"{STUDY}/study_baseline_config.json",
    f"{STUDY}/_phase/screen/phase_metadata.json",
    f"{STUDY}/_phase/screen/_dataset/cub/_arm/mp/_coord/LR--1e-5/config.json",
    f"{TRIAL}/trial_metadata.json",
    f"{TRIAL}/eval/all/1/scores.json",
    f"{TRIAL}/eval/sel/scores.json",
    f"{TRIAL}/learning_curves/scores.png",
    f"{TRIAL}/logs/epoch.log",
    f"{BEST}/eval/sel/scores.json",
    f"{BEST}/learning_curves/scores.png",
    "artifacts/camp/camp_baseline_config.json",
    f"{TEST}/eval/sel/scores.json",
    f"{TEST_BEST}/eval/sel/scores.json",
}
BULKY = {  # toggle -> the files it governs
    "weights": {f"{TRIAL}/model.pt", f"{TRIAL}/chkpts/in_progress/gen-000003/train_state.pt"},
    "manifold-viz": {
        f"{TRIAL}/eval/all/1/viz/vanilla/6panel/joint.png",
        f"{TRIAL}/eval/all/1/viz/pooled/6panel/joint.png",
        f"{TRIAL}/eval/sel/viz/vanilla/6panel/joint.png",
        f"{TRIAL}/eval/best/viz/pooled/6panel/joint.png",
        f"{BEST}/eval/sel/viz/vanilla/6panel/joint.png",
        f"{TRIAL}/viz_dyn/vanilla/6panel/joint.gif",
        f"{TRIAL}/viz_dyn/pooled/6panel/joint.gif",
        f"{TEST}/eval/sel/viz/vanilla/6panel/joint.png",
        f"{TEST_BEST}/eval/sel/viz/vanilla/6panel/joint.png",
    },
    "manifold-viz-cache": {
        f"{TRIAL}/eval/all/1/viz/cache/embs.npz",
        f"{TRIAL}/eval/all/1/viz/cache/projections.npz",
        f"{TRIAL}/eval/all/1/viz/cache/projections_pooled.npz",
        f"{TEST}/eval/sel/viz/cache/embs.npz",
        f"{TEST}/eval/sel/viz/cache/projections.npz",
    },
    "batch-logs": {f"{TRIAL}/logs/batch/grad_norm.log", f"{TRIAL}/logs/batch/sim_targ.log"},
}
PKL = {  # .pkl files are never included, toggles (manifold-viz-cache incl.) notwithstanding
    f"{TRIAL}/data_trial.pkl",
    f"{TRIAL}/eval/all/1/viz/cache/orient_ref.pkl",
    f"{TEST}/eval/sel/viz/cache/orient_ref.pkl",
}


def _write(fpath: Path) -> None:
    fpath.parent.mkdir(parents=True, exist_ok=True)
    fpath.write_text("x")


def _set_cfg(root: Path, **toggles) -> None:
    cfg = {"weights": False, "manifold-viz": False, "manifold-viz-cache": False, "batch-logs": False,
           "untracked": ["tools/readable_tree.txt", "tools/image_aug"], **toggles}
    _write(root / "config" / "render" / "zip.yaml")
    (root / "config" / "render" / "zip.yaml").write_text(yaml.safe_dump(cfg))


def _make_campaign(root: Path, camp_name: str = "camp") -> None:
    for rel in CORE | PKL | set().union(*BULKY.values()):
        _write(root / rel.replace("artifacts/camp/", f"artifacts/{camp_name}/"))


def _names(fpath_zip: Path) -> set[str]:
    with zipfile.ZipFile(fpath_zip) as zf:
        return set(zf.namelist())


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway repo root: a git index with two tracked files, untracked files (one listed in zip.yaml, one
    not) and an untracked dir (listed), plus the zip.yaml tools.zip reads; paths[...] redirected there."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    _write(tmp_path / "train.py")
    _write(tmp_path / "utils" / "config.py")
    subprocess.run(["git", "add", "train.py", "utils/config.py"], cwd=tmp_path, check=True)
    _write(tmp_path / "notes.txt")  # untracked, unlisted -> out
    _write(tmp_path / "tools" / "readable_tree.txt")  # untracked, listed as a file
    _write(tmp_path / "tools" / "image_aug" / "a.png")  # untracked, listed as a dir
    _write(tmp_path / "tools" / "image_aug" / "sub" / "b.png")
    monkeypatch.setitem(zip_tool.paths, "root", tmp_path)
    monkeypatch.setitem(zip_tool.paths, "config", tmp_path / "config")
    monkeypatch.setitem(zip_tool.paths, "artifacts", tmp_path / "artifacts")
    _set_cfg(tmp_path)
    return tmp_path


def test_source_snapshot_is_tracked_plus_listed_untracked(root: Path) -> None:
    fpath_zip, n_files = zip_tool.zip_snapshot([])

    assert fpath_zip.parent == root / "temp"
    assert fpath_zip.name.startswith("biocosmos_") and fpath_zip.suffix == ".zip"
    assert n_files == 5
    assert _names(fpath_zip) == {
        "biocosmos/train.py",
        "biocosmos/utils/config.py",
        "biocosmos/tools/readable_tree.txt",
        "biocosmos/tools/image_aug/a.png",
        "biocosmos/tools/image_aug/sub/b.png",
    }


def test_tracked_file_deleted_from_disk_drops_out(root: Path) -> None:
    (root / "train.py").unlink()  # unstaged deletion: still in the index

    fpath_zip, n_files = zip_tool.zip_snapshot([])

    assert n_files == 4
    assert "biocosmos/train.py" not in _names(fpath_zip)
    assert "biocosmos/utils/config.py" in _names(fpath_zip)


def test_campaign_core_ships_with_every_toggle_off(root: Path) -> None:
    _make_campaign(root)

    fpath_zip, _ = zip_tool.zip_snapshot(["camp"])
    names = _names(fpath_zip)

    assert fpath_zip.name.endswith("_camp.zip")
    assert {f"biocosmos/{rel}" for rel in CORE} <= names
    assert not {f"biocosmos/{rel}" for files in BULKY.values() for rel in files} & names
    assert not {f"biocosmos/{rel}" for rel in PKL} & names


@pytest.mark.parametrize("toggle", sorted(BULKY))
def test_each_toggle_admits_only_its_files(root: Path, toggle: str) -> None:
    _make_campaign(root)
    _set_cfg(root, **{toggle: True})

    names = _names(zip_tool.zip_snapshot(["camp"])[0])

    for kind, files in BULKY.items():
        for rel in files:
            assert (f"biocosmos/{rel}" in names) == (kind == toggle), rel
    assert not {f"biocosmos/{rel}" for rel in PKL} & names


def test_multiple_campaigns(root: Path) -> None:
    _make_campaign(root, "camp")
    _make_campaign(root, "camp2")

    fpath_zip, _ = zip_tool.zip_snapshot(["camp", "camp2"])
    names = _names(fpath_zip)

    assert fpath_zip.name.endswith("_camp_camp2.zip")
    assert "biocosmos/artifacts/camp/_study/study/_phase/screen/phase_metadata.json" in names
    assert "biocosmos/artifacts/camp2/_study/study/_phase/screen/phase_metadata.json" in names


def test_single_study(root: Path) -> None:
    # CAMP/STUDY bundles that study alone -- with its campaign's camp_baseline_config.json, the frozen config the
    # study's own was cut from: none of the campaign's other studies, nor the campaign's own camp_metadata.json
    _make_campaign(root)
    _write(root / "artifacts/camp/_study/other/_phase/screen/phase_metadata.json")

    fpath_zip, _ = zip_tool.zip_snapshot(["camp/study"])
    names = _names(fpath_zip)

    assert fpath_zip.name.endswith("_camp_study.zip")
    assert {f"biocosmos/{rel}" for rel in CORE - {"artifacts/camp/camp_metadata.json"}} <= names
    assert "biocosmos/artifacts/camp/camp_metadata.json" not in names
    assert not any(name.startswith("biocosmos/artifacts/camp/_study/other/") for name in names)


def test_unknown_campaign_exits(root: Path) -> None:
    with pytest.raises(SystemExit):
        zip_tool.zip_snapshot(["nope"])
    with pytest.raises(SystemExit):
        zip_tool.zip_snapshot(["nope/study"])


def test_missing_untracked_entry_raises(root: Path) -> None:
    _set_cfg(root, untracked=["nope.txt"])

    with pytest.raises(FileNotFoundError):
        zip_tool.zip_snapshot([])
