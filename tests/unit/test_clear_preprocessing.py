"""
python -m pytest tests/unit/test_clear_preprocessing.py
"""

import pytest

from tools import clear_preprocessing


@pytest.fixture()
def dataset_dirs(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Every dataset's metadata and preprocessing directories, filled, with their .gitkeep files."""
    paths = {"metadata": {}, "preproc": {}}
    for ds_name in clear_preprocessing.DATASETS:
        dpath_metadata = tmp_path / "metadata" / ds_name
        dpath_preproc = tmp_path / "preprocessing" / ds_name
        (dpath_metadata / "splits/main7/figures").mkdir(parents=True)
        (dpath_metadata / "splits/.gitkeep").touch()
        (dpath_metadata / "splits/main7/split.pkl").touch()
        (dpath_metadata / "class_data.pkl").touch()
        (dpath_preproc / "intermediaries/nested").mkdir(parents=True)
        (dpath_preproc / "intermediaries/.gitkeep").touch()
        (dpath_preproc / "intermediaries/cache.pkl").touch()
        (dpath_preproc / "intermediaries/nested/cache.pkl").touch()
        (dpath_preproc / "phylo.py").touch()
        paths["metadata"][ds_name] = dpath_metadata
        paths["preproc"][ds_name] = dpath_preproc
    monkeypatch.setattr(clear_preprocessing, "paths", paths)

    return paths


def _files(dpath):
    return sorted(str(path.relative_to(dpath)) for path in dpath.rglob("*") if path.is_file())


def test_all_clears_the_metadata_and_the_intermediaries_but_their_gitkeeps(dataset_dirs) -> None:
    clear_preprocessing.clear_all_preprocessing()

    for ds_name in clear_preprocessing.DATASETS:
        assert _files(dataset_dirs["metadata"][ds_name]) == ["splits/.gitkeep"]
        # the intermediaries go, files and directories; the rest of the dataset's preprocessing directory stays
        assert _files(dataset_dirs["preproc"][ds_name]) == ["intermediaries/.gitkeep", "phylo.py"]
        assert not (dataset_dirs["preproc"][ds_name] / "intermediaries/nested").exists()


def test_splits_leaves_the_intermediaries(dataset_dirs) -> None:
    clear_preprocessing.clear_all_splits()

    for ds_name in clear_preprocessing.DATASETS:
        assert _files(dataset_dirs["metadata"][ds_name]) == ["class_data.pkl", "splits/.gitkeep"]
        assert _files(dataset_dirs["preproc"][ds_name]) == ["intermediaries/.gitkeep", "intermediaries/cache.pkl", "intermediaries/nested/cache.pkl", "phylo.py"]


def test_intermediaries_without_a_gitkeep_are_not_cleared(dataset_dirs) -> None:
    dpath_preproc = dataset_dirs["preproc"][clear_preprocessing.DATASETS[0]]
    (dpath_preproc / "intermediaries/.gitkeep").unlink()

    with pytest.raises(FileNotFoundError, match="Refusing to clear"):
        clear_preprocessing.clear_dataset_intermediaries(dpath_preproc)

    assert (dpath_preproc / "intermediaries/cache.pkl").is_file()
