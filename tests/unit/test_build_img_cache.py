"""
python -m pytest tests/unit/test_build_img_cache.py
"""

import json
import pickle
from types import SimpleNamespace

import pytest
from PIL import Image

import tools.build_img_cache as bic


@pytest.fixture
def build_env(tmp_path, monkeypatch):
    # dataset "toy": three images on disk, two of them in its split; an img cache dir that already holds an
    # earlier toy pack and the pack of a dataset no longer built
    dpath_imgs = tmp_path / "imgs"
    (dpath_imgs / "cls").mkdir(parents=True)
    for name in ("a.png", "b.png", "unused.png"):
        Image.new("RGB", (4, 4)).save(dpath_imgs / "cls" / name)

    dpath_cache = tmp_path / "img_cache"
    for dataset in ("toy", "gone"):
        (dpath_cache / dataset).mkdir(parents=True)
        (dpath_cache / dataset / "pack.bin").write_bytes(b"old")
        with open(dpath_cache / dataset / "index.pkl", "wb") as f:
            pickle.dump({"cls/old.png": (0, 3)}, f)
        (dpath_cache / dataset / "meta.json").write_text(json.dumps({"n_images": 1}))

    data_by_split = {("toy", "main7"): {"whole": [{"rfpath": "cls/b.png"}, {"rfpath": "cls/a.png"}]}}
    monkeypatch.setattr(bic, "IMG_CACHE_DIR", dpath_cache)
    monkeypatch.setattr(bic, "DATASETS", ["toy"])
    monkeypatch.setattr(bic, "get_config_splits", lambda: SimpleNamespace(split="main7"))
    monkeypatch.setattr(bic, "load_split", lambda dataset, split: SimpleNamespace(get_data=data_by_split[dataset, split].__getitem__))
    monkeypatch.setitem(bic.paths["imgs"], "toy", dpath_imgs)
    monkeypatch.chdir(bic.PROJECT_ROOT)

    bic.main()
    return dpath_imgs, dpath_cache


def test_build_deletes_the_existing_img_cache_first(build_env) -> None:
    # A run starts from scratch: whatever the img cache dir held -- a dataset's earlier pack, the pack of a
    # dataset no longer built -- is gone afterwards, and only the packs of DATASETS are there.
    _, dpath_cache = build_env

    assert sorted(p.name for p in dpath_cache.iterdir()) == ["toy"]
    assert sorted(p.name for p in (dpath_cache / "toy").iterdir()) == ["index.pkl", "meta.json", "pack.bin"]


def test_pack_holds_the_images_of_the_split_only(build_env) -> None:
    # The pack is the split's `whole` partition: an image on disk that no split uses is not packed, and each
    # packed image reads back byte-for-byte through the index.
    dpath_imgs, dpath_cache = build_env

    with open(dpath_cache / "toy" / "index.pkl", "rb") as f:
        index = pickle.load(f)
    pack = (dpath_cache / "toy" / "pack.bin").read_bytes()

    assert sorted(index) == ["cls/a.png", "cls/b.png"]
    for rfpath, (offset, length) in index.items():
        assert pack[offset:offset + length] == (dpath_imgs / rfpath).read_bytes()

    meta = json.loads((dpath_cache / "toy" / "meta.json").read_text())
    assert meta["split"] == "main7"
    assert meta["n_images"] == 2
    assert meta["total_bytes"] == len(pack)


def test_missing_split_fails_before_the_existing_img_cache_is_deleted(build_env, monkeypatch) -> None:
    # The images to pack come from the split, so a split that has not been generated stops the build -- and
    # it must do so before the packs already there are deleted.
    _, dpath_cache = build_env
    pack_before = (dpath_cache / "toy" / "pack.bin").read_bytes()
    monkeypatch.setattr(bic, "get_config_splits", lambda: SimpleNamespace(split="not_generated"))

    with pytest.raises(KeyError):
        bic.main()

    assert (dpath_cache / "toy" / "pack.bin").read_bytes() == pack_before
    assert (dpath_cache / "toy" / "meta.json").exists()
