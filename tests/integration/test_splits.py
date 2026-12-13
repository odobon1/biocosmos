"""
python -m pytest tests/integration/test_splits.py
"""

import pandas as pd
import pytest

from utils.utils import load_pickle
from utils.paths import paths


DATASETS = ["cub", "leps"]  # all tests run on each dataset


@pytest.fixture(scope="module", params=DATASETS)
def split_data(request):
    dataset = request.param
    split = load_pickle(paths["metadata"][dataset] / "splits/main7/split.pkl")
    enc2cid = split.enc2cid
    pts = ["train", "val_id", "val_ood", "test_id", "test_ood", "trainval", "whole"]
    return {
        "nshot_val": {
            name: set(split.nshot["buckets"]["train/val"][name])
            for name in split.nshot["names"]
        },
        "nshot_test": {
            name: set(split.nshot["buckets"]["trainval/test"][name])
            for name in split.nshot["names"]
        },
        "rfpaths": {
            pt: {d["rfpath"] for d in split.get_data(pt)}
            for pt in pts
        },
        "cids": {
            pt: {enc2cid[d["class_enc"]] for d in split.get_data(pt)}
            for pt in pts
        },
    }


# ─── normalization stats ─────────────────────────────────────────────────────

@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("split_name", ["main7", "dev"])
def test_norm_stats_cover_the_train_partitions(dataset, split_name):
    norm_stats = load_pickle(paths["metadata"][dataset] / f"splits/{split_name}/split.pkl").norm_stats
    assert set(norm_stats) == {"train", "trainval", "whole"}
    for stats in norm_stats.values():
        assert set(stats) == {"mean", "std"}
        assert len(stats["mean"]) == len(stats["std"]) == 3  # RGB
        # [0, 1] pixel scale; a [0, 1] variable's std is at most 0.5
        assert all(0.0 < x < 1.0 for x in stats["mean"])
        assert all(0.0 < x <= 0.5 for x in stats["std"])


# ─── allocation records ──────────────────────────────────────────────────────

@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("split_name", ["main7", "dev"])
def test_allocs_cover_the_eval_partitions(dataset, split_name):
    allocs = load_pickle(paths["metadata"][dataset] / f"splits/{split_name}/split.pkl").allocs
    assert set(allocs) == {"val_id", "test_id", "val_ood", "test_ood"}
    for alloc in allocs.values():
        assert set(alloc) == {"n_draws", "n_units", "n_singles", "alloc_frac", "sparse_cutoff"}
        assert 0 < alloc["n_draws"] <= alloc["n_units"]
        assert alloc["n_singles"] >= 0
        assert 0 < alloc["alloc_frac"] < 1
        # a sampled partition's is a stratum size; a partition that was not sampled has None
        assert alloc["sparse_cutoff"] is None or alloc["sparse_cutoff"] >= 1


# ─── rfpath coverage ─────────────────────────────────────────────────────────

@pytest.mark.integration
def test_trainval_covers_train_and_val_partitions(split_data):
    r = split_data["rfpaths"]
    assert r["trainval"] == r["train"] | r["val_id"] | r["val_ood"]


@pytest.mark.integration
def test_whole_covers_all_partitions(split_data):
    r = split_data["rfpaths"]
    assert r["whole"] == (
        r["train"] | r["val_id"] | r["val_ood"] | r["test_id"] | r["test_ood"]
    )


# ─── rfpath disjointness ──────────────────────────────────────────────────────

@pytest.mark.integration
def test_trainval_disjoint_from_test(split_data):
    r = split_data["rfpaths"]
    assert r["trainval"] & r["test_id"] == set()
    assert r["trainval"] & r["test_ood"] == set()


@pytest.mark.integration
def test_train_eval_partitions_disjoint(split_data):
    r = split_data["rfpaths"]

    assert r["train"] & r["val_id"] == set()
    assert r["train"] & r["val_ood"] == set()
    assert r["train"] & r["test_id"] == set()
    assert r["train"] & r["test_ood"] == set()

    assert r["val_id"] & r["val_ood"] == set()
    assert r["val_id"] & r["test_id"] == set()
    assert r["val_id"] & r["test_ood"] == set()

    assert r["val_ood"] & r["test_id"] == set()
    assert r["val_ood"] & r["test_ood"] == set()

    assert r["test_id"] & r["test_ood"] == set()


# ─── specimen records ─────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.parametrize("split_name", ["main7", "dev"])
def test_leps_split_holds_one_image_per_specimen_record(split_name):
    # A specimen record's (uuid's) images are mostly near-duplicate photos of the one specimen: two of them in
    # the split can sit in train and in an ID eval partition.
    split = load_pickle(paths["metadata"]["leps"] / f"splits/{split_name}/split.pkl")
    mask_names = [d["rfpath"].split("/")[-1] for d in split.get_data("whole")]
    uuids = pd.read_csv(paths["csv"]["leps"]["imgs"], usecols=["mask_name", "uuid"]).set_index("mask_name").uuid
    assert uuids[mask_names].is_unique


# ─── cid consistency ──────────────────────────────────────────────────────────

@pytest.mark.integration
def test_id_cids_disjoint_from_val_ood_cids(split_data):
    c = split_data["cids"]
    assert c["train"] & c["val_ood"] == set()


@pytest.mark.integration
def test_trainval_cids_disjoint_from_test_ood_cids(split_data):
    c = split_data["cids"]
    assert c["trainval"] & c["test_ood"] == set()


@pytest.mark.integration
def test_trainval_cids_composition(split_data):
    c = split_data["cids"]
    assert c["trainval"] == c["train"] | c["val_ood"]
    assert len(c["trainval"]) == len(c["train"]) + len(c["val_ood"])


# ─── n-shot buckets ───────────────────────────────────────────────────────────

@pytest.mark.integration
def test_nshot_val_buckets_disjoint(split_data):
    """Each class belongs to at most one n-shot bucket (by val_id membership)."""
    buckets = split_data["nshot_val"]
    names = list(buckets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert buckets[a] & buckets[b] == set(), (
                f"cids appear in multiple n-shot buckets: {a} and {b}"
            )


@pytest.mark.integration
def test_nshot_test_buckets_disjoint(split_data):
    """Each class belongs to at most one n-shot bucket (by trainval membership)."""
    buckets = split_data["nshot_test"]
    names = list(buckets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert buckets[a] & buckets[b] == set(), (
                f"cids appear in multiple n-shot buckets: {a} and {b}"
            )
