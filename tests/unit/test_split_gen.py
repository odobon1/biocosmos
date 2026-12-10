"""
python -m pytest tests/unit/test_split_gen.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace

import preprocessing.common.split_gen as split_gen
from preprocessing.common.split_gen import (
    GenSplitDataManager,
    add_trainval,
    build_data_indexes,
    build_nshot,
    compute_norm_stats,
    save_split,
)
from utils.data import assemble_data_index


def test_add_trainval_unions_partitions() -> None:
    skeys_pts = {
        "train": {("cid_a", 0)},
        "val_id": {("cid_a", 1)},
        "val_ood": {("cid_b", 0)},
        "test_id": {("cid_a", 2)},
        "test_ood": {("cid_c", 0)},
    }

    add_trainval(skeys_pts)

    assert skeys_pts["trainval"] == {
        ("cid_a", 0),
        ("cid_a", 1),
        ("cid_b", 0),
    }


def test_build_nshot_buckets_ood_val_species_in_test_id_by_trainval_cardinality() -> None:
    # cid_ood lands in BOTH test_id and val_ood: ID-test draws a sample into test_id
    # (species stays in the pool), then OOD-val claims its remaining samples. Since
    # val_ood ⊆ trainval, cid_ood's trainval cardinality is 2 and it must be bucketed
    # into trainval/test by that cardinality.
    # With nst_seps=[2]: bisect_left([2], 2) == 0 → "few" bucket.
    # With nst_seps=[2]: bisect_left([2], 3) == 1 → "many" bucket.
    cfg = SimpleNamespace(nst_names=["few", "many"], nst_seps=[2])
    skeys_pts = {
        "train": {("cid_a", 0)},
        "val_id": {("cid_a", 1)},
        # cid_ood sample drawn into test_id during ID-test sampling
        "test_id": {("cid_ood", 0)},
        # cid_ood has 2 samples remaining in val_ood (and thus in trainval)
        "val_ood": {("cid_ood", 1), ("cid_ood", 2)},
        "test_ood": set(),
    }
    add_trainval(skeys_pts)
    # trainval = {(cid_a,0), (cid_a,1), (cid_ood,1), (cid_ood,2)}
    # cid_ood trainval count = 2 → bisect_left([2], 2) == 0 → "few" bucket

    nshot = build_nshot(skeys_pts, cfg)

    # cid_ood's test_id sample must appear in "few" trainval/test bucket (trainval count=2)
    assert "cid_ood" in nshot["buckets"]["trainval/test"]["few"]
    # No cid_ood entry in val_id buckets (OOD species are not ID)
    for bucket_name in cfg.nst_names:
        assert "cid_ood" not in nshot["buckets"]["train/val"][bucket_name]
    # Total test_id cids across all buckets equals cids in skeys_pts["test_id"]
    all_test_id_bucketed = set()
    for bucket_name in cfg.nst_names:
        all_test_id_bucketed.update(nshot["buckets"]["trainval/test"][bucket_name])
    assert all_test_id_bucketed == {cid for cid, _ in skeys_pts["test_id"]}


def test_build_nshot_uses_train_for_val_id_and_trainval_for_test_id() -> None:
    cfg = SimpleNamespace(nst_names=["few", "many"], nst_seps=[2])
    skeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0), ("cid_b", 1), ("cid_b", 2)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_a", 2), ("cid_b", 3)},
        "val_ood": set(),
        "test_ood": set(),
    }
    add_trainval(skeys_pts)

    nshot = build_nshot(skeys_pts, cfg)

    # cid_a: train=1 → few bucket for val_id; trainval=2 → few bucket for test_id
    assert nshot["buckets"]["train/val"]["few"] == {"cid_a"}
    assert nshot["buckets"]["trainval/test"]["few"] == {"cid_a"}
    # cid_b: train=3 (no val_id sample) → many bucket for test_id only
    assert nshot["buckets"]["train/val"]["many"] == set()
    assert nshot["buckets"]["trainval/test"]["many"] == {"cid_b"}


def test_build_data_indexes_partition_size_composition():
    img_ptrs = {
        "sp_a": {0: "sp_a/img0.jpg", 1: "sp_a/img1.jpg"},
        "sp_b": {0: "sp_b/img0.jpg", 1: "sp_b/img1.jpg"},
        "sp_c": {0: "sp_c/img0.jpg"},
        "sp_d": {0: "sp_d/img0.jpg"},
        "sp_e": {0: "sp_e/img0.jpg"},
    }
    skeys_pts = {
        "train":    {("sp_a", 0), ("sp_b", 0)},
        "val_id":   {("sp_a", 1)},
        "test_id":  {("sp_b", 1)},
        "val_ood":  {("sp_c", 0), ("sp_d", 0)},
        "test_ood": {("sp_e", 0)},
    }
    skeys_all = (
        skeys_pts["train"] | skeys_pts["val_id"] | skeys_pts["val_ood"]
        | skeys_pts["test_id"] | skeys_pts["test_ood"]
    )

    all_cids = sorted({cid for pt in skeys_pts.values() for cid, _ in pt})
    cid2enc = {cid: i for i, cid in enumerate(all_cids)}
    skey2meta = {skey: None for skey in skeys_all}
    data_indexes = build_data_indexes(skeys_pts, img_ptrs, cid2enc, skey2meta)

    assert "trainval" not in data_indexes
    assert len(data_indexes["train"]) == len(skeys_pts["train"])
    assert len(data_indexes["val"]["id"]) == len(skeys_pts["val_id"])
    assert len(data_indexes["val"]["ood"]) == len(skeys_pts["val_ood"])
    assert len(data_indexes["test"]["id"]) == len(skeys_pts["test_id"])
    assert len(data_indexes["test"]["ood"]) == len(skeys_pts["test_ood"])


def test_assemble_data_index_composites_and_raw():
    img_ptrs = {
        "sp_a": {0: "sp_a/img0.jpg", 1: "sp_a/img1.jpg"},
        "sp_b": {0: "sp_b/img0.jpg", 1: "sp_b/img1.jpg"},
        "sp_c": {0: "sp_c/img0.jpg"},
        "sp_d": {0: "sp_d/img0.jpg"},
        "sp_e": {0: "sp_e/img0.jpg"},
    }
    skeys_pts = {
        "train":    {("sp_a", 0), ("sp_b", 0)},
        "val_id":   {("sp_a", 1)},
        "test_id":  {("sp_b", 1)},
        "val_ood":  {("sp_c", 0), ("sp_d", 0)},
        "test_ood": {("sp_e", 0)},
    }
    skeys_all = (
        skeys_pts["train"] | skeys_pts["val_id"] | skeys_pts["val_ood"]
        | skeys_pts["test_id"] | skeys_pts["test_ood"]
    )
    all_cids = sorted({cid for pt in skeys_pts.values() for cid, _ in pt})
    cid2enc = {cid: i for i, cid in enumerate(all_cids)}
    skey2meta = {skey: None for skey in skeys_all}
    data_indexes = build_data_indexes(skeys_pts, img_ptrs, cid2enc, skey2meta)

    def rfpaths(part):
        return {d["rfpath"] for d in assemble_data_index(data_indexes, part)}

    # raw partitions return their underlying lists
    assert rfpaths("train") == {"sp_a/img0.jpg", "sp_b/img0.jpg"}
    assert rfpaths("val_ood") == {"sp_c/img0.jpg", "sp_d/img0.jpg"}

    # trainval = train + val(id) + val(ood); whole additionally adds test(id) + test(ood)
    assert rfpaths("trainval") == rfpaths("train") | rfpaths("val_id") | rfpaths("val_ood")
    assert rfpaths("whole") == (
        rfpaths("train") | rfpaths("val_id") | rfpaths("val_ood")
        | rfpaths("test_id") | rfpaths("test_ood")
    )
    # composites concatenate disjoint partitions (no dedup)
    assert len(assemble_data_index(data_indexes, "whole")) == sum(
        len(skeys) for skeys in skeys_pts.values()
    )

    with pytest.raises(KeyError):
        assemble_data_index(data_indexes, "bogus")


def test_compute_norm_stats_one_pass_matches_per_partition_pixel_stats(tmp_path, monkeypatch) -> None:
    # 9 images of mixed resolution and mode (alpha / grayscale go through convert("RGB"), as in the dataloader)
    rng = np.random.default_rng(0)
    specs = [("RGB", (7, 5)), ("RGB", (16, 16)), ("RGBA", (9, 4)), ("L", (5, 5)), ("RGB", (3, 11)),
             ("RGBA", (8, 8)), ("RGB", (2, 2)), ("L", (6, 3)), ("RGB", (12, 7))]
    rfpaths = []
    for i, (mode, (w, h)) in enumerate(specs):
        n_channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
        # a per-image brightness offset, so the between-image spread of the means is not negligible
        arr = rng.integers(0, 256 - 20 * i, size=(h, w, n_channels), dtype=np.uint8).squeeze()
        rfpaths.append(f"img{i}.png")
        Image.fromarray(arr).save(tmp_path / rfpaths[-1])  # mode inferred from the shape

    def index(idxs):
        return [{"rfpath": rfpaths[i]} for i in idxs]

    data_indexes = {
        "train": index([0, 1, 2, 3]),
        "val": {"id": index([4]), "ood": index([5, 6])},
        "test": {"id": index([7]), "ood": index([8])},
    }
    monkeypatch.setitem(split_gen.paths, "imgs", {"toy": tmp_path})
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(split_gen, "NORM_STATS_CHUNK_SIZE", 3)  # several chunks per partition group

    norm_stats = compute_norm_stats(data_indexes)

    assert list(norm_stats) == ["train", "trainval", "whole"]
    for pt in norm_stats:
        # reference: every image weighs the same whatever its resolution, i.e. the mean over images of the
        # per-image channel means / mean squares
        pixels = [
            np.asarray(Image.open(tmp_path / datum["rfpath"]).convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
            for datum in assemble_data_index(data_indexes, pt)
        ]
        mean = np.mean([px.mean(axis=0) for px in pixels], axis=0)
        std = np.sqrt(np.mean([(px**2).mean(axis=0) for px in pixels], axis=0) - mean**2)
        assert norm_stats[pt]["mean"] == pytest.approx(mean, rel=1e-12)
        assert norm_stats[pt]["std"] == pytest.approx(std, rel=1e-12)
        assert all(isinstance(x, float) for x in norm_stats[pt]["mean"] + norm_stats[pt]["std"])
    assert norm_stats["train"] != norm_stats["trainval"] != norm_stats["whole"]


def test_save_split_writes_the_pickle_alone(tmp_path) -> None:
    # figures belong to the full split and are made where they are drawn (main()): a saved split -- the dev
    # split included -- is its split.pkl and nothing else
    save_split({}, {}, {}, {}, {}, tmp_path / "dev")

    assert [fpath.name for fpath in (tmp_path / "dev").iterdir()] == ["split.pkl"]


def test_split_figures_are_closed_once_saved(tmp_path, monkeypatch) -> None:
    # tools/regen_split_figs.py draws every dataset's figures in one process: a figure left open after its save
    # would pile up across the datasets
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path)
    skeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(skeys_pts)
    nshot = build_nshot(skeys_pts, SimpleNamespace(nst_names=["few", "many"], nst_seps=[1]))
    fignums = plt.get_fignums()

    split_gen.plot_split_distribution([(2, 1)], ["Total"], ["crimson"], "title", "x", "y", tmp_path / "dist.png")
    split_gen.generate_n_shot_table(nshot, skeys_pts)
    split_gen.generate_partition_summary_table(skeys_pts, n_cids_total=4, title="title")

    assert len(list(tmp_path.iterdir())) == 3  # each drew its figure
    assert plt.get_fignums() == fignums


def test_log_scale_plots_take_their_marker_width_from_the_datasets_split_figs_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path / "figures")
    # stand-in widths, one per log-scale plot; another dataset's must not be picked up
    monkeypatch.setattr(split_gen, "load_split_figs_config_dict", lambda: {
        "other": {"log": {"id": {"marker-width": 9.0}, "ood": {"marker-width": 9.0}}},
        "toy": {"log": {"id": {"marker-width": 0.3}, "ood": {"marker-width": 0.7}}},
    })
    plots = {}  # figure file name -> the keyword arguments it was drawn with
    monkeypatch.setattr(split_gen, "plot_split_distribution", lambda *args, fpath, **kwargs: plots.update({fpath.name: kwargs}))
    monkeypatch.setattr(split_gen, "generate_partition_summary_table", lambda **kwargs: None)
    monkeypatch.setattr(split_gen, "generate_n_shot_table", lambda *args: None)
    skeys_pts = {
        "train": {("cid_a", 0), ("cid_a", 1), ("cid_b", 0)},
        "val_id": {("cid_a", 2)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(skeys_pts)
    cids = ["cid_a", "cid_b", "cid_c", "cid_d"]
    penult_2_cids = split_gen.build_penult_2_cids(cids, {"cid_a": "gen_x", "cid_b": "gen_y", "cid_c": "gen_x", "cid_d": "gen_y"})

    split_gen.generate_figures(cids, skeys_pts, penult_2_cids, {"cid_a": 3, "cid_b": 2, "cid_c": 1, "cid_d": 1}, nshot=None)

    assert set(plots["id_strat_sampling_dist_log.png"]["markeredgewidths"]) == {0.3}
    assert set(plots["ood_strat_sampling_dist_log.png"]["markeredgewidths"]) == {0.7}
