"""
python -m pytest tests/unit/test_split_gen.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from collections import defaultdict
from matplotlib.colors import same_color
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.text import Text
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

MARKER_HEIGHTS = {"source": 3.0, "allocated": 1.0, "remaining": 2.0}  # stand-in tick-marker heights, for the plots drawn for something else
NOTES = [("note", False), ("note", False)]  # stand-in legend notes, for the plots drawn for something else
ALLOC = {"n_draws": 1, "n_units": 2, "n_singles": 0, "alloc_frac": 0.5, "sparse_cutoff": None}  # a stand-in allocation record: that of a set that was not sampled
ALLOCS = dict.fromkeys(("val_id", "test_id", "val_ood", "test_ood"), ALLOC)  # those of a split none of whose sets was sampled


def test_add_trainval_unions_partitions() -> None:
    ekeys_pts = {
        "train": {("cid_a", 0)},
        "val_id": {("cid_a", 1)},
        "val_ood": {("cid_b", 0)},
        "test_id": {("cid_a", 2)},
        "test_ood": {("cid_c", 0)},
    }

    add_trainval(ekeys_pts)

    assert ekeys_pts["trainval"] == {
        ("cid_a", 0),
        ("cid_a", 1),
        ("cid_b", 0),
    }


def test_stratified_sampler_reports_the_cutoff_up_to_which_its_sparse_stage_drew(monkeypatch) -> None:
    # 100 strata of 1 unit and 10 of 20, 30 of the 300 units to draw: the 1-unit strata give up their tenth, which
    # leaves 20 draws for the 200 units of 10 strata -- a unit per stratum from 9 units a stratum up
    stratum_2_units = {f"single_{k}": [f"single_{k}_0"] for k in range(100)}
    stratum_2_units.update({f"big_{k}": [f"big_{k}_{idx}" for idx in range(20)] for k in range(10)})
    n_units_2_strata = defaultdict(list)
    for stratum, units in stratum_2_units.items():
        n_units_2_strata[len(units)].append(stratum)
    handed = []  # the strata sklearn is handed, one entry per unit
    sklearn_split = split_gen.train_test_split
    monkeypatch.setattr(split_gen, "train_test_split",
                        lambda units, **kwargs: handed.extend(kwargs["stratify"]) or sklearn_split(units, **kwargs))

    units_pt, units_rem, sparse_cutoff = split_gen.strat_sample_partition(
        n_strata=110, n_draws=30, n_units_2_strata=n_units_2_strata, stratum_2_units=stratum_2_units,
        units={unit for units in stratum_2_units.values() for unit in units}, seed=0,
    )

    assert (len(units_pt), len(units_rem)) == (30, 270)
    assert sparse_cutoff == 9
    assert sum(unit.startswith("single") for unit in units_pt) == 10  # the sparse stage's share of the draws
    # sklearn is handed every stratum above the cutoff, and none at or under it
    assert set(handed) == {stratum for stratum, units in stratum_2_units.items() if len(units) > sparse_cutoff}


def test_setup_takes_the_split_config_block_of_its_dataset(monkeypatch) -> None:
    cfg = SimpleNamespace(split="toy_split", seed=0, cub={"alloc-frac": 0.1}, leps={"alloc-frac": 0.2})
    monkeypatch.setattr(split_gen, "get_config_splits", lambda: cfg)
    monkeypatch.setattr(split_gen, "seed_libs", lambda *args, **kwargs: None)
    monkeypatch.setattr(split_gen, "load_pickle", lambda fpath: {})
    for name in ("dataset", "cfg", "cfg_dataset", "class_data", "dpath_split", "dpath_figs", "dpath_split_dev"):
        monkeypatch.setattr(GenSplitDataManager, name, None, raising=False)  # what setup writes, put back after the test

    GenSplitDataManager.setup("leps")

    assert GenSplitDataManager.cfg_dataset == {"alloc-frac": 0.2}


@pytest.mark.parametrize("ood_tol_frac, cid_drawn, seeds_tried", [
    (0.05, "cid_c", [11, 12, 13]),  # 4/12 and 1/12 are further than 0.05 from 0.25; 3/12 is not
    (1.0, "cid_a", [11]),  # no example fraction is further than 1 from an allocation fraction: the first draw stands
])
def test_ood_draw_is_redrawn_under_the_next_seed_until_its_example_fraction_is_within_the_datasets_tolerance(
    monkeypatch, ood_tol_frac, cid_drawn, seeds_tried,
) -> None:
    monkeypatch.setattr(GenSplitDataManager, "cfg", SimpleNamespace(seed=10), raising=False)
    monkeypatch.setattr(GenSplitDataManager, "cfg_dataset", {"alloc-frac": 0.25, "ood-tol-frac": ood_tol_frac}, raising=False)
    cids_drawn = iter(["cid_a", "cid_b", "cid_c"])  # a stand-in sampler: every call draws the next of these classes
    seeds = []

    def sampler(n_strata, n_draws, n_units_2_strata, stratum_2_units, units, seed):
        seeds.append(seed)
        unit = next(cids_drawn)
        return {unit}, units - {unit}, 0

    monkeypatch.setattr(split_gen, "strat_sample_partition", sampler)
    n_examps = {"cid_a": 4, "cid_b": 1, "cid_c": 3, "cid_d": 4}
    ekeys_pool = {(cid, examp_idx) for cid, n in n_examps.items() for examp_idx in range(n)}

    ekeys_pt, ekeys_rem, _ = split_gen.strat_sample_partition_ood(ekeys_pool, dict.fromkeys(n_examps, "gen_x"), n_cids_all=4, n_examps_all=12)

    assert seeds == seeds_tried  # each draw a seed on from the last, the first one on from the config's
    assert ekeys_pt == {(cid_drawn, examp_idx) for examp_idx in range(n_examps[cid_drawn])}
    assert ekeys_rem == ekeys_pool - ekeys_pt


def test_ood_id_sampling_reports_the_allocation_record_of_each_of_its_draws(monkeypatch) -> None:
    monkeypatch.setattr(GenSplitDataManager, "cfg", SimpleNamespace(seed=0), raising=False)
    monkeypatch.setattr(GenSplitDataManager, "cfg_dataset", {"alloc-frac": 0.4, "ood-tol-frac": 1.0}, raising=False)
    cutoffs = iter([4, 9])  # a stand-in sampler: it draws the first unit of its pool, and reports the next of these

    def sampler(n_strata, n_draws, n_units_2_strata, stratum_2_units, units, seed):
        unit = min(units)
        return {unit}, units - {unit}, next(cutoffs)

    monkeypatch.setattr(split_gen, "strat_sample_partition", sampler)
    ekeys_pool = {("cid_a", 0), ("cid_a", 1), ("cid_b", 0), ("cid_b", 1), ("cid_c", 0)}

    *_, alloc_ood, alloc_id = split_gen.strat_sample_ood_id(
        ekeys_pool, 3, 5, {"cid_a": "gen_x", "cid_b": "gen_y", "cid_c": "gen_z"},
    )

    # OOD: 0.4 of the 3 classes to draw, from a pool of 3 classes, none set aside (cid_a goes); the sampler's first cutoff
    assert alloc_ood == {"n_draws": 1, "n_units": 3, "n_singles": 0, "alloc_frac": 0.4, "sparse_cutoff": 4}
    # ID: 0.4 of the 5 examples to draw, from the 2 examples of cid_b -- cid_c's lone example is set aside, no unit of the draw's
    assert alloc_id == {"n_draws": 2, "n_units": 2, "n_singles": 1, "alloc_frac": 0.4, "sparse_cutoff": 9}


def test_predefined_partitions_get_the_allocation_record_their_draw_would_have_had() -> None:
    ekeys_test_ood = {("cid_d", 0), ("cid_d", 1), ("cid_e", 0)}
    ekeys_test_id = {("cid_a", 2), ("cid_b", 1)}
    ekeys_seen = {("cid_a", 0), ("cid_a", 1), ("cid_b", 0), ("cid_c", 0)} | ekeys_test_id  # cid_c: a lone example

    alloc_ood = split_gen.predefined_alloc_ood(ekeys_test_ood, ekeys_seen | ekeys_test_ood, n_cids_all=5)
    alloc_id = split_gen.predefined_alloc_id(ekeys_test_id, ekeys_seen, n_examps_all=9)

    # OOD: its 2 classes out of the pool's 5, none set aside -- 2/5 of all classes; no sampler, no sparse cutoff
    assert alloc_ood == {"n_draws": 2, "n_units": 5, "n_singles": 0, "alloc_frac": 2 / 5, "sparse_cutoff": None}
    # ID: its 2 examples out of the 5 of the pool's multi-example classes (cid_a, cid_b), cid_c's lone one set aside -- 2/9 of all examples
    assert alloc_id == {"n_draws": 2, "n_units": 5, "n_singles": 1, "alloc_frac": 2 / 9, "sparse_cutoff": None}


def test_build_nshot_buckets_ood_val_species_in_test_id_by_trainval_cardinality() -> None:
    # cid_ood lands in BOTH test_id and val_ood: ID-test draws an example into test_id
    # (species stays in the pool), then OOD-val claims its remaining examples. Since
    # val_ood ⊆ trainval, cid_ood's trainval cardinality is 2 and it must be bucketed
    # into trainval/test by that cardinality.
    # With nst_seps=[2]: bisect_left([2], 2) == 0 → "few" bucket.
    # With nst_seps=[2]: bisect_left([2], 3) == 1 → "many" bucket.
    cfg = SimpleNamespace(nst_names=["few", "many"], nst_seps=[2])
    ekeys_pts = {
        "train": {("cid_a", 0)},
        "val_id": {("cid_a", 1)},
        # cid_ood example drawn into test_id during ID-test sampling
        "test_id": {("cid_ood", 0)},
        # cid_ood has 2 examples remaining in val_ood (and thus in trainval)
        "val_ood": {("cid_ood", 1), ("cid_ood", 2)},
        "test_ood": set(),
    }
    add_trainval(ekeys_pts)
    # trainval = {(cid_a,0), (cid_a,1), (cid_ood,1), (cid_ood,2)}
    # cid_ood trainval count = 2 → bisect_left([2], 2) == 0 → "few" bucket

    nshot = build_nshot(ekeys_pts, cfg)

    # cid_ood's test_id example must appear in "few" trainval/test bucket (trainval count=2)
    assert "cid_ood" in nshot["buckets"]["trainval/test"]["few"]
    # No cid_ood entry in val_id buckets (OOD species are not ID)
    for bucket_name in cfg.nst_names:
        assert "cid_ood" not in nshot["buckets"]["train/val"][bucket_name]
    # Total test_id cids across all buckets equals cids in ekeys_pts["test_id"]
    all_test_id_bucketed = set()
    for bucket_name in cfg.nst_names:
        all_test_id_bucketed.update(nshot["buckets"]["trainval/test"][bucket_name])
    assert all_test_id_bucketed == {cid for cid, _ in ekeys_pts["test_id"]}


def test_build_nshot_uses_train_for_val_id_and_trainval_for_test_id() -> None:
    cfg = SimpleNamespace(nst_names=["few", "many"], nst_seps=[2])
    ekeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0), ("cid_b", 1), ("cid_b", 2)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_a", 2), ("cid_b", 3)},
        "val_ood": set(),
        "test_ood": set(),
    }
    add_trainval(ekeys_pts)

    nshot = build_nshot(ekeys_pts, cfg)

    # cid_a: train=1 → few bucket for val_id; trainval=2 → few bucket for test_id
    assert nshot["buckets"]["train/val"]["few"] == {"cid_a"}
    assert nshot["buckets"]["trainval/test"]["few"] == {"cid_a"}
    # cid_b: train=3 (no val_id example) → many bucket for test_id only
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
    ekeys_pts = {
        "train":    {("sp_a", 0), ("sp_b", 0)},
        "val_id":   {("sp_a", 1)},
        "test_id":  {("sp_b", 1)},
        "val_ood":  {("sp_c", 0), ("sp_d", 0)},
        "test_ood": {("sp_e", 0)},
    }
    ekeys_all = (
        ekeys_pts["train"] | ekeys_pts["val_id"] | ekeys_pts["val_ood"]
        | ekeys_pts["test_id"] | ekeys_pts["test_ood"]
    )

    all_cids = sorted({cid for pt in ekeys_pts.values() for cid, _ in pt})
    cid2enc = {cid: i for i, cid in enumerate(all_cids)}
    ekey2meta = {ekey: None for ekey in ekeys_all}
    data_indexes = build_data_indexes(ekeys_pts, img_ptrs, cid2enc, ekey2meta)

    assert "trainval" not in data_indexes
    assert len(data_indexes["train"]) == len(ekeys_pts["train"])
    assert len(data_indexes["val"]["id"]) == len(ekeys_pts["val_id"])
    assert len(data_indexes["val"]["ood"]) == len(ekeys_pts["val_ood"])
    assert len(data_indexes["test"]["id"]) == len(ekeys_pts["test_id"])
    assert len(data_indexes["test"]["ood"]) == len(ekeys_pts["test_ood"])


def test_assemble_data_index_composites_and_raw():
    img_ptrs = {
        "sp_a": {0: "sp_a/img0.jpg", 1: "sp_a/img1.jpg"},
        "sp_b": {0: "sp_b/img0.jpg", 1: "sp_b/img1.jpg"},
        "sp_c": {0: "sp_c/img0.jpg"},
        "sp_d": {0: "sp_d/img0.jpg"},
        "sp_e": {0: "sp_e/img0.jpg"},
    }
    ekeys_pts = {
        "train":    {("sp_a", 0), ("sp_b", 0)},
        "val_id":   {("sp_a", 1)},
        "test_id":  {("sp_b", 1)},
        "val_ood":  {("sp_c", 0), ("sp_d", 0)},
        "test_ood": {("sp_e", 0)},
    }
    ekeys_all = (
        ekeys_pts["train"] | ekeys_pts["val_id"] | ekeys_pts["val_ood"]
        | ekeys_pts["test_id"] | ekeys_pts["test_ood"]
    )
    all_cids = sorted({cid for pt in ekeys_pts.values() for cid, _ in pt})
    cid2enc = {cid: i for i, cid in enumerate(all_cids)}
    ekey2meta = {ekey: None for ekey in ekeys_all}
    data_indexes = build_data_indexes(ekeys_pts, img_ptrs, cid2enc, ekey2meta)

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
        len(ekeys) for ekeys in ekeys_pts.values()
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
    save_split({}, {}, {}, {}, {}, {}, tmp_path / "dev")

    assert [fpath.name for fpath in (tmp_path / "dev").iterdir()] == ["split.pkl"]


def test_split_figures_are_closed_once_saved(tmp_path, monkeypatch) -> None:
    # tools/regen_split_figs.py draws every dataset's figures in one process: a figure left open after its save
    # would pile up across the datasets
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path)
    ekeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(ekeys_pts)
    nshot = build_nshot(ekeys_pts, SimpleNamespace(nst_names=["few", "many"], nst_seps=[1]))
    fignums = plt.get_fignums()

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png", 8.0, 50, MARKER_HEIGHTS, 1.0, 1.0)
    split_gen.generate_n_shot_table(nshot, ekeys_pts)
    split_gen.generate_set_summary_table(ekeys_pts, n_cids_total=4, title="title")

    assert len(list(tmp_path.iterdir())) == 3  # each drew its figure
    assert plt.get_fignums() == fignums


def test_split_distribution_figure_is_as_wide_as_its_plot_width_and_saved_at_its_dpi(tmp_path, monkeypatch) -> None:
    seen = []  # the width of the figure as it is saved, and the resolution it is saved at
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: seen.append((plt.gcf().get_figwidth(), kwargs["dpi"])))

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=7.5, dpi=40, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    assert seen == [(7.5, 40)]


def test_split_distribution_legend_markers_take_their_own_width(tmp_path, monkeypatch) -> None:
    seen = {}  # the marker widths of the figure as it is saved

    def savefig(*args, **kwargs):
        axes = plt.gcf().axes
        seen["plotted"] = {line.get_markeredgewidth() for ax in axes for line in ax.lines}
        seen["legend"] = {handle.get_markeredgewidth() for ax in axes for handle in ax.get_legend().legend_handles}

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=0.3, legend_marker_width=0.7)

    assert seen == {"plotted": {0.3}, "legend": {0.7}}


def test_split_distribution_markers_are_as_tall_as_the_role_of_their_set_asks(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot, the marker heights of its series as the figure is saved, in the order drawn
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: seen.extend(
        [line.get_markersize() for line in ax.lines] for ax in plt.gcf().axes
    ))

    split_gen.plot_split_distribution(
        [{"Full": (3, 2), "TrainVal": (2, 1), "ID Test": (1, 1)}, {"TrainVal": (2, 1), "Train": (1, 1), "ID Val": (1, 0)}],
        [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
        plot_width=8.0, dpi=50, marker_heights={"source": 0.9, "allocated": 0.2, "remaining": 0.5}, marker_width=1.0, legend_marker_width=1.0,
    )

    # a subplot's series are the set it splits, the set left of it and the set split off it, in that order
    assert seen == [[0.9, 0.5, 0.2], [0.9, 0.5, 0.2]]


def test_split_distribution_strata_are_numbered_from_one_along_the_x_axis(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot, the x positions of each of its marker series in the figure as it is saved
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: seen.extend(
        [tuple(line.get_xdata()) for line in ax.lines] for ax in plt.gcf().axes
    ))

    split_gen.plot_split_distribution(
        [{"Full": (5, 3, 2), "TrainVal": (4, 2, 1), "ID Test": (1, 1, 1)}, {"TrainVal": (4, 2), "Train": (3, 1), "ID Val": (1, 1)}],
        [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
        plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0,
    )

    # a subplot of n strata puts them at 1 .. n, whichever of its series
    assert seen == [[(1, 2, 3)] * 3, [(1, 2)] * 3]


def test_split_distribution_title_sits_flush_left_over_the_top_subplot(tmp_path, monkeypatch) -> None:
    seen = []  # where the title and the top subplot start, left to right, in the figure as it is saved, in pixels

    def savefig(*args, **kwargs):
        ax = plt.gcf().axes[0]
        (title,) = [text for text in ax.findobj(Text) if text.get_text() == "title"]
        seen.append((title.get_window_extent().x0, ax.get_window_extent().x0))

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    ((x_title, x_subplot),) = seen
    assert x_title == pytest.approx(x_subplot, abs=1)


def test_split_distribution_subplot_rules_off_its_own_transition_from_top_to_bottom(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot, its dashed lines in the figure as it is saved: (color, x positions, bottom and top over the subplot's own, in pixels)

    def savefig(*args, **kwargs):
        for ax in plt.gcf().axes:
            bbox_ax = ax.get_window_extent()
            seen.append([
                (line.get_color(), tuple(line.get_xdata()), line.get_window_extent().y0 - bbox_ax.y0, line.get_window_extent().y1 - bbox_ax.y1)
                for line in ax.lines if line.get_linestyle() == "--"
            ])

    monkeypatch.setattr(plt, "savefig", savefig)

    # the upper subplot's draw changed stage between its second and third strata; the lower one's was not sampled
    split_gen.plot_split_distribution([{"Full": (3, 2, 1)}, {"TrainVal": (2, 1, 1)}], [1.5, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    (((color, xs, off_bottom, off_top),), lower) = seen
    assert same_color(color, "black") and xs == (1.5, 1.5)
    assert (off_bottom, off_top) == pytest.approx((0, 0), abs=1)
    assert lower == []


def test_split_distribution_transition_line_runs_beneath_the_markers(tmp_path, monkeypatch) -> None:
    seen = []  # the place in the draw order (zorder: higher is drawn later, on top) of the dashed line, and the lowest of the marker series'

    def savefig(*args, **kwargs):
        lines = plt.gcf().axes[0].lines
        (dashed,) = [line for line in lines if line.get_linestyle() == "--"]
        seen.append((dashed.get_zorder(), min(line.get_zorder() for line in lines if line is not dashed)))

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution(
        [{"Full": (3, 2), "TrainVal": (2, 1), "ID Test": (1, 1)}, {"TrainVal": (2, 1), "Train": (1, 1), "ID Val": (1, 0)}],
        [0.5, None], NOTES, "title", "x", "y", tmp_path / "dist.png",
        plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0,
    )

    ((z_line, z_markers),) = seen
    assert z_line < z_markers


def test_split_distribution_grid_runs_over_the_markers_and_the_transition_line(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot: whether its grid is drawn, and the place in the draw order of its grid (its axes') and of the topmost of its markers / transition line

    def savefig(*args, **kwargs):
        for ax in plt.gcf().axes:
            gridlines = ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines()
            seen.append((
                all(gridline.get_visible() for gridline in gridlines),
                min(ax.xaxis.get_zorder(), ax.yaxis.get_zorder()),
                max(line.get_zorder() for line in ax.lines),
            ))

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution(
        [{"Full": (3, 2), "TrainVal": (2, 1), "ID Test": (1, 1)}, {"TrainVal": (2, 1), "Train": (1, 1), "ID Val": (1, 0)}],
        [0.5, 1.5], NOTES, "title", "x", "y", tmp_path / "dist.png",
        plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0,
    )

    assert len(seen) == 2
    for grid_drawn, z_grid, z_top in seen:
        assert grid_drawn and z_grid > z_top


def test_split_distribution_transition_lines_leave_the_y_ranges_to_the_data(tmp_path, monkeypatch) -> None:
    seen = []  # per figure, the y range of each subplot as it is saved
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: seen.append([ax.get_ylim() for ax in plt.gcf().axes]))

    for transition_xs in ([None, None], [0.5, 1.5]):
        split_gen.plot_split_distribution([{"Full": (900, 20, 1)}, {"TrainVal": (700, 15, 0)}], transition_xs, NOTES, "title", "x", "y", tmp_path / "dist.png",
                                          plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    without, with_lines = seen
    assert with_lines == without


def test_strat_dist_plots_take_their_render_settings_from_the_datasets_strat_dist_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path / "figures")
    # stand-in settings: a plot width, a dpi and marker heights for the dataset, marker widths per plot; another
    # dataset's must not be picked up
    monkeypatch.setattr(split_gen, "load_strat_dist_config_dict", lambda: {
        "other": {
            "plot-width": 9.0,
            "dpi": 9,
            "marker-heights": {"source": 9.0, "allocated": 9.0, "remaining": 9.0},
            **{plot: {"marker-width": 9.0, "legend-marker-width": 9.0} for plot in ("id", "ood")},
        },
        "toy": {
            "plot-width": 0.2,
            "dpi": 5,
            "marker-heights": {"source": 0.6, "allocated": 0.1, "remaining": 0.5},
            "id": {"marker-width": 0.3, "legend-marker-width": 0.4},
            "ood": {"marker-width": 0.7, "legend-marker-width": 0.8},
        },
    })
    plots = {}  # figure file name -> the keyword arguments it was drawn with
    monkeypatch.setattr(split_gen, "plot_split_distribution", lambda *args, fpath, **kwargs: plots.update({fpath.name: kwargs}))
    monkeypatch.setattr(split_gen, "generate_set_summary_table", lambda **kwargs: None)
    monkeypatch.setattr(split_gen, "generate_n_shot_table", lambda *args: None)
    ekeys_pts = {
        "train": {("cid_a", 0), ("cid_a", 1), ("cid_b", 0)},
        "val_id": {("cid_a", 2)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(ekeys_pts)
    cids = ["cid_a", "cid_b", "cid_c", "cid_d"]
    penult_2_cids = split_gen.build_penult_2_cids(cids, {"cid_a": "gen_x", "cid_b": "gen_y", "cid_c": "gen_x", "cid_d": "gen_y"})

    split_gen.generate_figures(cids, ekeys_pts, penult_2_cids, {"cid_a": 3, "cid_b": 2, "cid_c": 1, "cid_d": 1}, nshot=None, allocs=ALLOCS)

    settings = {
        name: (kwargs["plot_width"], kwargs["dpi"], kwargs["marker_heights"], kwargs["marker_width"], kwargs["legend_marker_width"])
        for name, kwargs in plots.items()
    }
    heights = {"source": 0.6, "allocated": 0.1, "remaining": 0.5}
    assert settings == {"strat_dist_id.png": (0.2, 5, heights, 0.3, 0.4), "strat_dist_ood.png": (0.2, 5, heights, 0.7, 0.8)}


def test_strat_dist_id_plot_shows_each_subplot_the_classes_id_at_its_level_in_its_own_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path)
    drawn = []  # the subplots each plot was drawn from, as their series
    monkeypatch.setattr(split_gen, "plot_split_distribution",
                        lambda panels, *args, **kwargs: drawn.append([tuple(panel.values()) for panel in panels]))
    ekeys_pts = {  # cid_a / cid_b: ID classes; cid_c: an OOD-val class, ID-tested all the same; cid_d: an OOD-test class
        "train": {("cid_a", 0), ("cid_a", 1), ("cid_b", 0)},
        "val_id": {("cid_a", 2)},
        "test_id": {("cid_a", 3), ("cid_b", 1), ("cid_b", 2), ("cid_b", 3), ("cid_b", 4), ("cid_c", 2)},
        "val_ood": {("cid_c", 0), ("cid_c", 1)},
        "test_ood": {("cid_d", 0), ("cid_d", 1)},
    }
    add_trainval(ekeys_pts)

    split_gen.gen_strat_dist_plot_id({"cid_a": 4, "cid_b": 5, "cid_c": 3, "cid_d": 2}, ekeys_pts, ALLOCS, 1.0, 50, MARKER_HEIGHTS, 1.0, 1.0)

    # Upper: one entry per trainval class (not the OOD-test d), most examples first (b, a, c), the full set over trainval + test.
    # Lower: one per train class (not the OOD-val c either), most trainval examples first (a, b), trainval over train + val
    (full, trainval, test_id), (trainval_lower, train, val_id) = drawn[0]
    assert (full, trainval, test_id) == ((5, 4, 3), (1, 3, 2), (4, 1, 1))
    assert (trainval_lower, train, val_id) == ((3, 1), (2, 1), (1, 0))


def test_strat_dist_ood_plot_shows_each_subplot_the_penultimate_classes_of_its_first_series_in_its_own_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path)
    drawn = []  # the subplots each plot was drawn from, as their series
    monkeypatch.setattr(split_gen, "plot_split_distribution",
                        lambda panels, *args, **kwargs: drawn.append([tuple(panel.values()) for panel in panels]))
    ekeys_pts = {  # cid_a / cid_b: ID classes; cid_c: an OOD-val class; cid_d / cid_e / cid_f: OOD-test classes
        "train": {("cid_a", 0), ("cid_b", 0)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0), ("cid_e", 0), ("cid_f", 0)},
    }
    add_trainval(ekeys_pts)
    penult_2_cids = {"gen_z": ["cid_f"], "gen_y": ["cid_b", "cid_c"], "gen_x": ["cid_a", "cid_d", "cid_e"]}

    split_gen.gen_strat_dist_plot_ood(penult_2_cids, ekeys_pts, ALLOCS, 1.0, 50, MARKER_HEIGHTS, 1.0, 1.0)

    # Upper: one entry per penultimate class, most classes first (x, y, z), the full set over trainval + test.
    # Lower: one per penultimate class with trainval classes (not z), most of those first (y, x), trainval over train + val
    (full, trainval, test_ood), (trainval_lower, train, val_ood) = drawn[0]
    assert (full, trainval, test_ood) == ((3, 2, 1), (1, 2, 0), (2, 0, 1))
    assert (trainval_lower, train, val_ood) == ((2, 1), (1, 1), (1, 0))


def draw_toy_strat_dists(dpath, monkeypatch, allocs):
    """Draw both strat-dist plots of a toy split with the allocation records `allocs`; {plot title: (its subplots'
    transition positions, their legend notes)}."""
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", dpath)
    drawn = {}
    monkeypatch.setattr(split_gen, "plot_split_distribution",
                        lambda panels, transition_xs, legend_notes, title, **kwargs: drawn.update({title: (transition_xs, legend_notes)}))
    ekeys_pts = {  # cid_a / cid_b / cid_c: ID classes, cid_c with a lone example; cid_d: an OOD-val class; cid_e / cid_f: OOD-test classes
        "train": {("cid_a", 0), ("cid_a", 1), ("cid_b", 0), ("cid_b", 1), ("cid_b", 2), ("cid_c", 0)},
        "val_id": {("cid_a", 2), ("cid_b", 3)},
        "test_id": {("cid_a", 3), ("cid_b", 4), ("cid_b", 5)},
        "val_ood": {("cid_d", 0)},
        "test_ood": {("cid_e", 0), ("cid_f", 0)},
    }
    add_trainval(ekeys_pts)
    penult_2_cids = {"gen_x": ["cid_a", "cid_b", "cid_e"], "gen_y": ["cid_c", "cid_d"], "gen_z": ["cid_f"]}
    cid_2_n_examps = {"cid_a": 4, "cid_b": 6, "cid_c": 1, "cid_d": 1, "cid_e": 1, "cid_f": 1}

    split_gen.gen_strat_dist_plot_id(cid_2_n_examps, ekeys_pts, allocs, 1.0, 50, MARKER_HEIGHTS, 1.0, 1.0)
    split_gen.gen_strat_dist_plot_ood(penult_2_cids, ekeys_pts, allocs, 1.0, 50, MARKER_HEIGHTS, 1.0, 1.0)

    return drawn


def draw_strat_dist_transitions(dpath, monkeypatch, sparse_cutoffs):
    """Draw both strat-dist plots of the toy split, its draws having had `sparse_cutoffs`; {plot title: its subplots'
    transition positions}."""
    allocs = {pt: {**ALLOC, "sparse_cutoff": sparse_cutoff} for pt, sparse_cutoff in sparse_cutoffs.items()}
    return {title: transition_xs for title, (transition_xs, _) in draw_toy_strat_dists(dpath, monkeypatch, allocs).items()}


def test_strat_dist_transitions_sit_between_the_strata_above_their_draws_sparse_cutoff_and_those_at_or_under_it(tmp_path, monkeypatch) -> None:
    drawn = draw_strat_dist_transitions(tmp_path, monkeypatch, {"test_id": 4, "val_id": 1, "test_ood": 2, "val_ood": 2})

    # strata sit at x = 1, 2, ..., largest first
    # ID, upper: the trainval classes by their full count (b: 6, a: 4, c: 1, d: 1) -- one above the test draw's cutoff,
    # so the transition is between the first and the second; lower: the train classes by their trainval count
    # (b: 4, a: 3, c: 1) -- two above the val draw's
    assert drawn["Toy\nID Set Distributions"] == [1.5, 2.5]
    # OOD, upper: the genera by their classes (x: 3, y: 2, z: 1) -- one above the cutoff; lower: those with trainval
    # classes by these (x: 2, y: 2) -- none, so the transition is off the left end, before the first
    assert drawn["Toy\nOOD Set Distributions"] == [1.5, 0.5]


def test_strat_dist_transition_goes_to_the_right_end_when_every_stratum_is_above_the_sparse_cutoff(tmp_path, monkeypatch) -> None:
    drawn = draw_strat_dist_transitions(tmp_path, monkeypatch, dict.fromkeys(("val_id", "test_id", "val_ood", "test_ood"), 0))

    # past the last of each subplot's strata: 4 and 3 of them (ID), 3 and 2 (OOD)
    assert drawn == {"Toy\nID Set Distributions": [4.5, 3.5], "Toy\nOOD Set Distributions": [3.5, 2.5]}


def test_strat_dist_subplot_has_no_transition_when_its_set_was_not_sampled(tmp_path, monkeypatch) -> None:
    drawn = draw_strat_dist_transitions(tmp_path, monkeypatch, {"test_id": None, "val_id": 1, "test_ood": None, "val_ood": 2})

    # the upper (test) subplots go without; the lower (val) ones are still the sampler's
    assert drawn == {"Toy\nID Set Distributions": [None, 2.5], "Toy\nOOD Set Distributions": [None, 0.5]}


def test_strat_dist_legend_notes_are_those_of_the_allocations_their_subplots_show(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(split_gen, "alloc_legend_note", lambda alloc: alloc["n_draws"])  # a stand-in note: it tells the records apart
    allocs = {pt: {**ALLOC, "n_draws": n_draws} for pt, n_draws in (("test_id", 1), ("val_id", 2), ("test_ood", 3), ("val_ood", 4))}

    drawn = draw_toy_strat_dists(tmp_path, monkeypatch, allocs)

    # upper subplot: the test set's; lower: the val set's
    assert {title: legend_notes for title, (_, legend_notes) in drawn.items()} == {
        "Toy\nID Set Distributions": [1, 2], "Toy\nOOD Set Distributions": [3, 4],
    }


def test_legend_note_gives_the_draws_over_the_pools_units_then_the_allocation_fraction() -> None:
    note, locked = split_gen.alloc_legend_note({"n_draws": 14, "n_units": 150, "n_singles": 0, "alloc_frac": 0.07, "sparse_cutoff": 8})

    assert note == "$\\dfrac{D}{|U_r|} = \\dfrac{14}{150}$\n($f$ = 0.07)"  # both sides stacked
    assert not locked


def test_legend_note_counts_the_singletons_its_draw_set_aside_between_the_two() -> None:
    alloc = {"n_draws": 31262, "n_units": 414068, "n_singles": 1273, "alloc_frac": 0.07, "sparse_cutoff": 13}

    note, _ = split_gen.alloc_legend_note(alloc)
    note_one, _ = split_gen.alloc_legend_note({**alloc, "n_singles": 1})

    assert note == "$\\dfrac{D}{|U_r|} = \\dfrac{31{,}262}{414{,}068}$\n(+1,273 singletons)\n($f$ = 0.07)"
    assert note_one.split("\n")[1] == "(+1 singleton)"


def test_legend_note_of_a_set_that_was_not_sampled_is_locked() -> None:
    note, locked = split_gen.alloc_legend_note({"n_draws": 1764, "n_units": 8821, "n_singles": 0, "alloc_frac": 1764 / 11788, "sparse_cutoff": None})

    # the counts with their thousands marked off; the fraction, a share worked out rather than a setting, to its leading digits
    assert note == "$\\dfrac{D}{|U_r|} = \\dfrac{1{,}764}{8{,}821}$\n($f$ = 0.15)"
    assert locked


def legend_note_layouts(savefig_fig):
    """Per subplot of a split-distribution figure as it is saved: (its legend note's box, the note's lines of text,
    its lock icons, the subplot's legend, the renderer to measure them with), the figure laid out."""
    savefig_fig.canvas.draw()
    renderer = savefig_fig.canvas.get_renderer()
    layouts = []
    for ax in savefig_fig.axes:
        (note,) = [artist for artist in ax.get_children() if isinstance(artist, AnnotationBbox)]
        lines = [text for text in note.findobj(Text) if text.get_text()]
        layouts.append((note, lines, note.findobj(DrawingArea), ax.get_legend(), renderer))
    return layouts


def test_split_distribution_legend_notes_sit_under_their_subplots_legends(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot: its note's lines, how far the note's top is under the legend's bottom, and its right edge off the legend's (pixels)

    def savefig(*args, **kwargs):
        for note, lines, _, legend, renderer in legend_note_layouts(plt.gcf()):
            bbox_note, bbox_legend = note.get_window_extent(renderer), legend.get_window_extent(renderer)
            seen.append(([line.get_text() for line in lines], bbox_legend.y0 - bbox_note.y1, bbox_note.x1 - bbox_legend.x1))

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], [("upper\nnote", False), ("lower\nnote", False)],
                                      "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    assert [lines for lines, _, _ in seen] == [["upper", "note"], ["lower", "note"]]
    for _, gap, off_right in seen:
        assert 0 <= gap <= 7  # right under the legend: within a line of text (10 points at 50 dpi) of it
        assert off_right == pytest.approx(0, abs=1)  # flush with the legend's right edge


def test_split_distribution_locked_legend_note_has_a_lock_right_of_its_last_line(tmp_path, monkeypatch) -> None:
    seen = []  # per subplot, per lock icon of its note: (how far its left edge is right of the last line's text, whether it is level with that line)

    def savefig(*args, **kwargs):
        for _, lines, icons, _, renderer in legend_note_layouts(plt.gcf()):
            bbox_line = lines[-1].get_window_extent(renderer)
            seen.append([
                (bbox.x0 - bbox_line.x1, bbox_line.y0 - 1 <= (bbox.y0 + bbox.y1) / 2 <= bbox_line.y1 + 1)
                for bbox in (icon.get_window_extent(renderer) for icon in icons)
            ])

    monkeypatch.setattr(plt, "savefig", savefig)

    split_gen.plot_split_distribution([{"Full": (2, 1)}, {"TrainVal": (1, 1)}], [None, None], [("a\nlocked", True), ("a\nfree", False)],
                                      "title", "x", "y", tmp_path / "dist.png",
                                      plot_width=8.0, dpi=50, marker_heights=MARKER_HEIGHTS, marker_width=1.0, legend_marker_width=1.0)

    upper, lower = seen
    ((gap, level),) = upper  # the locked note: one lock
    assert gap >= 0 and level
    assert lower == []  # the other: none


def test_set_summary_table_opens_with_the_full_set(monkeypatch) -> None:
    tables = []  # the rows of each table drawn
    monkeypatch.setattr(split_gen, "render_set_summary_table", lambda data, **kwargs: tables.append(data))
    ekeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(ekeys_pts)

    split_gen.generate_set_summary_table(ekeys_pts, n_cids_total=4, title="title")

    # every class and every example of the split, ahead of the sets they are divided into (train first)
    assert [row[1:] for row in tables[0][:2]] == [["4 (100.00%)", "6 (100.00%)"], ["2 (50.00%)", "2 (33.33%)"]]


def draw_summary_tables(dpath, monkeypatch):
    """Draw both summary tables of a toy split into `dpath`; {file name: np[H, W] bool, True where its png is drawn
    on (not white)}."""
    monkeypatch.setitem(split_gen.DATASET_ALIAS2NAME, "toy", "Toy")
    monkeypatch.setattr(GenSplitDataManager, "dataset", "toy")
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", dpath)
    ekeys_pts = {
        "train": {("cid_a", 0), ("cid_b", 0)},
        "val_id": {("cid_a", 1)},
        "test_id": {("cid_b", 1)},
        "val_ood": {("cid_c", 0)},
        "test_ood": {("cid_d", 0)},
    }
    add_trainval(ekeys_pts)

    split_gen.generate_n_shot_table(build_nshot(ekeys_pts, SimpleNamespace(nst_names=["few", "many"], nst_seps=[1])), ekeys_pts)
    split_gen.generate_set_summary_table(ekeys_pts, n_cids_total=4, title="Title")

    return {fpath.name: (np.array(Image.open(fpath).convert("RGB")) < 255).any(axis=2) for fpath in sorted(dpath.iterdir())}


def test_summary_tables_are_cropped_to_the_table_and_its_title(tmp_path, monkeypatch) -> None:
    for name, drawn in draw_summary_tables(tmp_path, monkeypatch).items():
        rows, cols = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
        # the blank left of, right of, above and below what is drawn, in pixels: the same pad on every side
        margins = [cols[0], drawn.shape[1] - 1 - cols[-1], rows[0], drawn.shape[0] - 1 - rows[-1]]
        assert max(margins) - min(margins) <= 3, name


def test_summary_table_titles_sit_flush_with_the_tables_left_edge(tmp_path, monkeypatch) -> None:
    for name, drawn in draw_summary_tables(tmp_path, monkeypatch).items():
        rows = np.flatnonzero(drawn.any(axis=1))
        # the table's borders run its whole height, so the last blank band going down is the one between the title and the table
        idx_gap = np.flatnonzero(np.diff(rows) > 1)[-1]
        x_title = np.flatnonzero(drawn[: rows[idx_gap] + 1].any(axis=0))[0]
        x_table = np.flatnonzero(drawn[rows[idx_gap + 1] :].any(axis=0))[0]
        assert abs(int(x_title) - int(x_table)) <= 3, name


def test_summary_table_title_keeps_its_distance_from_the_table_whatever_the_tables_height(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", tmp_path)
    gaps = []  # per table drawn, the blank band between its title and the table, in pixels

    for n_rows in (1, 12):
        split_gen.render_set_summary_table(labels_cols=["A", "B"], data=[["1", "2"]] * n_rows, title="Title")
        drawn = (np.array(Image.open(tmp_path / "summary_sets.png").convert("RGB")) < 255).any(axis=2)
        gaps.append(int(np.diff(np.flatnonzero(drawn.any(axis=1))).max()) - 1)  # the one band: title and table are each unbroken

    assert abs(gaps[0] - gaps[1]) <= 1
