"""
python -m pytest tests/unit/test_regen_split_figs.py
"""

from collections import Counter
import sys
from types import SimpleNamespace

import pytest

from preprocessing.common.split_gen import (
    GenSplitDataManager,
    add_trainval,
    build_data_indexes,
    build_global_cid2enc,
    build_nshot,
    build_penult_2_cids,
    save_split,
)
from tools import regen_split_figs
from utils.utils import load_pickle, save_pickle


PARTITIONS = ("train", "val_id", "test_id", "val_ood", "test_ood")


def _class_counts(ekeys_pts):
    """{partition: {cid: n examples}} -- all the figures take off the example keys."""
    return {pt: Counter(cid for cid, _ in ekeys) for pt, ekeys in ekeys_pts.items()}


@pytest.fixture()
def generated(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A toy split as split generation leaves it on disk (split.pkl + class_data.pkl), with the inputs generation
    drew its figures from."""
    # a class's example indices are spread over the partitions, as generation draws them
    ekeys_pts = {
        "train": {("sp_a", 4), ("sp_a", 0), ("sp_b", 2), ("sp_c", 0)},
        "val_id": {("sp_a", 1)},
        "test_id": {("sp_a", 3), ("sp_b", 0), ("sp_d", 1)},  # sp_d: ID test took an example before OOD val took the class
        "val_ood": {("sp_d", 0), ("sp_d", 2)},
        "test_ood": {("sp_e", 0), ("sp_e", 1)},
    }
    add_trainval(ekeys_pts)
    img_ptrs = {}
    for pt in PARTITIONS:
        for cid, examp_idx in ekeys_pts[pt]:
            img_ptrs.setdefault(cid, {})[examp_idx] = f"{cid}/{examp_idx}.jpg"
    # sp_f has no images: generation leaves such a class out of the split
    cid_2_penult = {"sp_a": "gen_y", "sp_b": "gen_x", "sp_c": "gen_y", "sp_d": "gen_z", "sp_e": "gen_x", "sp_f": "gen_z"}
    cids = sorted(img_ptrs)
    nshot = build_nshot(ekeys_pts, SimpleNamespace(nst_names=["few", "many"], nst_seps=[1]))

    dpath_metadata = tmp_path / "metadata" / "cub"
    dpath_split = dpath_metadata / "splits" / "toy_split"
    cid2enc = build_global_cid2enc(ekeys_pts)
    ekey2meta = {ekey: None for pt in PARTITIONS for ekey in ekeys_pts[pt]}
    data_indexes = build_data_indexes(ekeys_pts, img_ptrs, cid2enc, ekey2meta)
    allocs = {  # one allocation record per eval partition, each its own
        pt: {"n_draws": n_draws, "n_units": 10 * n_draws, "n_singles": n_draws, "alloc_frac": 0.1, "sparse_cutoff": sparse_cutoff}
        for n_draws, (pt, sparse_cutoff) in enumerate((("val_id", 3), ("test_id", 5), ("val_ood", 2), ("test_ood", None)), start=1)
    }
    save_split(data_indexes, {enc: cid for cid, enc in cid2enc.items()}, nshot, {}, {}, allocs, dpath_split)
    save_pickle({cid: {"genus": penult} for cid, penult in cid_2_penult.items()}, dpath_metadata / "class_data.pkl")

    monkeypatch.setitem(regen_split_figs.paths, "metadata", {"cub": dpath_metadata})
    monkeypatch.setattr(regen_split_figs, "get_config_splits", lambda: SimpleNamespace(split="toy_split"))
    # the tool points the manager at its split: restored after the test
    monkeypatch.setattr(GenSplitDataManager, "dataset", None)
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", None)

    return SimpleNamespace(
        dpath_split=dpath_split,
        cids=cids,
        ekeys_pts=ekeys_pts,
        penult_2_cids=build_penult_2_cids(cids, cid_2_penult),
        cid_2_n_examps={cid: len(img_ptrs[cid]) for cid in cids},
        nshot=nshot,
        allocs=allocs,
    )


def test_split_ekeys_reads_back_each_partitions_per_class_example_counts(generated) -> None:
    ekeys_pts, cid_2_n_examps = regen_split_figs.split_ekeys(load_pickle(generated.dpath_split / "split.pkl"))

    assert _class_counts(ekeys_pts) == _class_counts(generated.ekeys_pts)
    assert cid_2_n_examps == generated.cid_2_n_examps
    # an example keeps a key of its own: the figures take unions of the partitions
    assert len(set().union(*(ekeys_pts[pt] for pt in PARTITIONS))) == sum(len(ekeys_pts[pt]) for pt in PARTITIONS)


def test_regen_draws_from_the_inputs_generation_drew_the_figures_from(generated, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(regen_split_figs, "generate_figures", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["regen_split_figs", "cub"])

    regen_split_figs.main()

    [(cids, ekeys_pts, penult_2_cids, cid_2_n_examps, nshot, allocs)] = calls
    assert cids == generated.cids
    assert _class_counts(ekeys_pts) == _class_counts(generated.ekeys_pts)
    # in generation's order too: the OOD plots break their ties by it
    assert list(penult_2_cids.items()) == list(generated.penult_2_cids.items())
    assert cid_2_n_examps == generated.cid_2_n_examps
    assert nshot == generated.nshot
    assert allocs == generated.allocs
    # drawn as the dataset's, beside the split.pkl they were read from
    assert GenSplitDataManager.dataset == "cub"
    assert GenSplitDataManager.dpath_figs == generated.dpath_split / "figures"


@pytest.mark.parametrize("argv, datasets", [([], ["ds_a", "ds_b"]), (["ds_b"], ["ds_b"])])
def test_regen_split_figs_covers_the_named_dataset_or_every_dataset(monkeypatch, argv, datasets) -> None:
    monkeypatch.setitem(regen_split_figs.paths, "metadata", {"ds_a": None, "ds_b": None})
    calls = []
    monkeypatch.setattr(regen_split_figs, "regen_split_figs", calls.append)
    monkeypatch.setattr(sys, "argv", ["regen_split_figs", *argv])

    regen_split_figs.main()

    assert calls == datasets


def test_regen_split_figs_takes_at_most_one_dataset(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["regen_split_figs", "ds_a", "ds_b"])

    with pytest.raises(SystemExit, match="usage"):
        regen_split_figs.main()
