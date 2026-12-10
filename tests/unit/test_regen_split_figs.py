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


def _class_counts(skeys_pts):
    """{partition: {cid: n samples}} -- all the figures take off the sample keys."""
    return {pt: Counter(cid for cid, _ in skeys) for pt, skeys in skeys_pts.items()}


@pytest.fixture()
def generated(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A toy split as split generation leaves it on disk (split.pkl + class_data.pkl), with the inputs generation
    drew its figures from."""
    # a class's sample indices are spread over the partitions, as generation draws them
    skeys_pts = {
        "train": {("sp_a", 4), ("sp_a", 0), ("sp_b", 2), ("sp_c", 0)},
        "val_id": {("sp_a", 1)},
        "test_id": {("sp_a", 3), ("sp_b", 0), ("sp_d", 1)},  # sp_d: ID test took a sample before OOD val took the class
        "val_ood": {("sp_d", 0), ("sp_d", 2)},
        "test_ood": {("sp_e", 0), ("sp_e", 1)},
    }
    add_trainval(skeys_pts)
    img_ptrs = {}
    for pt in PARTITIONS:
        for cid, samp_idx in skeys_pts[pt]:
            img_ptrs.setdefault(cid, {})[samp_idx] = f"{cid}/{samp_idx}.jpg"
    # sp_f has no images: generation leaves such a class out of the split
    cid_2_penult = {"sp_a": "gen_y", "sp_b": "gen_x", "sp_c": "gen_y", "sp_d": "gen_z", "sp_e": "gen_x", "sp_f": "gen_z"}
    cids = sorted(img_ptrs)
    nshot = build_nshot(skeys_pts, SimpleNamespace(nst_names=["few", "many"], nst_seps=[1]))

    dpath_metadata = tmp_path / "metadata" / "cub"
    dpath_split = dpath_metadata / "splits" / "toy_split"
    cid2enc = build_global_cid2enc(skeys_pts)
    skey2meta = {skey: None for pt in PARTITIONS for skey in skeys_pts[pt]}
    data_indexes = build_data_indexes(skeys_pts, img_ptrs, cid2enc, skey2meta)
    save_split(data_indexes, {enc: cid for cid, enc in cid2enc.items()}, nshot, {}, {}, dpath_split)
    save_pickle({cid: {"genus": penult} for cid, penult in cid_2_penult.items()}, dpath_metadata / "class_data.pkl")

    monkeypatch.setitem(regen_split_figs.paths, "metadata", {"cub": dpath_metadata})
    monkeypatch.setattr(regen_split_figs, "get_config_splits", lambda: SimpleNamespace(split="toy_split"))
    # the tool points the manager at its split: restored after the test
    monkeypatch.setattr(GenSplitDataManager, "dataset", None)
    monkeypatch.setattr(GenSplitDataManager, "dpath_figs", None)

    return SimpleNamespace(
        dpath_split=dpath_split,
        cids=cids,
        skeys_pts=skeys_pts,
        penult_2_cids=build_penult_2_cids(cids, cid_2_penult),
        cid_2_n_samps={cid: len(img_ptrs[cid]) for cid in cids},
        nshot=nshot,
    )


def test_split_skeys_reads_back_each_partitions_per_class_sample_counts(generated) -> None:
    skeys_pts, cid_2_n_samps = regen_split_figs.split_skeys(load_pickle(generated.dpath_split / "split.pkl"))

    assert _class_counts(skeys_pts) == _class_counts(generated.skeys_pts)
    assert cid_2_n_samps == generated.cid_2_n_samps
    # a sample keeps a key of its own: the figures take unions of the partitions
    assert len(set().union(*(skeys_pts[pt] for pt in PARTITIONS))) == sum(len(skeys_pts[pt]) for pt in PARTITIONS)


def test_regen_draws_from_the_inputs_generation_drew_the_figures_from(generated, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(regen_split_figs, "generate_figures", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["regen_split_figs", "cub"])

    regen_split_figs.main()

    [(cids, skeys_pts, penult_2_cids, cid_2_n_samps, nshot)] = calls
    assert cids == generated.cids
    assert _class_counts(skeys_pts) == _class_counts(generated.skeys_pts)
    # in generation's order too: the OOD plots break their ties by it
    assert list(penult_2_cids.items()) == list(generated.penult_2_cids.items())
    assert cid_2_n_samps == generated.cid_2_n_samps
    assert nshot == generated.nshot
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
