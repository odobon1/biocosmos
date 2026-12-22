"""
python -m pytest tests/unit/test_phylo_targets.py

PhyloVCV target math on a tiny synthetic tree, per kernel: bm (the cosine-normalized
Brownian VCV; beta inert), and laplace / ou (exp decay in the kernel's tree metric --
sqrt-patristic / patristic -- normalized by the pair-probability-frequency-weighted
avg_dist: absent classes excluded, same-class d=0 pairs included; sharpened by beta).
"""

from io import StringIO

import numpy as np
import pytest
import torch
from Bio import Phylo

import utils.phylo as phylo_mod
import utils.rank_encs as rank_encs_mod
from utils.imb import _pair_prob_freqs


BETA = 2.0
BATCH_SIZE = 4
# non-ultrametric tree: depths a=2, b=3, c=4; MRCA(a, b) at depth 1, (a, c) and (b, c) split at the root;
# patristic (a,b)=3, (a,c)=6, (b,c)=7
NEWICK = "((a:1, b:2):1, c:4);"
PATRISTIC = np.array([
    [0.0, 3.0, 6.0],
    [3.0, 0.0, 7.0],
    [6.0, 7.0, 0.0],
])
# the tree metric each exp-decay kernel decays in
KERNEL_DISTS = {"laplace": np.sqrt(PATRISTIC), "ou": PATRISTIC}
# bm: C_ab / sqrt(C_aa * C_bb) on the VCV C = [[2, 1, 0], [1, 3, 0], [0, 0, 4]]
BM_TARGS = np.array([
    [1.0, 1.0 / np.sqrt(6.0), 0.0],
    [1.0 / np.sqrt(6.0), 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
# class c (enc 2) absent from the train partition -> excluded from avg_dist
COUNTS = [2.0, 1.0, float("nan")]
ENC2CID = {0: "a", 1: "b", 2: "c"}


class FakeSplit:
    def __init__(self):
        self.enc2cid = ENC2CID
        self.class_counts = {"train": np.array(COUNTS)}


@pytest.fixture(params=["bm", "laplace", "ou"])
def kernel(request):
    return request.param


@pytest.fixture()
def vcv(monkeypatch, kernel):
    tree = Phylo.read(StringIO(NEWICK), "newick")
    monkeypatch.setattr(phylo_mod, "get_tree", lambda dataset: tree)
    monkeypatch.setattr(phylo_mod, "load_split", lambda dataset, split: FakeSplit())
    return phylo_mod.PhyloVCV(dataset="cub", split="main7", train_pt="train", batch_size=BATCH_SIZE, kernel=kernel, beta=BETA)


def test_targets_match_formula(vcv, kernel):
    if kernel == "bm":
        expected = BM_TARGS
    else:
        dists = KERNEL_DISTS[kernel]
        # avg_dist over the present classes (a, b) only, weighted by their pair probabilities over the
        # full (ordered-pair) matrix: (a, b) and (b, a) are separate cells, as in the BxB batch matrix
        counts = torch.tensor(COUNTS, dtype=torch.float64)
        pair_freqs = _pair_prob_freqs(counts, torch.tensor([0, 1]), BATCH_SIZE).numpy()
        avg_dist = (pair_freqs * dists[:2, :2]).sum() / pair_freqs.sum()
        expected = np.exp(-BETA * dists / avg_dist)

    idxs = [vcv._cid_to_idx[cid] for cid in ("a", "b", "c")]
    np.testing.assert_allclose(vcv.targs[np.ix_(idxs, idxs)], expected)


def test_targets_unit_diagonal(vcv):
    np.testing.assert_array_equal(np.diag(vcv.targs), 1.0)


def _patch_taxonomy(monkeypatch, cids):
    """A one-rank taxonomy over `cids` (each class its own species) in place of the dataset's metadata pickles;
    returns the rank-encoding vector of each class."""
    class_data = {cid: {"species": cid} for cid in cids}
    rank_maps = {"species": {cid: enc for enc, cid in enumerate(cids)}}
    monkeypatch.setattr(rank_encs_mod, "load_pickle", lambda path: {"class_data.pkl": class_data, "rank_encs.pkl": rank_maps}[path.name])
    return {cid: [enc] for cid, enc in rank_maps["species"].items()}


def test_tax_shuffle_hands_every_class_another_classs_position(monkeypatch):
    # ht.shuffle on a tax target: a permutation of the classes over the taxonomy's positions -- every position still
    # held once -- that a seed fixes
    cids = "fbdace"
    own = _patch_taxonomy(monkeypatch, cids)

    shuffled = rank_encs_mod.shuffle_rank_encs("cub", seed=3)

    assert shuffled.keys() == own.keys() and sorted(shuffled.values()) == sorted(own.values())
    assert shuffled != own
    assert rank_encs_mod.shuffle_rank_encs("cub", seed=3) == shuffled
    assert rank_encs_mod.shuffle_rank_encs("cub", seed=4) != shuffled


def test_shuffle_scrambles_the_taxonomy_as_it_scrambles_the_tips(monkeypatch):
    # under one seed, ht.shuffle hands a class the tip (phylo) and the taxonomy position (tax) of the same other
    # class, so a tax and a phylo target stay each other's counterpart when shuffled
    cids = "abcdef"
    tree = Phylo.read(StringIO("(((a:1, b:1):1, (c:1, d:1):1):1, (e:1, f:1):2);"), "newick")
    monkeypatch.setattr(phylo_mod, "get_tree", lambda dataset: tree)
    own = _patch_taxonomy(monkeypatch, cids)
    kwargs = dict(dataset="cub", split="main7", train_pt="train", batch_size=BATCH_SIZE, kernel="bm", beta=BETA)

    plain = phylo_mod.PhyloVCV(**kwargs)
    shuffled = phylo_mod.PhyloVCV(**kwargs, shuffle=True, seed=3)
    tax_shuffled = rank_encs_mod.shuffle_rank_encs("cub", seed=3)

    tip_of = {idx: cid for cid, idx in plain._cid_to_idx.items()}  # target-matrix row -> the class whose tip it is
    assert shuffled._cid_to_idx != plain._cid_to_idx
    for cid in cids:
        assert tax_shuffled[cid] == own[tip_of[shuffled._cid_to_idx[cid]]]


def test_a_class_on_two_tips_fails(monkeypatch):
    # the VCV is indexed by class id: both tips of a class would be written into its one row, and its variance
    # (the diagonal) would take their shared depth on top of its own
    tree = Phylo.read(StringIO("((a:1, a:2):1, c:4);"), "newick")
    monkeypatch.setattr(phylo_mod, "get_tree", lambda dataset: tree)

    with pytest.raises(ValueError, match="class a on two tips"):
        phylo_mod.PhyloVCV(dataset="cub", split="main7", train_pt="train", batch_size=BATCH_SIZE, kernel="bm", beta=BETA)
