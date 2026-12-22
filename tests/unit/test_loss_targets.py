import importlib
import math
import sys
import types

import numpy as np
import pytest
import torch


def import_loss_module():
    fake_phylo = types.ModuleType("utils.phylo")

    class DummyPhyloVCV:
        def __init__(self, dataset: str, split: str, train_pt: str, batch_size: int, kernel: str, beta: float,
                     shuffle: bool = False, seed: int | None = None) -> None:
            self.dataset = dataset

        def get_targs_batch(self, targ_data_b):
            size = len(targ_data_b)
            return torch.full((size, size), 0.25)

    fake_phylo.PhyloVCV = DummyPhyloVCV
    sys.modules["utils.phylo"] = fake_phylo
    sys.modules.pop("utils.loss", None)
    return importlib.import_module("utils.loss")


def test_compute_targs_iw_is_identity() -> None:
    loss_mod = import_loss_module()

    targs = loss_mod.compute_targs_iw(3)

    assert torch.equal(targs, torch.eye(3))


def test_compute_targs_sw_marks_matching_classes() -> None:
    loss_mod = import_loss_module()

    targs = loss_mod.compute_targs_sw(torch.tensor([0, 1, 0]))

    expected = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
        ]
    )
    assert torch.equal(targs, expected)


def test_compute_targs_tax_uses_rank_distances() -> None:
    # the bm kernel on the taxonomy's unit-length rank tree: the shared leading ranks over the tree depth
    loss_mod = import_loss_module()
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel="bm", beta=1.0, shuffle=False, seed=None)
    targ_data = [
        {"rank_encs": [10, 100]},
        {"rank_encs": [10, 200]},
        {"rank_encs": [20, 300]},
    ]

    targs = loss_mod.compute_targs_tax(targ_data)

    expected = torch.tensor(
        [
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert torch.equal(targs, expected)


def test_compute_targs_tax_normalizes_by_tree_depth() -> None:
    loss_mod = import_loss_module()
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel="bm", beta=1.0, shuffle=False, seed=None)
    targ_data = [
        {"rank_encs": [1, 10, 100, 1000]},
        {"rank_encs": [1, 10, 100, 2000]},  # diverges only at the deepest rank -> rank_dist 1
        {"rank_encs": [2, 20, 200, 3000]},  # diverges at the root -> rank_dist R (== 4)
    ]

    targs = loss_mod.compute_targs_tax(targ_data)

    expected = torch.tensor(
        [
            [1.00, 0.75, 0.0],
            [0.75, 1.00, 0.0],
            [0.00, 0.00, 1.0],
        ]
    )
    assert torch.equal(targs, expected)


TAX_TARG_DATA = [  # rank_dist 1 (deepest rank), 2 and R = 3 (top rank) from the first
    {"rank_encs": [1, 10, 100], "dataset": "cub"},
    {"rank_encs": [1, 10, 200], "dataset": "cub"},
    {"rank_encs": [1, 20, 300], "dataset": "cub"},
    {"rank_encs": [2, 30, 400], "dataset": "cub"},
]
TAX_RANK_DISTS = torch.tensor([[0, 1, 2, 3], [1, 0, 2, 3], [2, 2, 0, 3], [3, 3, 3, 0]])
TAX_METRICS = {"ou": lambda patristic: patristic, "laplace": torch.sqrt}  # the exp-decay kernels' tree metric d


@pytest.mark.parametrize("kernel", ["ou", "laplace"])
def test_compute_targs_tax_exp_kernels_decay_in_the_rank_tree_metric(monkeypatch: pytest.MonkeyPatch, kernel: str) -> None:
    # exp(-beta * d / avg_dist) over the unit-length rank tree, where a pair's patristic distance is 2 * rank_dist:
    # d the distance itself (ou) or its square root (laplace), in units of the dataset's average pair distance
    loss_mod = import_loss_module()
    beta, avg_dist = 1.7, 2.5
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel=kernel, beta=beta, shuffle=False, seed=None)
    monkeypatch.setattr(loss_mod, "get_tax_avg_dist", lambda dataset: avg_dist)

    targs = loss_mod.compute_targs_tax(TAX_TARG_DATA)

    torch.testing.assert_close(targs, torch.exp(-beta * TAX_METRICS[kernel](2.0 * TAX_RANK_DISTS) / avg_dist))
    assert torch.equal(targs.diagonal(), torch.ones(4))


def test_tax_shuffle_scores_each_class_at_the_taxonomy_position_it_is_handed(monkeypatch: pytest.MonkeyPatch) -> None:
    # ht.shuffle: a class's examples are scored as the class whose taxonomy position it was handed -- their own rank
    # vectors go unread -- so a batch's target matrix is the unshuffled one of the handed positions
    loss_mod = import_loss_module()
    own = {cid: td["rank_encs"] for cid, td in zip("abcd", TAX_TARG_DATA)}
    handed = {"a": own["c"], "b": own["a"], "c": own["d"], "d": own["b"]}
    monkeypatch.setattr(loss_mod, "shuffle_rank_encs", lambda dataset, seed: handed)
    cids = ["a", "b", "c", "d", "b"]

    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel="bm", beta=1.0, shuffle=True, seed=5)
    shuffled = loss_mod.compute_targs_tax([{"rank_encs": own[cid], "cid": cid, "dataset": "cub"} for cid in cids])
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel="bm", beta=1.0, shuffle=False, seed=5)
    plain_handed = loss_mod.compute_targs_tax([{"rank_encs": handed[cid]} for cid in cids])
    plain_own = loss_mod.compute_targs_tax([{"rank_encs": own[cid]} for cid in cids])

    assert torch.equal(shuffled, plain_handed)
    assert not torch.equal(shuffled, plain_own)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("kernel", ["bm", "ou", "laplace"])
def test_tax_targ_blocks_tile_the_full_batch_matrix(monkeypatch: pytest.MonkeyPatch, kernel: str, shuffle: bool) -> None:
    # the tiled loss's row-blocks are the full-batch matrix's rows, whichever kernel shapes it, shuffled or not
    loss_mod = import_loss_module()
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel=kernel, beta=0.6, shuffle=shuffle, seed=5)
    monkeypatch.setattr(loss_mod, "get_tax_avg_dist", lambda dataset: 3.2)
    g = torch.Generator().manual_seed(0)
    B, K = 10, 6
    rank_encs_cls = torch.randint(0, 3, (K, 4), generator=g).tolist()
    monkeypatch.setattr(loss_mod, "shuffle_rank_encs", lambda dataset, seed: {f"c{k}": rank_encs_cls[(k + 1) % K] for k in range(K)})
    targ_data = [{"rank_encs": rank_encs_cls[k], "cid": f"c{k}", "dataset": "cub"} for k in torch.randint(0, K, (B,), generator=g).tolist()]

    full = loss_mod.compute_targets("tax", B, None, targ_data, "cpu")
    targ_block = loss_mod.make_targ_block_fn("tax", None, targ_data, B, torch.device("cpu"))

    assert torch.equal(torch.cat([targ_block(rs, min(rs + 4, B)) for rs in range(0, B, 4)]), full)


@pytest.mark.parametrize("shuffle", [False, True])
def test_tax_avg_dist_is_the_expected_distance_of_a_sampled_batch_pair(monkeypatch: pytest.MonkeyPatch, shuffle: bool) -> None:
    # the exp-decay kernels' normalizer: the mean tree metric over a batch's B x B ordered slot pairs under uniform
    # without-replacement sampling from the train partition -- 1/B of them an example against itself (d = 0), the
    # rest two distinct examples, of classes (a, b) with probability n_a * n_b / (N * (N - 1)) for a != b. A class
    # absent from the partition (NaN count) takes no part. One value per (kernel, batch size) the run is set to,
    # and the unshuffled taxonomy's under ht.shuffle too: the shuffle scrambles the classes over a kernel left as built
    loss_mod = import_loss_module()
    counts = {"a": 6.0, "b": 3.0, "c": 2.0, "d": float("nan"), "e": 5.0}
    rank_encs = {"a": [1, 10, 100], "b": [1, 10, 200], "c": [1, 20, 300], "d": [1, 20, 400], "e": [2, 30, 500]}
    rank_dist = {("a", "b"): 1, ("a", "c"): 2, ("b", "c"): 2, ("a", "e"): 3, ("b", "e"): 3, ("c", "e"): 3}

    class FakeSplit:
        enc2cid = dict(enumerate(counts))
        class_counts = {"train": np.array(list(counts.values()))}

    monkeypatch.setattr(loss_mod, "load_split", lambda dataset, split: FakeSplit())
    monkeypatch.setattr(loss_mod, "compute_rank_encs", lambda dataset, cids: [rank_encs[cid] for cid in cids])

    N = sum(n for n in counts.values() if not math.isnan(n))
    for kernel in ("ou", "laplace"):
        for B in (4, 9):
            loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=B, kernel=kernel, beta=1.0, shuffle=shuffle, seed=5)
            expected = (B - 1) / B * sum(
                2 * counts[a] * counts[b] / (N * (N - 1)) * TAX_METRICS[kernel](torch.tensor(2.0 * rd)).item()
                for (a, b), rd in rank_dist.items()  # each unordered class pair stands for both orders
            )
            assert loss_mod.get_tax_avg_dist("cub") == pytest.approx(expected)


def test_compute_targs_phylo_delegates_to_phylo_matrix() -> None:
    loss_mod = import_loss_module()
    loss_mod.configure_htargs(split="main7", train_pt="train", batch_size=4, kernel="laplace", beta=1.0, shuffle=False, seed=None)

    targs = loss_mod.compute_targs_phylo([{"cid": "a", "dataset": "cub"}, {"cid": "b", "dataset": "cub"}])

    assert torch.equal(targs, torch.full((2, 2), 0.25))


def _spec(tsm_type, sm_scale):
    return {"targ": "phylo", "xnce": {"tsm": {"type": tsm_type, "sm-scale": sm_scale}}}


def _infonce(loss_mod, specs, clamp=True):
    """An InfoNCE criterion over explicit (weight, target spec) pairs (Criterion.targ_specs)."""
    crit = loss_mod.InfoNCECriterion.__new__(loss_mod.InfoNCECriterion)  # bypass build_wting (no dataset needed)
    crit.cfg = {"logits": {"scalars": {"scale": {"clamp": clamp}}}}
    crit.targ_specs = specs
    return crit


def test_targ_dist_is_q_for_bce_and_the_tsm_row_transform_for_infonce() -> None:
    # the target distribution Y a criterion trains against: the BCE family scores each pair against
    # its own target, InfoNCE against Q row-normalized (linear tsm) or row-softmaxed (softmax tsm) --
    # the pinned scales at the (clamped) live logit scale, a numeric sm-scale as a constant
    loss_mod = import_loss_module()
    Q = torch.tensor([[1.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.0]])
    logit_scale = torch.tensor(5.0)  # exp(5) > 100, so the clamped pinned scale reads 100

    bce = loss_mod.BCECriterion.__new__(loss_mod.BCECriterion)
    bce.targ_specs = [(1.0, {"targ": "phylo"})]
    assert torch.equal(bce.targ_dist([Q], [logit_scale]), Q)

    Qd = Q.double()  # InfoNCE's tsm solves in float64 (InfoNCECriterion._tsm), so Y comes back there
    Y = _infonce(loss_mod, [(1.0, _spec("linear", "pinned"))]).targ_dist([Q], [logit_scale])
    assert torch.allclose(Y, Qd / Qd.sum(dim=1, keepdim=True))  # rows sum to 1, zeros stay zero
    Y = _infonce(loss_mod, [(1.0, _spec("softmax", "pinned"))]).targ_dist([Q], [logit_scale])
    assert torch.allclose(Y, torch.softmax(2 * Qd * 100.0, dim=1))
    Y = _infonce(loss_mod, [(1.0, _spec("softmax", "pinned1"))], clamp=False).targ_dist([Q], [logit_scale])
    assert torch.allclose(Y, torch.softmax(Qd * torch.exp(logit_scale), dim=1))
    Y = _infonce(loss_mod, [(1.0, _spec("softmax", 3.0))]).targ_dist([Q], [logit_scale])
    assert torch.allclose(Y, torch.softmax(Qd * 3.0, dim=1))


def test_softmax_tsm_keeps_full_support_at_the_base_model_scales() -> None:
    # the softmax tsm's negatives reach exp(-2 alpha), which flushes to exact zero in float32 from
    # alpha ~ 50.6 -- past the scales a run starts from under scale.init null (clip-vitb16 ~100,
    # siglip-vitb16 ~117.3). Solving in float64 keeps them, which is what holds the row-wise
    # target-implied scale bound finite: scale_req = 0.5 log(max Y / min Y) = alpha (max_j Q_ij -
    # min_j Q_ij), the pinned target being exactly reachable at the scale that built it
    loss_mod = import_loss_module()
    enc = torch.arange(6) // 2
    Q = (enc[:, None] == enc[None, :]).float()  # mp-like 0/1, so the log range is the full 2 alpha
    for alpha in (30.0, 100.0, 117.3):
        logit_scale = torch.tensor(math.log(alpha))
        Y = _infonce(loss_mod, [(1.0, _spec("softmax", "pinned"))], clamp=False).targ_dist([Q], [logit_scale])
        assert Y.dtype == torch.float64
        assert (Y > 0).all(), alpha  # float32 flushes every negative to exactly zero above ~50.6
        scale_req = 0.5 * torch.log(Y.amax(dim=1) / Y.amin(dim=1))
        assert torch.isfinite(scale_req).all(), alpha
        expected = torch.exp(logit_scale).double() * (Q.double().amax(dim=1) - Q.double().amin(dim=1))
        torch.testing.assert_close(scale_req, expected)


def test_targ_dist_blends_each_spec_under_its_own_tsm() -> None:
    # a blend maps every spec's Q through ITS tsm first, then mixes the distributions: Y = sum_k w_k tsm_k(Q_k);
    # the blended membership matrix (targ_memb) mixes the raw Q's instead
    loss_mod = import_loss_module()
    Q1 = torch.tensor([[1.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 1.0]])
    Q2 = torch.eye(3)
    logit_scale = torch.tensor(1.0)
    specs = loss_mod.targ_specs(0.3, _spec("linear", "pinned"), _spec("softmax", 3.0))
    assert [w for w, _ in specs] == [0.7, 0.3]
    crit = _infonce(loss_mod, specs)
    Y = crit.targ_dist([Q1, Q2], [logit_scale] * 2)
    Q1d, Q2d = Q1.double(), Q2.double()  # the tsm's float64 (InfoNCECriterion._tsm); targ_memb keeps Q's dtype
    assert torch.allclose(Y, 0.7 * Q1d / Q1d.sum(dim=1, keepdim=True) + 0.3 * torch.softmax(Q2d * 3.0, dim=1))
    assert torch.allclose(crit.targ_memb([Q1, Q2]), 0.7 * Q1 + 0.3 * Q2)
    # a lone spec is at full weight, so its blend is the matrix itself -- returned as-is, not copied
    assert _infonce(loss_mod, [(1.0, _spec("linear", "pinned"))]).targ_memb([Q1]) is Q1


def test_targ_specs_drop_zero_weight_specs() -> None:
    loss_mod = import_loss_module()
    s1, s2 = _spec("linear", "pinned"), _spec("softmax", "pinned")
    assert loss_mod.targ_specs(0.0, s1, s2) == [(1.0, s1)]
    assert loss_mod.targ_specs(1.0, s1, s2) == [(1.0, s2)]
    assert loss_mod.targ_specs(0.25, s1, s2) == [(0.75, s1), (0.25, s2)]
