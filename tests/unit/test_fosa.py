"""Dense FOSA against two or four explicit masked-vector losses and their gradients."""
import math

import pytest
import torch
import torch.nn.functional as F

from utils.head import gen_masks
from utils.loss import BCECriterion, fosa_block, fosa_full_batch


SIM_TYPES = ("dot", "cos", "wtd-cos", "mass-scaled", "rms-scaled")
TARGETS = (1., 0., .5, .5)


def _criterion(sim_type="dot", weighting=None, orth=True):
    crit = BCECriterion.__new__(BCECriterion)  # no dataset needed for a single unweighted target
    crit.cfg = {
        "bce": {"fosa": True},
        "logits": {"scalars": {"scale": {"clamp": False}}},
    }
    crit.fosa = {
        "sharpness": 13.0, "offset-root": 0.2, "offset-tips": 0.05,
        "sim-type": sim_type, "loss-weighting": weighting, "orth": orth,
    }
    crit.targ_specs = [(1.0, {"targ": "mp"})]
    crit.device = torch.device("cpu")
    return crit


def test_masks_shift_the_transition_without_hardening_endpoints():
    q = torch.tensor([[0.0, 0.5, 1.0]])
    pos, neg = gen_masks(9, q, sharpness=8.0, offset_root=0.25, offset_tips=0.25)
    assert neg.shape == (1, 3, 9)
    torch.testing.assert_close(pos + neg, torch.ones_like(neg))
    torch.testing.assert_close(neg[0, range(3), [2, 4, 6]], torch.full((3,), 0.5))
    assert torch.all(neg.diff(dim=-1) > 0)
    assert torch.all(neg.diff(dim=1) < 0)


def test_negative_offsets_put_mask_centers_outside_the_embedding():
    q = torch.tensor([[0.0, 0.5, 1.0]])
    pos, neg = gen_masks(9, q, sharpness=8.0, offset_root=-0.25, offset_tips=-0.25)
    torch.testing.assert_close(pos + neg, torch.ones_like(neg))
    # Centers sit at -0.25, 0.5 and 1.25. Only the middle one lands on a dimension.
    torch.testing.assert_close(neg[0, 1, 4], torch.tensor(0.5))
    assert torch.all(neg[0, 0] > 0.5) and torch.all(neg[0, 2] < 0.5)
    torch.testing.assert_close(neg[0, 0, 0], torch.sigmoid(torch.tensor(8.0 * 0.25 / 1.5)))


@pytest.mark.parametrize("sharpness,root,tips", [(0, 0, 0), (5, 0.4, 0.6)])
def test_invalid_masks(sharpness, root, tips):
    with pytest.raises(ValueError):
        gen_masks(4, torch.ones(1, 1), sharpness, root, tips)


@pytest.mark.parametrize("sim_type", SIM_TYPES)
@pytest.mark.parametrize("weighting", [None, "mass", "rms"])
@pytest.mark.parametrize("orth", [True, False])
def test_rectangular_block_matches_explicit_terms_and_gradients(sim_type, weighting, orth):
    g = torch.Generator().manual_seed(23)
    raw = [torch.randn(n, 17, dtype=torch.float64, generator=g, requires_grad=True) for n in (3, 5)]
    log_scale = torch.tensor(math.log(14.0), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(-1.3, dtype=torch.float64, requires_grad=True)
    q = torch.rand(3, 5, generator=g, dtype=torch.float64)
    q[0, :3] = torch.tensor([0.0, 0.5, 1.0])

    head_calls = []

    def head(s, clamp, center):
        assert not clamp and center is None
        head_calls.append(s)
        return log_scale.exp() * s + bias

    img, txt = [F.normalize(x, dim=1) for x in raw]
    pairs, logits, sims = fosa_block(img, txt, q, _criterion(sim_type, weighting, orth), head)
    n_terms = 4 if orth else 2
    assert len(head_calls) == len(sims) == len(logits) == n_terms
    if orth:
        torch.testing.assert_close(sum(sims), img @ txt.T)
        torch.testing.assert_close(sims[2], sims[3])
        if sim_type == "cos":
            assert not torch.allclose(logits[2], logits[3])
        else:
            torch.testing.assert_close(logits[2], logits[3])

    # Apply each mask directly. Keep the original weights when omitting the two cross terms.
    x = torch.arange(17, dtype=q.dtype) / 16
    neg = torch.sigmoid(13.0 * (x - (0.2 + 0.75 * q[..., None])) / 0.75)
    pos = 1 - neg
    expected = []
    branches = ((pos, pos), (neg, neg), (pos, neg), (neg, pos))
    for i, (left, right) in enumerate(branches[:n_terms]):
        a, b = img[:, None] * left, txt[None, :] * right
        dot = (a * b).sum(-1)
        w = left * right
        mass = w.mean(-1)
        rms = w.square().mean(-1).sqrt()
        score = {
            "dot": dot,
            "cos": F.cosine_similarity(a, b, dim=-1),
            "wtd-cos": F.cosine_similarity(img[:, None] * w.sqrt(), txt[None, :] * w.sqrt(), dim=-1),
            "mass-scaled": dot / mass,
            "rms-scaled": dot / rms,
        }[sim_type]
        z = log_scale.exp() * score + bias
        term = F.binary_cross_entropy_with_logits(z, torch.full_like(z, TARGETS[i]), reduction="none")
        expected.append(term * {None: 1., "mass": mass, "rms": rms}[weighting])
        torch.testing.assert_close(sims[i], dot)
        torch.testing.assert_close(logits[i], z)
    torch.testing.assert_close(pairs, sum(expected), rtol=1e-11, atol=1e-12)
    params = (*raw, log_scale, bias)
    actual_grad = torch.autograd.grad(pairs.sum(), params, retain_graph=True)
    expected_grad = torch.autograd.grad(sum(expected).sum(), params)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-12)


def test_cosine_variants_differ_only_in_cross_terms():
    g = torch.Generator().manual_seed(73)
    img, txt = [F.normalize(torch.randn(3, 16, generator=g), dim=1).requires_grad_() for _ in range(2)]
    q = torch.rand(3, 3, generator=g)

    def evaluate(mode, orth):
        pairs, logits, _ = fosa_block(img, txt, q, _criterion(mode, orth=orth), lambda s, *_: 5 * s)
        return pairs, logits, torch.autograd.grad(pairs.sum(), (img, txt))

    v2, v3 = evaluate("cos", True), evaluate("wtd-cos", True)
    assert not torch.allclose(v2[0], v3[0])
    torch.testing.assert_close(v2[1][:2], v3[1][:2])
    torch.testing.assert_close(evaluate("cos", False), evaluate("wtd-cos", False))


@pytest.mark.parametrize("sim_type,weighting", [("dot", None), ("mass-scaled", "mass"), ("rms-scaled", "rms")])
@pytest.mark.parametrize("orth", [True, False])
def test_matching_loss_weights_cancel_in_raw_score_gradients(sim_type, weighting, orth):
    g = torch.Generator().manual_seed(73)
    img, txt = [F.normalize(torch.randn(3, 16, generator=g), dim=1).requires_grad_() for _ in range(2)]
    q = torch.rand(3, 3, generator=g)
    pairs, logits, sims = fosa_block(img, txt, q, _criterion(sim_type, weighting, orth), lambda s, *_: 5 * s)
    grads = torch.autograd.grad(pairs.sum(), sims)
    for grad, z, y in zip(grads, logits, TARGETS):
        torch.testing.assert_close(grad, 5 * (z.sigmoid() - y))


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("orth", [True, False])
def test_dense_reduction_and_target_selection(train, orth):
    crit = _criterion(orth=orth)
    crit.cfg["logits"]["scalars"]["scale"]["clamp"] = True
    classes = torch.tensor([1, 3, 1])
    img = torch.eye(3, requires_grad=True)
    txt = torch.eye(3).roll(1, dims=0)

    def head(s, clamp, center):
        assert clamp and center is None
        return 100 * s

    loss, raw, logits, sims, q, y = fosa_full_batch(img, txt, classes, None, crit, head, train)
    assert len(logits) == len(sims) == (4 if orth else 2)
    torch.testing.assert_close(q, classes[:, None].eq(classes[None, :]).float())
    torch.testing.assert_close(q, y)
    expected = sum(F.binary_cross_entropy_with_logits(z, torch.full_like(q, label), reduction="sum")
                   for z, label in zip(logits, TARGETS))
    torch.testing.assert_close(loss, expected / len(classes))
    torch.testing.assert_close(logits, tuple(100 * s for s in sims))
    torch.testing.assert_close(raw, loss)
    assert not raw.requires_grad
    assert loss.requires_grad == train


@pytest.mark.parametrize("sim_type", SIM_TYPES)
def test_bfloat16_embeddings_use_float32_for_masks_and_products(sim_type):
    g = torch.Generator().manual_seed(71)
    img, txt = [F.normalize(torch.randn(3, 64, generator=g), dim=1).bfloat16() for _ in range(2)]
    q = torch.rand(3, 3, generator=g)
    crit = _criterion(sim_type, "rms")

    def head(s, *_):
        return 7 * s

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = fosa_block(img, txt, q, crit, head)
    expected = fosa_block(img.float(), txt.float(), q, crit, head)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("sim_type", SIM_TYPES)
@pytest.mark.parametrize("weighting", [None, "mass", "rms"])
def test_zero_overlap_and_empty_masked_embeddings_have_finite_gradients(sim_type, weighting):
    # With an even width and a steep transition at 0.5, float32 masks have exactly disjoint support.
    crit = _criterion(sim_type, weighting)
    crit.fosa.update({"sharpness": 10_000., "offset-root": 0., "offset-tips": 0.})
    img = torch.eye(4, requires_grad=True)
    txt = torch.eye(4, requires_grad=True)
    q = torch.full((4, 4), .5)
    pairs, logits, _ = fosa_block(img, txt, q, crit, lambda s, *_: 9 * s)
    torch.testing.assert_close(logits[2:], (torch.zeros_like(q), torch.zeros_like(q)))
    assert torch.isfinite(pairs).all()
    for grad in torch.autograd.grad(pairs.sum(), (img, txt)):
        assert torch.isfinite(grad).all()
