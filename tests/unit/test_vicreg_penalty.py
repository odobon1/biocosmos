"""
The VICReg-style penalties -- the variance penalty (loss.vicreg.var; utils.loss.variance_penalty) and the
decorrelation penalty beside it (loss.vicreg.decorr; utils.loss.decorr_penalty, at var.lambda * decorr.lambda-factor)
-- and their place in a training step: added to the training loss of every criterion -- InfoNCE, BCE, bifurcated BCE,
FOSA -- on the dense path (VLMWrapper._global_batch_loss) and the tiled one (VLMWrapper.batch_step_chunked) alike,
and to nothing else: not the raw loss, not an eval-mode step, not the eval loss pass.

The real wrapper methods run on a toy dual encoder, in one process. What the tiled step owes across ranks -- every
rank computes the penalties over the whole gathered batch and backpropagates 1 / world_size of them -- is checked by
running each rank's local work in isolation with the collectives stubbed out, and summing; test_chunked_loss_ddp,
test_infonce_ddp and test_chunked_fosa carry penalized cases over the real ones.
"""
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import utils.loss as L
from models import SigLIPWrapper


FAMILIES = ["xnce", "bce", "bif-bce", "fosa"]
D, K = 16, 4
LAMBDA = 0.8  # a stand-in strength, on a threshold (c = 1.0: the isotropic std itself) part of the toy's dimensions sit under
EPS = 1e-4  # a stand-in for the stabilizer under the square root, handed over so its default stays free to tune
FACTOR = 0.3  # a stand-in decorr.lambda-factor: the decorrelation penalty's strength is LAMBDA * FACTOR
# the penalties a step runs under, as (decorr.lambda-factor, decorr.type): the variance penalty by itself, then
# with each decorrelation type beside it
MIXES = pytest.mark.parametrize(("factor", "type_decorr"), [(0.0, "cov"), (FACTOR, "cov"), (FACTOR, "corr")],
                                ids=["var", "var+cov", "var+corr"])


def _hinges(embs, c, eps):
    """One modality's hinge per dimension, as the procedure states it: max(0, c - sqrt(d * V_k + eps)), V_k the
    dimension's mean squared deviation from its batch mean. Dimension by dimension, in float64."""
    B, d = embs.shape
    hinges = []
    for k in range(d):
        col = embs[:, k].double()
        V = ((col - col.sum() / B) ** 2).sum().item() / B
        hinges.append(max(0.0, c - math.sqrt(d * V + eps)))
    return hinges


def test_variance_penalty_is_each_modalitys_mean_hinge_unweighted():
    B, c = 12, 0.9
    g = torch.Generator().manual_seed(0)
    # an anisotropic batch: the dimensions' spreads straddle the threshold, so some pay and some do not -- and each
    # modality its own draw, so the two values differ
    scales = torch.linspace(0.1, 2.0, D)
    img, txt = (F.normalize(torch.randn(B, D, generator=g) * scales, dim=1) for _ in range(2))
    hinges_img, hinges_txt = _hinges(img, c, EPS), _hinges(txt, c, EPS)
    for hinges in (hinges_img, hinges_txt):
        assert min(hinges) == 0.0 < max(hinges)

    vals = L.variance_penalty(img, txt, c, eps=EPS)

    # the image modality's value, then the text's: its mean hinge, no strength and no batch size in it
    expected = [sum(hinges) / D for hinges in (hinges_img, hinges_txt)]
    assert expected[0] != pytest.approx(expected[1], rel=1e-2)
    assert vals.tolist() == pytest.approx(expected, rel=1e-5)


def test_collapsed_modality_pays_the_whole_hinge_and_an_isotropic_one_nothing():
    B, c = 2 * D, 0.6
    collapsed = F.normalize(torch.ones(B, D), dim=1)  # one embedding, B times: no variance in any dimension
    isotropic = torch.cat([torch.eye(D), -torch.eye(D)])  # zero mean and variance 1 / D in every dimension
    whole = c - math.sqrt(EPS)  # a modality's value with the hinge at zero variance in every dimension

    assert L.variance_penalty(isotropic, isotropic, c, eps=EPS).tolist() == [0.0, 0.0]
    assert L.variance_penalty(collapsed, collapsed, c, eps=EPS).tolist() == pytest.approx([whole, whole], rel=1e-5)
    # each modality on its own: a collapsed tower pays its own value and leaves the other's at zero
    assert L.variance_penalty(collapsed, isotropic, c, eps=EPS).tolist() == pytest.approx([whole, 0.0], rel=1e-5)
    assert L.variance_penalty(isotropic, collapsed, c, eps=EPS).tolist() == pytest.approx([0.0, whole], rel=1e-5)


def test_penalty_spreads_the_dimensions_under_the_threshold_and_leaves_the_rest_alone():
    B, c = 16, 0.5
    g = torch.Generator().manual_seed(1)
    embs = torch.randn(B, D, generator=g) / math.sqrt(D)  # every dimension at the isotropic std, give or take
    low = slice(0, D // 2)
    embs[:, low] *= 0.01  # ... and half of them far under the threshold
    embs.requires_grad_()

    L.variance_penalty(embs, embs.detach(), c).sum().backward()

    assert torch.count_nonzero(embs.grad[:, D // 2:]) == 0
    assert (embs.grad[:, low].abs().amax(dim=0) > 0.0).all()
    # descending it moves every such dimension's entries away from their batch mean
    deviations = (embs - embs.mean(dim=0)).detach()
    assert ((embs.grad * deviations)[:, low].sum(dim=0) < 0.0).all()


def test_penalty_is_computed_in_float32_whatever_the_embeddings_came_in_as():
    g = torch.Generator().manual_seed(2)
    img, txt = (F.normalize(torch.randn(8, D, generator=g), dim=1).bfloat16() for _ in range(2))

    vals = L.variance_penalty(img, txt, 1.0)

    assert vals.dtype == torch.float32
    assert torch.equal(vals, L.variance_penalty(img.float(), txt.float(), 1.0)) and (vals > 0.0).all()


def _off_diag_energy(embs, type_decorr, eps):
    """One modality's decorrelation penalty, as the procedure states it: (1 / d) * sum_{k != l} M_kl^2 over the
    dimension pairs, M_kl = d * C_kl (cov) or d * C_kl / sqrt((d * V_k + eps) * (d * V_l + eps)) (corr), C the
    dimensions' mean product of deviations from their batch means and V its diagonal. Pair by pair, in float64."""
    B, d = embs.shape
    devs = [[v - sum(col) / B for v in col] for col in embs.double().T.tolist()]
    C = [[sum(a * b for a, b in zip(devs[k], devs[l])) / B for l in range(d)] for k in range(d)]
    total = 0.0
    for k in range(d):
        for l in range(d):
            if k != l:
                M = d * C[k][l]
                if type_decorr == "corr":
                    M /= math.sqrt((d * C[k][k] + eps) * (d * C[l][l] + eps))
                total += M ** 2
    return total / d


@pytest.mark.parametrize("B", [D // 2, 3 * D], ids=["B<D", "B>=D"])
@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_is_the_off_diagonal_energy_of_the_covariance_or_correlation_matrix(type_decorr, B):
    g = torch.Generator().manual_seed(4)
    # an anisotropic batch with its dimensions mixed into one another, so they covary -- under spreads far enough
    # apart that the two types read differently -- and each modality its own draw, the text's mixed more weakly, so
    # the two values differ
    scales = torch.linspace(0.2, 2.0, D)
    img, txt = (F.normalize((torch.randn(B, D, generator=g) * scales) @ (torch.eye(D) + mix * torch.randn(D, D, generator=g)), dim=1)
                for mix in (1.0, 0.2))
    expected = [_off_diag_energy(embs, type_decorr, EPS) for embs in (img, txt)]
    other = _off_diag_energy(img, {"cov": "corr", "corr": "cov"}[type_decorr], EPS)
    assert expected[0] != pytest.approx(expected[1], rel=1e-2) and expected[0] != pytest.approx(other, rel=1e-2)

    vals = L.decorr_penalty(img, txt, type_decorr, eps=EPS)

    # the image modality's value, then the text's -- for a batch smaller than the embedding width as for a larger one
    assert vals.tolist() == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("B", [512, 2048], ids=["B<D", "B>=D"])
@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_of_a_batch_collapsed_onto_one_dimension_is_zero_and_never_negative(type_decorr, B):
    # unit-length embeddings whose whole variation sits in one coordinate, at a production-sized width: no pair of
    # dimensions covaries, while the one live dimension's variance is the matrix' entire (large) diagonal. Whatever
    # the penalty reads must come from the off-diagonal terms alone -- a difference of two sums carrying that
    # diagonal leaves float32 rounding of either sign behind, which lambda_decorr * B then scales into the loss
    d, a = 768, 0.9
    g = torch.Generator().manual_seed(8)
    sign = torch.where(torch.rand(B, generator=g) < 0.3, -1.0, 1.0)  # unbalanced: a non-zero mean along the live dimension
    rest_zero = torch.zeros(B, d)
    rest_zero[:, 0] = sign
    rest_const = torch.full((B, d), math.sqrt((1 - a ** 2) / (d - 1)))  # ... the other coordinates constant instead
    rest_const[:, 0] = a * sign

    vals = L.decorr_penalty(rest_zero, rest_const, type_decorr)

    assert (vals >= 0.0).all()
    assert vals.tolist() == pytest.approx([0.0, 0.0], abs=1e-8)


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_gradient_is_the_slope_of_its_value(type_decorr):
    # the gradient the embeddings receive, against a central difference of the value along it: its norm is the
    # value's slope in its own direction
    g = torch.Generator().manual_seed(9)
    embs = (torch.randn(3 * D, D, generator=g) @ (torch.eye(D) + 0.5 * torch.randn(D, D, generator=g))).requires_grad_()
    value = lambda e: L.decorr_penalty(e, e.detach(), type_decorr)[0]

    value(embs).backward()
    slope = embs.grad.norm().item()
    direction = embs.grad / slope

    h = 3e-2
    with torch.no_grad():
        numeric = (value(embs + h * direction) - value(embs - h * direction)).item() / (2 * h)
    assert slope > 1e-2 and numeric == pytest.approx(slope, rel=1e-3)


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_charges_a_duplicated_dimension_and_leaves_uncorrelated_ones_alone(type_decorr):
    # a design with exactly uncorrelated, equal-variance dimensions: three zero-mean, mutually orthogonal +-1 columns
    # (rows of unit length once halved) -- the fourth dimension a copy of the first, or a column of its own
    h1 = torch.tensor([1., -1., 1., -1., 1., -1., 1., -1.])
    h2 = torch.tensor([1., 1., -1., -1., 1., 1., -1., -1.])
    h3 = torch.tensor([1., -1., -1., 1., 1., -1., -1., 1.])
    h4 = torch.tensor([1., 1., 1., 1., -1., -1., -1., -1.])
    uncorrelated = torch.stack([h1, h2, h3, h4], dim=1) / 2
    duplicated = torch.stack([h1, h1, h2, h3], dim=1) / 2
    d = duplicated.size(1)

    # the duplicated pair is one unit of covariance (in units of the isotropic variance) and a correlation of 1, in
    # both of its orders: 2 / d -- and each modality is charged for its own embeddings alone
    vals = L.decorr_penalty(duplicated, uncorrelated, type_decorr)
    assert vals.tolist() == pytest.approx([2 / d, 0.0], abs=1e-6)
    assert L.decorr_penalty(uncorrelated, duplicated, type_decorr).tolist() == pytest.approx([0.0, 2 / d], abs=1e-6)


def test_decorr_penalty_is_scale_free_under_corr_and_not_under_cov():
    # the correlation matrix forgets each dimension's spread, the covariance matrix carries it
    g = torch.Generator().manual_seed(5)
    embs = torch.randn(3 * D, D, generator=g) @ torch.randn(D, D, generator=g) / D
    spread = embs * torch.linspace(0.5, 2.0, D)

    corr, corr_spread = (L.decorr_penalty(e, e, "corr", eps=0.0)[0].item() for e in (embs, spread))
    cov, cov_spread = (L.decorr_penalty(e, e, "cov")[0].item() for e in (embs, spread))

    assert corr_spread == pytest.approx(corr, rel=1e-4)
    assert cov_spread != pytest.approx(cov, rel=1e-2)


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_of_uniformly_spread_embeddings_sits_at_the_isotropic_reference(type_decorr):
    # what the Decorr. Penalty panel reads an observed value against: embeddings drawn uniformly off the unit sphere
    # carry no covariance to find, and a finite batch still shows (d - 1) / B of it -- under either type
    g = torch.Generator().manual_seed(6)
    for B, d in ((512, 64), (128, 256)):
        img, txt = (F.normalize(torch.randn(B, d, generator=g), dim=1) for _ in range(2))
        assert L.decorr_penalty(img, txt, type_decorr).tolist() == pytest.approx([(d - 1) / B] * 2, rel=0.1)


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
def test_decorr_penalty_is_computed_in_float32_with_autocast_off(type_decorr):
    g = torch.Generator().manual_seed(7)
    img, txt = (F.normalize(torch.randn(3 * D, D, generator=g), dim=1).bfloat16() for _ in range(2))

    with torch.autocast("cpu", dtype=torch.bfloat16):  # as a mixed-precision step would reach it
        vals = L.decorr_penalty(img, txt, type_decorr)

    assert vals.dtype == torch.float32
    assert torch.equal(vals, L.decorr_penalty(img.float(), txt.float(), type_decorr)) and (vals > 0.0).all()


class Toy(nn.Module):
    """A dual encoder carrying the logit scalars its criterion trains under (InfoNCE: no bias)."""

    def __init__(self, family):
        super().__init__()
        self.img_enc = nn.Linear(D, D)
        self.txt_enc = nn.Linear(D, D)
        self.logit_scale = nn.Parameter(torch.tensor(1.5))
        self.logit_bias = None if family == "xnce" else nn.Parameter(torch.tensor(-0.5))

    def forward(self, imgs, toks):
        return self.img_enc(imgs), self.txt_enc(toks)

    def no_sync(self):
        # DDP's, which the tiled step runs its forward and backwards under: a bare module has no reducer to hold off
        return nullcontext()


def _wrapper(family, B, lambda_, factor=0.0, type_decorr="cov", chunk_size=None, world_size=1):
    """The real wrapper methods over a toy model and a criterion of `family`, with no weights or dataset behind
    them, under a variance penalty of strength `lambda_` and a decorrelation penalty at `factor` times that. Same
    weights on every call."""
    crit_name = "bce" if family == "fosa" else family
    crit_cls = {"xnce": L.InfoNCECriterion, "bce": L.BCECriterion, "bif-bce": L.BifurcatedBCECriterion}[crit_name]
    crit = crit_cls.__new__(crit_cls)
    crit.cfg = {
        "crit": crit_name, "sim": "cos", "blend": {"lambda": 0.0, "type": "targ"}, "unitless": False,
        "xnce": {"block-res": None},
        "bce": {"fosa": family == "fosa", "targ-mass-neut": False},
        "wting": {"cls-imb": {"inv-freq-gamma": 0.0, "class-bal-beta": 0.0, "norm": False}, "bce": {"dsmr": False}},
        "logits": {"scalars": {"shared": True, "scale": {"clamp": False}, "bce": {"bias": {}}}, "bce": {"center": None}},
        "vicreg": {"var": {"lambda": lambda_, "c": 1.0}, "decorr": {"lambda-factor": factor, "type": type_decorr}},
    }
    crit.fosa = {"sharpness": 13.0, "offset-root": 0.2, "offset-tips": 0.1, "sim-type": "dot", "loss-weighting": None,
                 "orth": True}
    crit.targ_specs = [(1.0, {"targ": "mp", "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}})]
    crit.device = torch.device("cpu")
    crit.batch_size = B
    crit.counts = torch.ones(K, dtype=torch.float64)
    crit.wt_mean = 1.0

    h = SigLIPWrapper.__new__(SigLIPWrapper)
    torch.manual_seed(0)
    h.model, h.crit, h.world_size = Toy(family), crit, world_size
    h.var_penalty = h.decorr_penalty = None  # as a built wrapper starts out: no train batch's readings yet
    h.txt_pp = lambda x: x  # the toy's "texts" are feature tensors already
    h.cfg = SimpleNamespace(
        device=crit.device, loss=crit.cfg, fosa=crit.fosa, loss_chunk_size=chunk_size,
        hw=SimpleNamespace(mixed_prec=False),
        reporting={"logging": False,
                   "batch-diagnostics": {"emb-logit-grads": True, "sim-grad-sums": False, "sim-targ-stats": False,
                                         "text-toks": False},
                   "learning-curves": {"hpsm": {"kappas": [0.0]}, "hist-bins": {"spq": 8}}},
    )
    return h


def _batch(B):
    g = torch.Generator().manual_seed(3)
    return torch.randn(B, D, generator=g), torch.randn(B, D, generator=g), torch.arange(B) % K, [None] * B


def _dense_step(family, B, lambda_, factor=0.0, type_decorr="cov"):
    """A dense training step with its backward: the loss readings, the embeddings (their .grad the full-batch
    dL/dembs) and the model."""
    h = _wrapper(family, B, lambda_, factor, type_decorr)
    loss, loss_raw, img, txt, *_ = h.batch_step(*_batch(B))
    loss.backward()
    return loss.detach(), loss_raw.detach(), img, txt, h.model


@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_adds_the_penalty_to_the_loss_and_its_gradient_to_the_embeddings(family):
    B = 16
    loss_off, raw_off, img_off, txt_off, _ = _dense_step(family, B, 0.0)
    loss_on, raw_on, img_on, txt_on, _ = _dense_step(family, B, LAMBDA)

    # the variance term by itself, over the same embeddings: lambda * B times the modalities' mean value
    a, b = img_off.detach().requires_grad_(), txt_off.detach().requires_grad_()
    penalty = LAMBDA * B * L.variance_penalty(a, b, 1.0).mean()
    penalty.backward()
    assert penalty.item() > 0.0 and min(a.grad.abs().max(), b.grad.abs().max()) > 1e-3  # live on both towers

    torch.testing.assert_close(loss_on, loss_off + penalty.detach())
    assert torch.equal(raw_on, raw_off)  # the raw loss stays the criterion's
    torch.testing.assert_close((img_on.grad, txt_on.grad), (img_off.grad + a.grad, txt_off.grad + b.grad))


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_adds_the_decorrelation_penalty_at_the_variance_strength_times_its_factor(family, type_decorr):
    B = 16
    loss_var, raw_var, img_var, txt_var, _ = _dense_step(family, B, LAMBDA)
    loss_on, raw_on, img_on, txt_on, _ = _dense_step(family, B, LAMBDA, FACTOR, type_decorr)

    # the decorrelation term by itself, over the same embeddings: lambda_decorr * B times the modalities' mean value
    a, b = img_var.detach().requires_grad_(), txt_var.detach().requires_grad_()
    penalty = LAMBDA * FACTOR * B * L.decorr_penalty(a, b, type_decorr).mean()
    penalty.backward()
    assert penalty.item() > 0.0 and min(a.grad.abs().max(), b.grad.abs().max()) > 1e-3  # live on both towers

    torch.testing.assert_close(loss_on, loss_var + penalty.detach())
    assert torch.equal(raw_on, raw_var)  # the raw loss stays the criterion's
    torch.testing.assert_close((img_on.grad, txt_on.grad), (img_var.grad + a.grad, txt_var.grad + b.grad))


@pytest.mark.parametrize("family", FAMILIES)
def test_variance_strength_of_zero_switches_the_decorrelation_penalty_off_with_it(family):
    # lambda_decorr = var.lambda * decorr.lambda-factor: no variance penalty, no decorrelation penalty either
    B = 16
    loss_off, raw_off, img_off, txt_off, _ = _dense_step(family, B, 0.0)
    loss_on, raw_on, img_on, txt_on, _ = _dense_step(family, B, 0.0, FACTOR)

    assert torch.equal(loss_on, loss_off) and torch.equal(raw_on, raw_off)
    assert torch.equal(img_on.grad, img_off.grad) and torch.equal(txt_on.grad, txt_off.grad)


@pytest.mark.parametrize("family", FAMILIES)
def test_eval_mode_step_and_eval_loss_pass_carry_no_penalty(family):
    B = 16
    imgs, txts, classes, data = _batch(B)
    readings = []
    for lambda_, factor in ((0.0, 0.0), (LAMBDA, 0.0), (LAMBDA, FACTOR)):
        h = _wrapper(family, B, lambda_, factor)
        h.model.eval()
        with torch.no_grad():
            loss, loss_raw, img, txt, *_ = h.batch_step(imgs, txts, classes, data)
            loss_eval, _ = h.eval_loss_chunked(img, txt, classes, data, B)
        readings.append((loss.item(), loss_raw.item(), loss_eval))
        assert h.var_penalty is None and h.decorr_penalty is None  # ... and leave no reading of one for the curves

    assert readings[0] == readings[1] == readings[2]


@pytest.mark.parametrize("chunk_size", [None, 4], ids=["dense", "tiled"])
@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_leaves_the_variance_reading_on_the_wrapper_for_the_curves(family, chunk_size):
    # VLMWrapper.var_penalty, the train loop's source for the Var. Penalty panel (optim.png): the image and text
    # modalities' values as observed -- unweighted, no lambda and no batch size -- and nothing while the penalty is off
    B = 16
    for lambda_ in (0.0, LAMBDA):
        h = _wrapper(family, B, lambda_, chunk_size=chunk_size)
        step = h.batch_step if chunk_size is None else h.batch_step_chunked
        _, _, img, txt, *_ = step(*_batch(B))
        if lambda_ == 0.0:
            assert h.var_penalty is None
            continue
        vals = L.variance_penalty(img.detach(), txt.detach(), 1.0)  # [image, text]
        assert (vals > 0.0).all() and not torch.isclose(vals[0], vals[1])  # live on both towers, and told apart
        torch.testing.assert_close(h.var_penalty, vals)
        assert not h.var_penalty.requires_grad


@pytest.mark.parametrize("type_decorr", ["cov", "corr"])
@pytest.mark.parametrize("chunk_size", [None, 4], ids=["dense", "tiled"])
@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_leaves_the_decorrelation_reading_on_the_wrapper_for_the_curves(family, chunk_size, type_decorr):
    # VLMWrapper.decorr_penalty, the train loop's source for the Decorr. Penalty panel (optim.png): the image and
    # text modalities' values as observed -- unweighted, no lambda and no batch size -- over the isotropic reference
    # they read against, (D - 1) / B; and nothing while either of its two switches is off
    B = 16
    for lambda_, factor in ((0.0, FACTOR), (LAMBDA, 0.0), (LAMBDA, FACTOR)):
        h = _wrapper(family, B, lambda_, factor, type_decorr, chunk_size=chunk_size)
        step = h.batch_step if chunk_size is None else h.batch_step_chunked
        _, _, img, txt, *_ = step(*_batch(B))
        if lambda_ == 0.0 or factor == 0.0:
            assert h.decorr_penalty is None
            continue
        vals = L.decorr_penalty(img.detach(), txt.detach(), type_decorr)  # [image, text]
        assert (vals > 0.0).all() and not torch.isclose(vals[0], vals[1])  # live on both towers, and told apart
        torch.testing.assert_close(h.decorr_penalty, torch.cat([vals, torch.tensor([(D - 1) / B])]))
        assert not h.decorr_penalty.requires_grad


@MIXES
@pytest.mark.parametrize("family", FAMILIES)
def test_tiled_step_matches_the_dense_one_under_the_penalty(family, factor, type_decorr):
    B = 16
    loss, loss_raw, img, txt, model = _dense_step(family, B, LAMBDA, factor, type_decorr)

    tiled = _wrapper(family, B, LAMBDA, factor, type_decorr, chunk_size=4)
    value, raw_value, a, b, *_ = tiled.batch_step_chunked(*_batch(B))

    torch.testing.assert_close((value, raw_value), (loss, loss_raw))
    torch.testing.assert_close((a.grad, b.grad), (img.grad, txt.grad))
    for got, ref in zip(tiled.model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(got.grad, ref.grad)


@MIXES
@pytest.mark.parametrize("family", FAMILIES)
def test_tiled_ranks_each_carry_their_share_of_the_penalty(monkeypatch, family, factor, type_decorr):
    # Each rank's local work in isolation, the collectives stubbed out. Every rank holds the whole gathered batch,
    # sweeps its own band of the criterion's tiles and computes the penalty in full: the ranks' leaf and parameter
    # gradients add up to the dense step's only if each backpropagates 1 / world_size of the penalty.
    B, world_size = 16, 2
    _, _, img, txt, model = _dense_step(family, B, LAMBDA, factor, type_decorr)
    expected = [img.grad, txt.grad, *(p.grad for p in model.parameters())]

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    total = [torch.zeros_like(g) for g in expected]
    for rank in range(world_size):
        monkeypatch.setattr(dist, "get_rank", lambda rank=rank: rank)
        tiled = _wrapper(family, B, LAMBDA, factor, type_decorr, chunk_size=4, world_size=world_size)
        tiled._gather_batch = lambda *sub_batch: sub_batch  # the gathered batch: the whole one, on every rank
        _, _, a, b, *_ = tiled.batch_step_chunked(*_batch(B))
        for acc, part in zip(total, [a.grad, b.grad, *(p.grad for p in tiled.model.parameters())], strict=True):
            acc += part

    torch.testing.assert_close(total, expected)
