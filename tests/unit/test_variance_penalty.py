"""
The VICReg-style variance penalty (loss.vicreg; utils.loss.variance_penalty) and its place in a training step: added
to the training loss of every criterion -- InfoNCE, BCE, bifurcated BCE, FOSA -- on the dense path
(VLMWrapper._global_batch_loss) and the tiled one (VLMWrapper.batch_step_chunked) alike, and to nothing else: not
the raw loss, not an eval-mode step, not the eval loss pass.

The real wrapper methods run on a toy dual encoder, in one process. What the tiled step owes across ranks -- every
rank computes the penalty over the whole gathered batch and backpropagates 1 / world_size of it -- is checked by
running each rank's local work in isolation with the collectives stubbed out, and summing; test_chunked_loss_ddp,
test_infonce_ddp and test_chunked_fosa carry a penalized case over the real ones.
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


def test_penalty_is_lambda_B_times_the_mean_hinge_averaged_over_the_modalities_a_term_apiece():
    B, lambda_, c = 12, 0.7, 0.9
    g = torch.Generator().manual_seed(0)
    # an anisotropic batch: the dimensions' spreads straddle the threshold, so some pay and some do not -- and each
    # modality its own draw, so the two terms differ
    scales = torch.linspace(0.1, 2.0, D)
    img, txt = (F.normalize(torch.randn(B, D, generator=g) * scales, dim=1) for _ in range(2))
    hinges_img, hinges_txt = _hinges(img, c, EPS), _hinges(txt, c, EPS)
    for hinges in (hinges_img, hinges_txt):
        assert min(hinges) == 0.0 < max(hinges)

    terms = L.variance_penalty(img, txt, {"lambda": lambda_, "c": c}, eps=EPS)

    # the image modality's term, then the text's: half of lambda * B * its mean hinge each, the penalty their sum
    expected = [lambda_ * B * 0.5 * sum(hinges) / D for hinges in (hinges_img, hinges_txt)]
    assert expected[0] != pytest.approx(expected[1], rel=1e-2)
    assert terms.tolist() == pytest.approx(expected, rel=1e-5)
    assert terms.sum().item() == pytest.approx(lambda_ * B * 0.5 * (sum(hinges_img) / D + sum(hinges_txt) / D), rel=1e-5)


def test_collapsed_modality_pays_the_whole_hinge_and_an_isotropic_one_nothing():
    B, lambda_, c = 2 * D, 2.0, 0.6
    cfg = {"lambda": lambda_, "c": c}
    collapsed = F.normalize(torch.ones(B, D), dim=1)  # one embedding, B times: no variance in any dimension
    isotropic = torch.cat([torch.eye(D), -torch.eye(D)])  # zero mean and variance 1 / D in every dimension
    whole = lambda_ * B * 0.5 * (c - math.sqrt(EPS))  # a modality's term with the hinge at zero variance in every dimension

    assert L.variance_penalty(isotropic, isotropic, cfg, eps=EPS).tolist() == [0.0, 0.0]
    assert L.variance_penalty(collapsed, collapsed, cfg, eps=EPS).tolist() == pytest.approx([whole, whole], rel=1e-5)
    # each modality on its own: a collapsed tower pays its own term and leaves the other's at zero
    assert L.variance_penalty(collapsed, isotropic, cfg, eps=EPS).tolist() == pytest.approx([whole, 0.0], rel=1e-5)
    assert L.variance_penalty(isotropic, collapsed, cfg, eps=EPS).tolist() == pytest.approx([0.0, whole], rel=1e-5)


def test_penalty_spreads_the_dimensions_under_the_threshold_and_leaves_the_rest_alone():
    B, c = 16, 0.5
    g = torch.Generator().manual_seed(1)
    embs = torch.randn(B, D, generator=g) / math.sqrt(D)  # every dimension at the isotropic std, give or take
    low = slice(0, D // 2)
    embs[:, low] *= 0.01  # ... and half of them far under the threshold
    embs.requires_grad_()

    L.variance_penalty(embs, embs.detach(), {"lambda": 1.0, "c": c}).sum().backward()

    assert torch.count_nonzero(embs.grad[:, D // 2:]) == 0
    assert (embs.grad[:, low].abs().amax(dim=0) > 0.0).all()
    # descending it moves every such dimension's entries away from their batch mean
    deviations = (embs - embs.mean(dim=0)).detach()
    assert ((embs.grad * deviations)[:, low].sum(dim=0) < 0.0).all()


def test_penalty_is_computed_in_float32_whatever_the_embeddings_came_in_as():
    g = torch.Generator().manual_seed(2)
    img, txt = (F.normalize(torch.randn(8, D, generator=g), dim=1).bfloat16() for _ in range(2))
    cfg = {"lambda": 1.0, "c": 1.0}

    terms = L.variance_penalty(img, txt, cfg)

    assert terms.dtype == torch.float32
    assert torch.equal(terms, L.variance_penalty(img.float(), txt.float(), cfg)) and (terms > 0.0).all()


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


def _wrapper(family, B, lambda_, chunk_size=None, world_size=1):
    """The real wrapper methods over a toy model and a criterion of `family`, with no weights or dataset behind
    them. Same weights on every call."""
    crit_name = "bce" if family == "fosa" else family
    crit_cls = {"xnce": L.InfoNCECriterion, "bce": L.BCECriterion, "bif-bce": L.BifurcatedBCECriterion}[crit_name]
    crit = crit_cls.__new__(crit_cls)
    crit.cfg = {
        "crit": crit_name, "sim": "cos", "blend": {"lambda": 0.0, "type": "targ"}, "unitless": False,
        "xnce": {"block-res": None},
        "bce": {"fosa": family == "fosa", "targ-mass-neut": False},
        "wting": {"cls-imb": {"inv-freq-gamma": 0.0, "class-bal-beta": 0.0, "norm": False}, "bce": {"dsmr": False}},
        "logits": {"scalars": {"shared": True, "scale": {"clamp": False}, "bce": {"bias": {}}}, "bce": {"center": None}},
        "vicreg": {"lambda": lambda_, "c": 1.0},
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
    h.var_penalty = None  # as a built wrapper starts out: no train batch's reading yet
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


def _dense_step(family, B, lambda_):
    """A dense training step with its backward: the loss readings, the embeddings (their .grad the full-batch
    dL/dembs) and the model."""
    h = _wrapper(family, B, lambda_)
    loss, loss_raw, img, txt, *_ = h.batch_step(*_batch(B))
    loss.backward()
    return loss.detach(), loss_raw.detach(), img, txt, h.model


@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_adds_the_penalty_to_the_loss_and_its_gradient_to_the_embeddings(family):
    B = 16
    loss_off, raw_off, img_off, txt_off, _ = _dense_step(family, B, 0.0)
    loss_on, raw_on, img_on, txt_on, _ = _dense_step(family, B, LAMBDA)

    # the penalty by itself, over the same embeddings
    a, b = img_off.detach().requires_grad_(), txt_off.detach().requires_grad_()
    penalty = L.variance_penalty(a, b, {"lambda": LAMBDA, "c": 1.0}).sum()
    penalty.backward()
    assert penalty.item() > 0.0 and min(a.grad.abs().max(), b.grad.abs().max()) > 1e-3  # live on both towers

    torch.testing.assert_close(loss_on, loss_off + penalty.detach())
    assert torch.equal(raw_on, raw_off)  # the raw loss stays the criterion's
    torch.testing.assert_close((img_on.grad, txt_on.grad), (img_off.grad + a.grad, txt_off.grad + b.grad))


@pytest.mark.parametrize("family", FAMILIES)
def test_eval_mode_step_and_eval_loss_pass_carry_no_penalty(family):
    B = 16
    imgs, txts, classes, data = _batch(B)
    readings = []
    for lambda_ in (0.0, LAMBDA):
        h = _wrapper(family, B, lambda_)
        h.model.eval()
        with torch.no_grad():
            loss, loss_raw, img, txt, *_ = h.batch_step(imgs, txts, classes, data)
            loss_eval, _ = h.eval_loss_chunked(img, txt, classes, data, B)
        readings.append((loss.item(), loss_raw.item(), loss_eval))
        assert h.var_penalty is None  # ... and leave no reading of one for the curves

    assert readings[0] == readings[1]


@pytest.mark.parametrize("chunk_size", [None, 4], ids=["dense", "tiled"])
@pytest.mark.parametrize("family", FAMILIES)
def test_training_step_leaves_the_penalty_it_added_on_the_wrapper_for_the_curves(family, chunk_size):
    # VLMWrapper.var_penalty, the train loop's source for the penalty's curve series (optim.png): the term the
    # batch's loss took on, lambda and the batch size included, as the image and text modalities' terms it is the
    # sum of -- and nothing while the penalty is off
    B = 16
    for lambda_ in (0.0, LAMBDA):
        h = _wrapper(family, B, lambda_, chunk_size=chunk_size)
        step = h.batch_step if chunk_size is None else h.batch_step_chunked
        _, _, img, txt, *_ = step(*_batch(B))
        if lambda_ == 0.0:
            assert h.var_penalty is None
            continue
        terms = L.variance_penalty(img.detach(), txt.detach(), {"lambda": lambda_, "c": 1.0})  # [image, text]
        assert (terms > 0.0).all() and not torch.isclose(terms[0], terms[1])  # live on both towers, and told apart
        torch.testing.assert_close(h.var_penalty, terms)
        assert not h.var_penalty.requires_grad


@pytest.mark.parametrize("family", FAMILIES)
def test_tiled_step_matches_the_dense_one_under_the_penalty(family):
    B = 16
    loss, loss_raw, img, txt, model = _dense_step(family, B, LAMBDA)

    tiled = _wrapper(family, B, LAMBDA, chunk_size=4)
    value, raw_value, a, b, *_ = tiled.batch_step_chunked(*_batch(B))

    torch.testing.assert_close((value, raw_value), (loss, loss_raw))
    torch.testing.assert_close((a.grad, b.grad), (img.grad, txt.grad))
    for got, ref in zip(tiled.model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(got.grad, ref.grad)


@pytest.mark.parametrize("family", FAMILIES)
def test_tiled_ranks_each_carry_their_share_of_the_penalty(monkeypatch, family):
    # Each rank's local work in isolation, the collectives stubbed out. Every rank holds the whole gathered batch,
    # sweeps its own band of the criterion's tiles and computes the penalty in full: the ranks' leaf and parameter
    # gradients add up to the dense step's only if each backpropagates 1 / world_size of the penalty.
    B, world_size = 16, 2
    _, _, img, txt, model = _dense_step(family, B, LAMBDA)
    expected = [img.grad, txt.grad, *(p.grad for p in model.parameters())]

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: None)
    total = [torch.zeros_like(g) for g in expected]
    for rank in range(world_size):
        monkeypatch.setattr(dist, "get_rank", lambda rank=rank: rank)
        tiled = _wrapper(family, B, LAMBDA, chunk_size=4, world_size=world_size)
        tiled._gather_batch = lambda *sub_batch: sub_batch  # the gathered batch: the whole one, on every rank
        _, _, a, b, *_ = tiled.batch_step_chunked(*_batch(B))
        for acc, part in zip(total, [a.grad, b.grad, *(p.grad for p in tiled.model.parameters())], strict=True):
            acc += part

    torch.testing.assert_close(total, expected)
