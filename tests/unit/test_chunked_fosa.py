"""Parity of tiled SigLIP FOSA against the dense objective, including evaluation and DDP."""
import copy
from itertools import product
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import utils.loss as L
from models import SigLIPWrapper
from tests.unit.test_chunked_loss_ddp import ToyDualEncoder, _free_port
from utils.fosa_chunked import chunked_fosa_loss_backward


ALL_MODES = tuple(product(("dot", "cos", "wtd-cos", "mass-scaled", "rms-scaled"), (None, "mass", "rms")))
VARIANTS = [
    ("dot", None), ("cos", None), ("wtd-cos", None),
    ("mass-scaled", None), ("mass-scaled", "mass"),
    ("rms-scaled", None), ("rms-scaled", "rms"),
]


def _wrapper(model, B, chunk_size=None, world_size=1, variant=VARIANTS[0], orth=True, vicreg=0., decorr=0.):
    # Use the real wrapper methods, skipping model weights and dataset loading.
    h = SigLIPWrapper.__new__(SigLIPWrapper)
    h.model, h.world_size = model, world_size
    h.txt_pp = lambda x: x
    h.crit = L.BCECriterion.__new__(L.BCECriterion)
    h.crit.cfg = {
        "crit": "bce", "sim": "cos", "blend": {"lambda": 0., "type": "targ"}, "unitless": False,
        "bce": {"fosa": True},
        "logits": {"scalars": {"shared": True, "scale": {"clamp": False}}, "bce": {"center": None}},
        "vicreg": {"var": {"lambda": vicreg, "c": 1.}, "decorr": {"lambda-factor": decorr, "type": "corr"}},
    }
    h.crit.fosa = {"sharpness": 13., "offset-root": .2, "offset-tips": .1,
                   "sim-type": variant[0], "loss-weighting": variant[1], "orth": orth}
    h.crit.device = next(model.parameters()).device
    h.crit.batch_size = B
    h.crit.targ_specs = [(1., {"targ": "tax"})]
    L.configure_htargs("main7", "train", B, "bm", 1., False, None)
    h.cfg = SimpleNamespace(
        device=h.crit.device, loss=h.crit.cfg, fosa=h.crit.fosa, loss_chunk_size=chunk_size,
        hw=SimpleNamespace(mixed_prec=False, loss_chunk_size={"fosa": chunk_size}),
        reporting={"batch-diagnostics": {"emb-logit-grads": True, "sim-grad-sums": True,
                                         "sim-targ-stats": True, "text-toks": False},
                   "learning-curves": {"hpsm": {"kappas": [0., 3.]}, "hist-bins": {"spq": 16}}},
    )
    return h


def _batch(n, device="cpu"):
    g = torch.Generator().manual_seed(39)
    img, txt = [F.normalize(torch.randn(n, 16, generator=g), dim=1).to(device) for _ in range(2)]
    classes = torch.arange(n) % 8
    data = [{"rank_encs": [c // 4, c // 2, c]} for c in classes.tolist()]
    return img, txt, classes.to(device), data


def _compare_stats(got, expected):
    assert got.keys() == expected.keys()
    assert "p_hist" not in got
    for key in got:
        assert got[key] == pytest.approx(expected[key], abs=2e-5, rel=2e-5), key


@pytest.mark.parametrize("eval_only", [False, True])
@pytest.mark.parametrize("size", [None, True, False, 0, -1, 2.0, "2", 8, 9])
def test_tiled_fosa_rejects_invalid_tile_size(eval_only, size):
    B = 8
    h = _wrapper(ToyDualEncoder(16, 16), B)
    with pytest.raises(ValueError, match="FOSA tile size"):
        chunked_fosa_loss_backward(
            *_batch(B), h.crit, h.compute_logits, size, h.crit.device, 0, 1,
            hist_bins_spq=16, eval_only=eval_only)


@pytest.mark.parametrize("eval_only", [False, True])
def test_tiled_fosa_rejects_partial_tiles(eval_only):
    B = 12
    h = _wrapper(ToyDualEncoder(16, 16), B)
    with pytest.raises(ValueError, match="exact multiple"):
        chunked_fosa_loss_backward(
            *_batch(B), h.crit, h.compute_logits, 8, h.crit.device, 0, 1,
            hist_bins_spq=16, eval_only=eval_only)


@pytest.mark.parametrize("orth", [True, False])
@pytest.mark.parametrize("variant", ALL_MODES)
@pytest.mark.parametrize("chunk_size,dtype,diag", [
    (4, torch.float32, True),
    (8, torch.float32, False),
    (4, torch.bfloat16, True),
])
def test_tiled_loss_gradients_and_diagnostics(chunk_size, dtype, diag, variant, orth):
    B = 16
    h = _wrapper(ToyDualEncoder(16, 16), B, variant=variant, orth=orth)
    img, txt, classes, data = _batch(B)
    x, y = img.to(dtype).requires_grad_(), txt.to(dtype).requires_grad_()
    loss, raw, *_, stats, sims = h._global_batch_loss(x, y, classes, data)
    assert len(sims) == (4 if orth else 2)
    if orth:
        torch.testing.assert_close(sum(sims), x.float() @ y.float().T)
    else:
        # The active dots alone omit the overlap, so their sum would bias diagnostics.
        assert not torch.allclose(sum(sims), x.float() @ y.float().T)
    loss.backward()
    expected_sum = sum(s.grad.double().sum().item() for s in sims)
    scale, bias = h.model.logit_scale, h.model.logit_bias
    expected = [t.grad for t in (x, y, scale, bias)]
    h.model.zero_grad(set_to_none=True)
    a, b = x.detach().requires_grad_(), y.detach().requires_grad_()
    value, raw_value, actual_stats, gsum = chunked_fosa_loss_backward(
        a, b, classes, data, h.crit, h.compute_logits, chunk_size, a.device, 0, 1,
        sim_grad_sums=diag, sim_targ_stats=diag, hpsm_kappas=(0., 3.), hist_bins_spq=16)
    torch.testing.assert_close((value, raw_value), (loss, raw))
    torch.testing.assert_close([t.grad for t in (a, b, scale, bias)], expected)
    if diag:
        _compare_stats(actual_stats, stats)
        assert stats["sim_mean"] == pytest.approx((x.float() @ y.float().T).mean().item(), abs=1e-6)
        assert gsum == pytest.approx(expected_sum, abs=1e-5)
    else:
        assert actual_stats is gsum is None


@pytest.mark.parametrize("orth", [True, False])
@pytest.mark.parametrize("target", ["sp", "mp"])
def test_binary_controls_and_frozen_zero_bias(target, orth):
    B = 16
    h = _wrapper(ToyDualEncoder(16, 16), B, orth=orth)
    h.crit.targ_specs = [(1., {"targ": target})]
    h.model.logit_bias.requires_grad_(False).zero_()
    x, y, classes, data = _batch(B)
    x.requires_grad_()
    y.requires_grad_()
    loss, _, _, _, q, _ = h._loss_full_batch(x, y, classes, data, True)
    assert q[0, 8].item() == float(target == "mp")
    loss.backward()
    expected = (x.grad, y.grad, h.model.logit_scale.grad)
    h.model.zero_grad(set_to_none=True)
    a, b = x.detach().requires_grad_(), y.detach().requires_grad_()
    value, *_ = chunked_fosa_loss_backward(
        a, b, classes, data, h.crit, h.compute_logits, 4, a.device, 0, 1,
        sim_grad_sums=False, sim_targ_stats=False, hist_bins_spq=16)
    torch.testing.assert_close(value, loss)
    torch.testing.assert_close((a.grad, b.grad, h.model.logit_scale.grad), expected)
    assert h.model.logit_bias.grad is None


@pytest.mark.parametrize("orth", [True, False])
def test_phylo_target_lookup_matches_with_repeated_species(monkeypatch, orth):
    # A small fixed hierarchy with unequal pair memberships and repeated species.
    B = 16
    h = _wrapper(ToyDualEncoder(16, 16), B, orth=orth)
    h.crit.targ_specs = [(1., {"targ": "phylo"})]
    img, txt, classes, _ = _batch(B)
    data = [{"dataset": "cub", "cid": str(i)} for i in classes.tolist()]
    q = torch.exp(-.3 * (classes[:, None] - classes[None, :]).abs())

    class Lookup:
        def get_targs_batch(self, entries):
            assert entries == data
            return q

        def make_targ_block_fn(self, entries, device):
            assert entries == data
            return lambda start, stop: q[start:stop].to(device)

    monkeypatch.setattr(L, "get_phylo_vcv", lambda dataset: Lookup())
    loss, _, _, _, actual_q, _ = h._loss_full_batch(img, txt, classes, data, True)
    torch.testing.assert_close(actual_q, q)
    tiled, _, _, _ = chunked_fosa_loss_backward(
        img, txt, classes, data, h.crit, h.compute_logits, 4, img.device, 0, 1,
        sim_grad_sums=False, sim_targ_stats=False, hist_bins_spq=16)
    torch.testing.assert_close(tiled, loss)


@pytest.mark.parametrize("orth", [True, False])
@pytest.mark.parametrize("variant", VARIANTS)
def test_partial_row_bands_add_to_dense_gradients(monkeypatch, variant, orth):
    # Run each rank's local work in isolation. The DDP test covers the actual collectives.
    monkeypatch.setattr("utils.fosa_chunked._all_reduce_sum", lambda parts: parts)
    B = 16
    h = _wrapper(ToyDualEncoder(16, 16), B, variant=variant, orth=orth)
    x, y, classes, data = _batch(B)
    x.requires_grad_()
    y.requires_grad_()
    loss, *_ = h._loss_full_batch(x, y, classes, data, True)
    loss.backward()
    scale, bias = h.model.logit_scale, h.model.logit_bias
    expected = (loss, x.grad, y.grad, scale.grad, bias.grad)
    bands = []
    for rank in (0, 1):
        h.model.zero_grad(set_to_none=True)
        a, b = x.detach().requires_grad_(), y.detach().requires_grad_()
        value, *_ = chunked_fosa_loss_backward(
            a, b, classes, data, h.crit, h.compute_logits, 4, a.device, rank, 2,
            sim_grad_sums=False, sim_targ_stats=False, hist_bins_spq=16)
        bands.append((value, a.grad, b.grad, scale.grad, bias.grad))
    torch.testing.assert_close(tuple(u + v for u, v in zip(*bands)), expected)


@pytest.mark.parametrize("orth", [True, False])
@pytest.mark.parametrize("variant", ALL_MODES)
def test_tiled_eval_preserves_pools_and_parameter_grads(monkeypatch, variant, orth):
    B = 8
    h = _wrapper(ToyDualEncoder(16, 16).eval(), B, variant=variant, orth=orth)
    h.model.logit_bias.grad = torch.tensor(4.)
    batch = _batch(2 * B + 3)
    tiles = []

    def record_tile(img, txt, Q, *args, **kwargs):
        assert not img.requires_grad and not txt.requires_grad
        assert Q.shape == (4, 4)
        tiles.append(Q.numel())
        return L.fosa_block(img, txt, Q, *args, **kwargs)

    with torch.no_grad():
        expected_loss, expected_stats = h.eval_loss_chunked(*batch, B)
        monkeypatch.setattr("utils.fosa_chunked.fosa_block", record_tile)
        h.cfg.loss_chunk_size = 4
        h.cfg.hw.loss_chunk_size["fosa"] = 4
        h.world_size = 2  # no process group: the cached-base eval may execute on rank 0 alone
        loss, stats = h.eval_loss_chunked(*batch, B)
    assert sum(tiles) == 2 * B * B
    assert loss == pytest.approx(expected_loss)
    assert len(stats) == len(expected_stats) == 2
    for got, expected in zip(stats, expected_stats):
        _compare_stats(got, expected)
    assert h.model.logit_scale.grad is None
    assert h.model.logit_bias.grad.item() == 4.


@pytest.mark.parametrize("size", [None, 4])
def test_orth_toggle_leaves_full_cosine_diagnostics_unchanged(size):
    B = 16
    h = _wrapper(ToyDualEncoder(16, 16).eval(), B, chunk_size=size, variant=("wtd-cos", None))
    batch = _batch(B)
    with torch.no_grad():
        four, (stats_four,) = h.eval_loss_chunked(*batch, B)
        h.cfg.fosa["orth"] = False
        two, (stats_two,) = h.eval_loss_chunked(*batch, B)
    assert two < four
    # Gradients reflect only the active loss. All similarity and target statistics are identical.
    assert stats_four.pop("grad_sum_sim") != stats_two.pop("grad_sum_sim")
    assert stats_four == stats_two


def _ddp_worker(rank, world_size, port):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        B = 16
        torch.manual_seed(11)
        base = ToyDualEncoder(16, 16).to(device)
        ddp = torch.nn.parallel.DistributedDataParallel(copy.deepcopy(base), device_ids=[rank])
        # The last two cases add the variance penalty, then the decorrelation penalty beside it, which every rank
        # computes over the whole batch.
        cases = [(variant, orth, 0., 0.) for variant, orth in product(VARIANTS, (True, False))]
        cases += [(VARIANTS[0], True, 1., 0.), (VARIANTS[0], True, 1., .5)]
        for variant, orth, vicreg, decorr in cases:
            base.zero_grad(set_to_none=True)
            ddp.zero_grad(set_to_none=True)
            dense = _wrapper(base, B, variant=variant, orth=orth, vicreg=vicreg, decorr=decorr)
            tiled = _wrapper(ddp, B, chunk_size=4, world_size=world_size, variant=variant, orth=orth, vicreg=vicreg,
                             decorr=decorr)
            batch = _batch(B, device)
            loss, _, x, y, _, _, stats, sims = dense.batch_step(*batch)
            loss.backward()
            sl = slice(rank * (B // world_size), (rank + 1) * (B // world_size))
            value, _, a, b, _, _, actual_stats, gsum = tiled.batch_step_chunked(*(v[sl] for v in batch))
            torch.testing.assert_close(value, loss)
            torch.testing.assert_close((a.grad, b.grad), (x.grad, y.grad))
            for got, ref in zip(ddp.module.parameters(), base.parameters()):
                assert got.grad is not None
                torch.testing.assert_close(got.grad, ref.grad)
            _compare_stats(actual_stats, stats)
            assert gsum == pytest.approx(sum(s.grad.double().sum().item() for s in sims), abs=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.parametrize("world_size", [1, 2])
def test_tiled_ddp_matches_dense(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} CUDA device(s)")
    mp.spawn(_ddp_worker, args=(world_size, _free_port()), nprocs=world_size, join=True)
