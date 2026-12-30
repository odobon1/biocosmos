import pytest

from utils.config import get_config_hardware, get_config_train, load_train_config_dict


@pytest.mark.integration
def test_get_config_hardware_loads_yaml() -> None:
    cfg = get_config_hardware()

    assert hasattr(cfg, "mixed_prec")
    assert hasattr(cfg, "act_chkpt")
    assert "fosa" in cfg.loss_chunk_size


@pytest.mark.integration
@pytest.mark.parametrize("size", [None, 16])
@pytest.mark.parametrize("orth", [True, False])
@pytest.mark.parametrize("init, freeze", [(None, False), (0.0, True)])
def test_fosa_yaml_overrides_reach_the_training_config(monkeypatch, size, orth, init, freeze):
    from types import SimpleNamespace
    from utils.config import load_hardware_config_dict

    monkeypatch.setattr("utils.config.load_split", lambda *_: SimpleNamespace(get_data=lambda _: range(4096)))
    monkeypatch.setattr("utils.config.compute_dataloader_workers_prefetch",
                        lambda **kw: (2, 2, {"n_gpus": 2, "n_cpus": 4, "ram": 32}))
    cfg = load_train_config_dict()
    cfg.update(campaign="test", study="test", phase="screen", arm="test", coord="test",
               seed=42, dataset="cub", hw=load_hardware_config_dict())
    cfg["_overrides"] = {
        "model.arch.model-type": "siglip-vitb16", "loss.crit": "bce", "loss.sim": "cos",
        "loss.bce.fosa": True, "fosa.sharpness": 17., "fosa.offset-root": .1,
        "fosa.sim-type": "rms-scaled", "fosa.loss-weighting": "rms", "fosa.orth": orth,
        "fosa.offset-tips": .05, "loss.loss1.targ": "phylo", "loss.blend.lambda": 0.,
        "loss.unitless": False, "loss.logits.bce.center": None, "loss.logits.scalars.bce.bias.init": init,
        "loss.logits.scalars.bce.bias.freeze": freeze, "loss.wting.focal-gamma": 0., "loss.wting.bce.dsmr": False,
        "loss.wting.cls-imb.inv-freq-gamma": 0., "loss.wting.cls-imb.class-bal-beta": 0.,
        "general.batch-size": 128, "hw.loss-chunk-size.fosa": size,
    }
    resolved = get_config_train(cfg)
    assert resolved.loss["bce"]["fosa"] is True
    assert resolved.fosa == {"sharpness": 17., "offset-root": .1, "offset-tips": .05,
                             "sim-type": "rms-scaled", "loss-weighting": "rms", "orth": orth}
    assert resolved.loss["logits"]["scalars"]["bce"]["bias"] == {"init": init, "freeze": freeze}
    assert resolved.loss_chunk_size == resolved.hw.loss_chunk_size["fosa"] == size

    # Follow the resolved override through the runtime criterion factory. With disjoint
    # embedding support all logits are zero, so the loss is log(2) times the sum of active RMS weights.
    import torch
    from utils.loss import Criterion, fosa_block
    from utils.head import gen_masks

    monkeypatch.setattr("utils.imb.load_split", lambda *_: SimpleNamespace(class_counts={"train": [200, 200]}))
    loss = resolved.loss
    crit = Criterion.build(loss, loss["loss1"], loss["loss2"], "cub", "pilot", "train",
                           torch.device("cpu"), 128, cfg_fosa=resolved.fosa)
    q = torch.tensor([[0., .25], [.25, 1.]])
    # Orthogonal unit vectors keep each raw coordinate product zero.
    x, y = torch.eye(4).chunk(2)
    actual, _, _ = fosa_block(x, y, q, crit, lambda score, *_: score)
    a, b = gen_masks(4, q, sharpness=17., offset_root=.1, offset_tips=.05)
    weights = (a * a, b * b, a * b, b * a) if orth else (a * a, b * b)
    expected = sum(w.square().mean(-1).sqrt() for w in weights) * torch.log(torch.tensor(2.))
    torch.testing.assert_close(actual, expected)


@pytest.mark.integration
def test_get_config_train_resolves_clip_model_opt_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.compute_dataloader_workers_prefetch",
        lambda *args, **kwargs: (2, 2, {"n_gpus": 1, "n_cpus": 4, "ram": 32}),
    )

    cfg_dict = load_train_config_dict()
    cfg_dict.update({"campaign": "test", "study": "test", "phase": "screen", "arm": "test", "coord": "test", "seed": 42, "dataset": "cub"})
    cfg_dict["model"]["arch"]["model-type"] = "clip-vitb16"
    cfg_dict["opt"]["wd"] = None
    cfg_dict["opt"]["beta2"] = None

    cfg = get_config_train(cfg_dict=cfg_dict)

    assert cfg.opt["wd"] == 0.2
    assert cfg.opt["beta2"] == 0.98
