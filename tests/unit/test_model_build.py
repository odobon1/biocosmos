"""
What VLMWrapper.__init__ hands open_clip when it builds the model: the real constructor runs here, up to open_clip's
model factory, which is stood in for -- its arguments are what is checked, against open_clip's own config classes.
And where it gets a model's pretrained files from: the HF cache, and the Hub for what the cache doesn't hold.
"""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from open_clip.model import CLIPVisionCfg

import models
from models import SigLIPWrapper


class _FakeOpenClipModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(4.6))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def set_grad_checkpointing(self, enable):
        pass


def test_siglip_dropout_reaches_open_clip_as_a_vision_config_it_accepts(monkeypatch):
    # a SigLIP model's dropout rates go to open_clip inside the vision config, which open_clip builds its
    # CLIPVisionCfg from: every key has to be one of that class's fields, and each rate has to land in its own
    resize, norm = SimpleNamespace(size=(224, 224)), SimpleNamespace(mean=(0.5,) * 3, std=(0.5,) * 3)
    pp = SimpleNamespace(transforms=[resize, resize, norm])
    handed = {}

    def create_model_and_transforms(*args, **kwargs):
        handed.update(kwargs)
        return _FakeOpenClipModel(), pp, pp

    monkeypatch.setattr(models.open_clip, "create_model_and_transforms", create_model_and_transforms)
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda name: (lambda txts: torch.zeros(1)))
    monkeypatch.setattr(models.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(models.dist, "get_world_size", lambda: 1)
    patch_dropout, proj_head, stoch_depth = 0.25, 0.125, 0.0625
    config = SimpleNamespace(
        model={"arch": {"model-type": "siglip-vitb16", "siglip": {"vis-proj-head": None}},
               "dropout": {"patch-dropout": patch_dropout, "siglip": {"proj-head": proj_head, "stoch-depth": stoch_depth}}},
        device=torch.device("cpu"), hw=SimpleNamespace(act_chkpt=False), general={"img-norm": "base"},
        loss={"crit": "bce", "blend": {"lambda": 0.0, "type": "loss"},
              "logits": {"scalars": {"shared": True, "scale": {"init": None, "freeze": False},
                                     "bce": {"bias": {"init": None, "freeze": False}}}}},
    )

    SigLIPWrapper(config)

    vision_cfg = CLIPVisionCfg(**handed["vision_cfg"])
    assert (vision_cfg.patch_dropout, vision_cfg.timm_drop, vision_cfg.timm_drop_path) == (patch_dropout, proj_head, stoch_depth)


def _build_siglip(monkeypatch, missing: tuple = (), vis_proj_head: str | None = None) -> dict:
    """Build a SigLIPWrapper over stood-in open_clip loaders -- the model factory, the released weights' download
    (made on its own under a vision projection head) and the tokenizer -- each finding its files in the HF cache
    unless named in `missing`: that one raises, as the real one does, for as long as the process is in HF offline
    mode. Returns, per loader, the offline mode each of its calls was made in."""
    resize, norm = SimpleNamespace(size=(224, 224)), SimpleNamespace(mean=(0.5,) * 3, std=(0.5,) * 3)
    pp = SimpleNamespace(transforms=[resize, resize, norm])
    calls = {"factory": [], "weights": [], "tokenizer": []}

    def loader(name, miss, found):
        def load(*args, **kwargs):
            calls[name].append(models.hf_constants.HF_HUB_OFFLINE)
            if name in missing and calls[name][-1]:
                raise miss
            return found
        return load

    monkeypatch.setattr(models.open_clip, "create_model_and_transforms",
                        loader("factory", RuntimeError("Failed to download weights"), (_FakeOpenClipModel(), pp, pp)))
    monkeypatch.setattr(models, "download_pretrained", loader("weights", FileNotFoundError("Failed to download file"), "ckpt"))
    monkeypatch.setattr(models.open_clip, "load_checkpoint",
                        lambda model, ckpt_path, strict: SimpleNamespace(missing_keys=[], unexpected_keys=[]))
    monkeypatch.setattr(models.open_clip, "get_tokenizer",
                        loader("tokenizer", OSError("couldn't find them in the cached files"), lambda txts: torch.zeros(1)))
    monkeypatch.setattr(models.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(models.dist, "get_world_size", lambda: 1)
    config = SimpleNamespace(
        model={"arch": {"model-type": "siglip-vitb16", "siglip": {"vis-proj-head": vis_proj_head}}},
        device=torch.device("cpu"), hw=SimpleNamespace(act_chkpt=False), general={"img-norm": "base"},
    )
    SigLIPWrapper(config)
    return calls


@pytest.mark.parametrize("loader, vis_proj_head", [("factory", None), ("weights", "linear"), ("tokenizer", None)])
def test_files_the_hf_cache_lacks_are_fetched_with_offline_mode_lifted_for_that_load_alone(monkeypatch, loader, vis_proj_head):
    # campaign_runner runs every trial in HF offline mode, where a load whose files aren't in the cache fails: that
    # load is made again online, which downloads them into the cache -- and the process is offline again after it
    monkeypatch.setattr(models.hf_constants, "HF_HUB_OFFLINE", True)

    calls = _build_siglip(monkeypatch, missing=(loader,), vis_proj_head=vis_proj_head)

    assert calls.pop(loader) == [True, False]  # offline: a miss; online: fetched
    assert all(mode for modes in calls.values() for mode in modes)  # the loads the cache serves stay offline
    assert models.hf_constants.HF_HUB_OFFLINE is True


def test_a_cached_model_is_built_without_leaving_offline_mode(monkeypatch):
    monkeypatch.setattr(models.hf_constants, "HF_HUB_OFFLINE", True)

    calls = _build_siglip(monkeypatch)

    assert calls == {"factory": [True], "weights": [], "tokenizer": [True]}  # each load made once, offline


@pytest.mark.parametrize("offline", [True, False])
def test_a_load_the_hub_cant_serve_raises_and_leaves_the_offline_mode_as_it_was(monkeypatch, offline):
    monkeypatch.setattr(models.hf_constants, "HF_HUB_OFFLINE", offline)
    modes = []

    def load():
        modes.append(models.hf_constants.HF_HUB_OFFLINE)
        raise OSError("hub unreachable")

    with pytest.raises(OSError):
        models._hf_cached(load)

    assert modes == ([True, False] if offline else [False])  # online, the load asked the Hub itself: it is not asked again
    assert models.hf_constants.HF_HUB_OFFLINE is offline
