"""
What VLMWrapper.__init__ hands open_clip when it builds the model: the real constructor runs here, up to open_clip's
model factory, which is stood in for -- its arguments are what is checked, against open_clip's own config classes.
"""
from types import SimpleNamespace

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
