"""
The preprocessors emit uint8 and the fp32 cast + normalization happen on-device
(normalize_imgs_u8, via VLMWrapper.prep_imgs). These tests pin the split pipeline to the old
in-worker arithmetic (to_tensor + Normalize): bit-identical, not just close.

The stats normalized with are the ones img_norm selects (VLMWrapper.__init__): the base model's own, or
the dataset's.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize
from torchvision.transforms.functional import to_tensor

import models
from models import CLIPWrapper
from utils.data import (
    MaybeConvertMode,
    MaybePILToTensor,
    make_image_preprocessor_inference,
    normalize_imgs_u8,
)

NORM_MEAN = (0.5, 0.26, 0.71)
NORM_STD = (0.27, 0.31, 0.29)


def _norm_tensors():
    mean = torch.as_tensor(NORM_MEAN, dtype=torch.float32).view(-1, 1, 1)
    std = torch.as_tensor(NORM_STD, dtype=torch.float32).view(-1, 1, 1)
    return mean, std


def _random_pil(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")


def test_normalize_imgs_u8_bit_identical_to_worker_pipeline():
    img = _random_pil(224, 224)
    ref = Normalize(mean=NORM_MEAN, std=NORM_STD)(to_tensor(img))

    mean, std = _norm_tensors()
    out = normalize_imgs_u8(MaybePILToTensor()(img), mean, std)

    assert out.dtype == torch.float32
    assert torch.equal(out, ref)


def test_inference_preprocessor_plus_normalize_matches_old_compose():
    img = _random_pil(320, 260, seed=1)  # non-square, larger than crop -> exercises Resize + CenterCrop
    res = 224

    old_pp = Compose([
        Resize(size=res, interpolation=Image.BICUBIC),
        CenterCrop(size=(res, res)),
        MaybeConvertMode(),
        to_tensor,
        Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    ref = old_pp(img)

    mean, std = _norm_tensors()
    u8 = make_image_preprocessor_inference(res)(img)
    assert u8.dtype == torch.uint8
    assert u8.shape == (3, res, res)
    out = normalize_imgs_u8(u8, mean, std)

    assert torch.equal(out, ref)


def test_normalize_imgs_u8_batched_broadcast():
    imgs = [_random_pil(224, 224, seed=s) for s in range(3)]
    mean, std = _norm_tensors()

    batch = torch.stack([MaybePILToTensor()(img) for img in imgs], dim=0)
    out = normalize_imgs_u8(batch, mean, std)

    for i, img in enumerate(imgs):
        ref = Normalize(mean=NORM_MEAN, std=NORM_STD)(to_tensor(img))
        assert torch.equal(out[i], ref)


def test_normalize_imgs_u8_rejects_non_uint8():
    mean, std = _norm_tensors()
    with pytest.raises(TypeError, match="uint8"):
        normalize_imgs_u8(torch.rand(2, 3, 8, 8), mean, std)


class _FakeOpenClipModel(nn.Module):
    def set_grad_checkpointing(self, enable):
        pass


@pytest.mark.parametrize("img_norm", ["base", "dataset"])
def test_wrapper_normalizes_with_the_stats_img_norm_selects(monkeypatch, img_norm):
    # the real constructor against a stand-in open_clip model, whose released pipeline normalizes with
    # NORM_MEAN / NORM_STD (the trailing Normalize; a Resize's size at [1] gives a CLIP wrapper its img_res)
    resize, norm = SimpleNamespace(size=(32, 32)), SimpleNamespace(mean=NORM_MEAN, std=NORM_STD)
    pp = SimpleNamespace(transforms=[resize, resize, norm])
    monkeypatch.setattr(models.open_clip, "create_model_and_transforms", lambda *a, **k: (_FakeOpenClipModel(), pp, pp))
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda name: (lambda txts: torch.zeros(1)))
    monkeypatch.setattr(models.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(models.dist, "get_world_size", lambda: 1)
    stats_dataset = {"mean": (0.48, 0.5, 0.43), "std": (0.23, 0.22, 0.27)}
    config = SimpleNamespace(
        model={"arch": {"model-type": "clip-vitb16"}}, device=torch.device("cpu"), hw=SimpleNamespace(act_chkpt=False),
        general={"img-norm": img_norm}, norm_stats=stats_dataset if img_norm == "dataset" else None,
    )
    modelw = CLIPWrapper(config)
    modelw.set_image_preprocessors()

    mean, std = (stats_dataset["mean"], stats_dataset["std"]) if img_norm == "dataset" else (NORM_MEAN, NORM_STD)
    img = _random_pil(32, 32, seed=3)
    out = modelw.prep_imgs(modelw.img_pp_inf(img))
    assert torch.equal(out, Normalize(mean=mean, std=std)(to_tensor(img)))
