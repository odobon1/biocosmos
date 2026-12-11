"""
Render stochastic training augmentations for a shuffled subset of the train split as one grid image:
a column per example -- the original image on top, whole and at its own aspect ratio, then a row per
augmentation of it.

python -m tools.aug_viz
"""

from __future__ import annotations

import random
from pathlib import Path

import open_clip
from PIL import Image, ImageOps

from models import CLIP_MODELS, SIGLIP_MODELS
from utils.data import MaybeConvertMode, build_train_augmentation_transforms
from utils.config import get_config_train, load_train_config_dict
from utils.utils import load_split
from utils.paths import paths


NUM_IMAGES = 4
NUM_AUGS = 8
DATASET = "cub"
OUTPUT_PATH = Path("tools/image_aug/aug_viz.png")


def resolve_img_res_from_model(model_type: str) -> int:
    if model_type in CLIP_MODELS:
        model_name, _, quick_gelu = CLIP_MODELS[model_type]
    elif model_type in SIGLIP_MODELS:
        model_name, _, quick_gelu = SIGLIP_MODELS[model_type]
    else:
        raise ValueError(f"Unknown model-type: '{model_type}'")

    _, _, img_pp_inf = open_clip.create_model_and_transforms(
        model_name,
        pretrained=None,
        force_quick_gelu=quick_gelu,
    )

    resize_size = img_pp_inf.transforms[0].size
    if isinstance(resize_size, int):
        return resize_size
    if isinstance(resize_size, tuple):
        return resize_size[0]
    return int(resize_size[0])

def main() -> None:
    if NUM_IMAGES <= 0:
        raise ValueError("NUM_IMAGES must be greater than 0")
    if NUM_AUGS <= 0:
        raise ValueError("NUM_AUGS must be greater than 0")

    cfg_dict = load_train_config_dict()
    cfg_dict.update({"campaign": "tool", "study": "tool", "phase": "screen", "arm": "tool", "coord": "tool", "seed": None, "dataset": DATASET})
    cfg = get_config_train(cfg_dict)

    split = load_split(cfg.dataset, cfg.split["split"])
    train_rows = list(split.get_data("train"))
    random.shuffle(train_rows)

    n_imgs = min(NUM_IMAGES, len(train_rows))
    if n_imgs < NUM_IMAGES:
        print(f"WARNING: requested {NUM_IMAGES} images but train split only has {len(train_rows)}; exporting {n_imgs}.")

    img_res = resolve_img_res_from_model(cfg.model["arch"]["model-type"])
    augmenter = build_train_augmentation_transforms(img_res, aug_cfg=cfg.aug_cfg)
    convert_mode = MaybeConvertMode()
    imgs_root = paths["imgs"][cfg.dataset]
    grid = Image.new("RGB", (n_imgs * img_res, (1 + NUM_AUGS) * img_res))

    for img_idx, row in enumerate(train_rows[:n_imgs]):
        source_path = imgs_root / row["rfpath"]
        with Image.open(source_path) as opened_image:
            image = opened_image.convert("RGB")

        # the original, shrunk to fit its cell uncropped; the rest of the cell is left white
        grid.paste(ImageOps.pad(image, (img_res, img_res), color="white"), (img_idx * img_res, 0))

        for aug_idx in range(NUM_AUGS):
            aug_image = augmenter(image)
            aug_image = convert_mode(aug_image)
            grid.paste(aug_image, (img_idx * img_res, (1 + aug_idx) * img_res))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    grid.save(OUTPUT_PATH, format="PNG")

    print(f"Exported {n_imgs} images x {NUM_AUGS} augmentations to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
