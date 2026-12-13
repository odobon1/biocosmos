import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from PIL import Image
import numpy as np
from typing import Any, Callable, Dict, List, Mapping, Tuple, Union
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    RandomResizedCrop,
    InterpolationMode,
    RandomHorizontalFlip,
    ColorJitter,
    RandomApply,
    GaussianBlur,
    Lambda,
)
import torchvision.transforms.functional as F
import random
import getpass
import io
import os
import shutil
import tempfile
import time
from pathlib import Path


from utils.text import get_text_generator
from utils.utils import load_pickle, load_json, load_split, shuffle_list
from utils.paths import paths
from utils.config import TrainConfig, _aug_cfg_openclip

import pdb


def _merge_aug_cfg(aug_cfg: Mapping[str, Any] | None) -> dict:
    default_aug_cfg = _aug_cfg_openclip()
    if aug_cfg is None:
        return default_aug_cfg

    aug_cfg = dict(aug_cfg)
    merged = {**default_aug_cfg, **aug_cfg}
    merged["rrcrop"] = {**default_aug_cfg["rrcrop"], **dict(aug_cfg.get("rrcrop", {}))}
    merged["cjit"] = {**default_aug_cfg["cjit"], **dict(aug_cfg.get("cjit", {}))}
    merged["gblur"] = {**default_aug_cfg["gblur"], **dict(aug_cfg.get("gblur", {}))}
    return merged

def build_train_augmentation_transforms(
    img_res: int,
    aug_cfg: Mapping[str, Any] | None = None,
) -> Compose:
    aug_cfg = _merge_aug_cfg(aug_cfg)
    transforms = [
        RandomSquareCrop(),
        RandomResizedCrop(
            size=img_res,
            scale=(aug_cfg["rrcrop"]["scale-min"], 1.0),
            ratio=(1.0, 1.0),
            interpolation=InterpolationMode.BICUBIC,
        )
    ]
    if aug_cfg.get("hflip", False):
        transforms.append(RandomHorizontalFlip())

    if aug_cfg["cjit"]["prob"] != 0.0:
        transforms.append(RandomApply([
            ColorJitter(
                brightness=aug_cfg["cjit"]["brightness"],
                contrast=aug_cfg["cjit"]["contrast"],
                saturation=aug_cfg["cjit"]["saturation"],
                hue=aug_cfg["cjit"]["hue"],
            )
        ], p=aug_cfg["cjit"]["prob"]))

    if aug_cfg["sharpness"]["prob"] != 0.0:
        sharpness_factor = aug_cfg["sharpness"]["factor"]
        sharpness_min = 1.0 / sharpness_factor
        sharpness_max = sharpness_factor
        transforms.append(RandomApply([
            Lambda(
                lambda img: F.adjust_sharpness(
                    img,
                    sharpness_factor=random.uniform(sharpness_min, sharpness_max),
                )
            )
        ], p=aug_cfg["sharpness"]["prob"]))

    if aug_cfg["gblur"]["prob"] != 0.0:
        kernel_size_gb = int(aug_cfg["gblur"]["kernel-size"])
        sigma_min = aug_cfg["gblur"]["sigma"]["min"]
        sigma_max = aug_cfg["gblur"]["sigma"]["max"]
        sigma_min = max(float(sigma_min), 1.0e-6)
        sigma_max = max(float(sigma_max), sigma_min)
        transforms.append(RandomApply([
            GaussianBlur(kernel_size_gb, sigma=(sigma_min, sigma_max))
        ], p=aug_cfg["gblur"]["prob"]))

    return Compose(transforms)

def make_image_preprocessor_inference(
    img_res: int,
):
    """
    Create a preprocessing pipeline for inference.

    Emits uint8 pt[C, H, W]: the fp32 cast + normalization happen on-device
    (VLMWrapper.prep_imgs), so dataloader workers/queues carry 1 byte per element
    instead of 4.

    Args:
        img_res (int): Image resolution

    Returns:
        Compose: A torchvision Compose object with the preprocessing steps
    """
    pp_inf = Compose([
        Resize(
            size=img_res,
            interpolation=InterpolationMode.BICUBIC,
        ),
        CenterCrop(size=(img_res, img_res)),
        MaybeConvertMode(),
        MaybePILToTensor(),
    ])
    return pp_inf

def make_image_preprocessor_train(
    img_res: int,
    aug_cfg: Mapping[str, Any] | None = None,
):
    """
    Create a preprocessing pipeline for training.

    Emits uint8 pt[C, H, W]: the fp32 cast + normalization happen on-device
    (VLMWrapper.prep_imgs), so dataloader workers/queues carry 1 byte per element
    instead of 4. All augmentations run on the PIL image (uint8 domain), so this
    loses nothing vs converting to fp32 in the worker.

    Args:
        img_res (int): Image resolution

    Returns:
        Compose: A torchvision Compose object with the preprocessing steps
    """
    pp_train = Compose(
        list(build_train_augmentation_transforms(img_res, aug_cfg=aug_cfg).transforms)
        + [
            MaybeConvertMode(),
            MaybePILToTensor(),
        ]
    )
    return pp_train

class RandomSquareCrop:
    """Cut a non-square image to a randomly positioned square whose side is the image's shorter side; a
    square image passes through untouched, with no random draw.

    The crop after it (RandomResizedCrop, ratio 1.0) takes a square holding at least `scale-min` of the
    image's area, and falls back to a fixed center crop when none fits -- which is every image whose
    long / short side ratio exceeds 1 / scale-min. Squared first, every image has room for it."""
    def __call__(self, image):
        w, h = F.get_image_size(image)
        if w == h:
            return image
        side = min(w, h)
        left = int(torch.randint(0, w - side + 1, (1,)))
        top = int(torch.randint(0, h - side + 1, (1,)))
        return F.crop(image, top, left, side, side)

# helper for make_image_preprocessor_inference() and make_image_preprocessor_train()
class MaybeConvertMode:
    def __call__(self, image):
        # convert PIL image to RGB if needed
        if hasattr(image, "mode") and image.mode != "RGB":
            image = image.convert("RGB")
        return image

# helper for make_image_preprocessor_inference() and make_image_preprocessor_train()
class MaybePILToTensor:
    def __call__(self, image):
        import torch
        from torchvision.transforms.functional import pil_to_tensor
        # avoid double-conversion
        if isinstance(image, torch.Tensor):
            return image
        return pil_to_tensor(image)  # uint8 pt[C, H, W], no scaling

def normalize_imgs_u8(imgs, norm_mean, norm_std):
    """
    uint8 pt[..., C, H, W] (as emitted by the preprocessors) -> normalized fp32, replicating the
    worker-side to_tensor + Normalize arithmetic exactly: float()/255, then sub(mean)/div(std),
    with fp32 mean/std of shape [C, 1, 1] on the same device. Bit-identical to the old in-worker
    pipeline (fp32 elementwise ops are correctly rounded on CPU and CUDA alike).
    """
    if imgs.dtype != torch.uint8:
        raise TypeError(f"expected uint8 images from the preprocessors, got {imgs.dtype}")
    # 255 as a 0-dim device tensor: CUDA's scalar-divisor fast path multiplies by the reciprocal
    # (~1 ulp off true division); a tensor divisor keeps true division, matching to_tensor bitwise
    u8_max = torch.full((), 255.0, dtype=torch.float32, device=imgs.device)
    return imgs.float().div_(u8_max).sub_(norm_mean).div_(norm_std)

def assemble_data_index(data_indexes: Dict[str, Any], partition: str) -> List[Dict[str, Any]]:
    """Assemble the flat data-index list for `partition` from the nested data_indexes dict.

    Raw partitions return their underlying list; composite partitions concatenate:
      - "trainval" = train + val(id) + val(ood)
      - "whole"    = train + val(id) + val(ood) + test(id) + test(ood)
    """
    raw = {
        "train":    data_indexes["train"],
        "val_id":   data_indexes["val"]["id"],
        "val_ood":  data_indexes["val"]["ood"],
        "test_id":  data_indexes["test"]["id"],
        "test_ood": data_indexes["test"]["ood"],
    }
    if partition in raw:
        return raw[partition]
    if partition == "trainval":
        return raw["train"] + raw["val_id"] + raw["val_ood"]
    if partition == "whole":
        return raw["train"] + raw["val_id"] + raw["val_ood"] + raw["test_id"] + raw["test_ood"]
    raise KeyError(
        f"Unknown partition '{partition}'; valid: "
        "train, val_id, val_ood, test_id, test_ood, trainval, whole"
    )


class Split:
    def __init__(
        self,
        data_indexes: Dict[str, Any],
        enc2cid: Dict[int, str],
        nshot: Dict[str, Any],
        class_counts: Dict[str, np.ndarray],
        norm_stats: Dict[str, Dict[str, Tuple[float, ...]]],
        allocs: Dict[str, Dict[str, Any]],
    ) -> None:
        self._data_indexes = data_indexes
        self.enc2cid = enc2cid
        self.nshot = nshot
        self.class_counts = class_counts
        self.norm_stats = norm_stats  # {train, trainval, whole: {mean, std: (R, G, B)}}, [0, 1] pixel scale
        # {val_id, test_id, val_ood, test_ood: the partition's allocation record -- {n_draws: the units (OOD: classes,
        # ID: examples) its draw was to take, n_units: the units of the pool the draw started from, n_singles: the
        # units set aside before the draw (ID: the examples of single-example classes), alloc_frac: the fraction of
        # the dataset it was to hold, sparse_cutoff: the strata of up to that many units were the stratified
        # sampler's sparse stage's, the larger ones sklearn's; None for a partition that was not sampled}}
        self.allocs = allocs

    def get_data(self, partition: str) -> List[Dict[str, Any]]:
        return assemble_data_index(self._data_indexes, partition)

def shuffle_seed(seed: int) -> int:
    """The base seed of a trial's train shuffles, for the trial's seed. A train sampler seeds its shuffle number i (an
    epoch's, a chained permutation's) with base + i, and trial seeds are consecutive: with the trial seed itself as
    the base, trial s + 1 would train on trial s's shuffles one step late. A hash of the trial seed sets the trials'
    sequences apart (32 bits: all a torch.Generator seed keeps)."""
    return int(np.random.SeedSequence(seed).generate_state(1)[0])

class EpochEncodingDistributedSampler(DistributedSampler):
    """DistributedSampler that encodes the epoch into each yielded index.

    Yields ``epoch * len(dataset) + raw_idx`` so that ImageTextDataset can derive
    a per-(epoch, item) augmentation seed without needing to know the epoch itself.
    """
    def __iter__(self):
        epoch_offset = self.epoch * len(self.dataset)
        return (idx + epoch_offset for idx in super().__iter__())

class ChainShuffleDistributedSampler(DistributedSampler):
    """DistributedSampler for train sets smaller than cfg.general["chain-floor"]: batches are cut from ONE
    continuous stream of independently shuffled permutations of the dataset, decoupling epoch
    length (and max batch size) from dataset size. Epoch e yields the stream window
    [e * examps_per_pass, (e + 1) * examps_per_pass), so the permutation tail that doesn't fit one
    epoch's batch-aligned window isn't dropped -- it leads the next epoch's window (when
    batch_size > len(dataset), whole permutations' worth can wrap). Every aligned block of
    len(dataset) consecutive stream examples covers the dataset exactly once. Yields
    stream-encoded indexes (idx_perm * len(dataset) + raw_idx) so ImageTextDataset derives a
    distinct augmentation seed for each copy of an item."""

    def __init__(self, dataset, examps_per_pass, seed=0, num_replicas=None, rank=None):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=True, seed=seed, drop_last=True)
        # strided rank slicing needs equal per-rank counts; holds since examps_per_pass is a
        # multiple of batch_size, itself a multiple of world_size
        assert examps_per_pass % self.num_replicas == 0
        self.examps_per_pass = examps_per_pass

    def __iter__(self):
        n = len(self.dataset)
        start = self.epoch * self.examps_per_pass
        perms = []
        for idx_perm in range(start // n, (start + self.examps_per_pass - 1) // n + 1):
            g = torch.Generator()
            g.manual_seed(self.seed + idx_perm)
            perms.append(torch.randperm(n, generator=g) + idx_perm * n)
        window = torch.cat(perms)[start % n:start % n + self.examps_per_pass]
        return iter(window[self.rank::self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.examps_per_pass // self.num_replicas

class ExactDistributedSampler(Sampler[int]):
    """
    Distributed sampler that assigns each dataset index to exactly one rank.

    Unlike torch's DistributedSampler(drop_last=False), this sampler does not pad
    to make every rank see the same number of examples.
    """

    def __init__(
        self,
        dataset: Dataset,
        shuffle: bool = False,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.shuffle = shuffle
        self.seed = seed
        self.rank = dist.get_rank()
        self.num_replicas = dist.get_world_size()
        self.epoch = 0

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            indices = shuffle_list(indices, self.seed + self.epoch)
        return iter(indices[self.rank::self.num_replicas])

    def __len__(self) -> int:
        n = len(self.dataset)
        remaining = max(n - self.rank, 0)
        return (remaining + self.num_replicas - 1) // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

def dpath_img_cache_staged(dataset):
    """Node-local staging dir for a dataset's image pack. Root is picked cluster-agnostically: SLURM_TMPDIR,
    else TMPDIR (schedulers that provide a per-job node-local scratch set one of these), else /tmp. Keyed by
    user since /tmp is shared across users on a node."""
    root = os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir()
    return Path(root) / f"img_cache-{getpass.getuser()}" / dataset

def _img_cache_staged_valid(dpath_src, dpath_staged):
    """A staged pack is complete+current iff its meta.json (copied LAST during staging) byte-matches the
    source's (a rebuilt source pack changes `created` => stale) and pack.bin has the recorded size."""
    fpath_meta = dpath_staged / "meta.json"
    if not fpath_meta.exists():
        return False
    if fpath_meta.read_bytes() != (dpath_src / "meta.json").read_bytes():
        return False
    # tolerate partial eviction: a /tmp reaper can age out pack.bin/index.pkl (pack reads don't reliably
    # refresh atime under relatime) while the frequently-read meta.json survives -- classify as invalid, don't crash
    fpath_pack = dpath_staged / "pack.bin"
    if not fpath_pack.exists() or not (dpath_staged / "index.pkl").exists():
        return False
    return fpath_pack.stat().st_size == load_json(fpath_meta)["total_bytes"]

def stage_img_cache(dataset):
    """Ensure dataset's image pack (pack.bin + index.pkl + meta.json) is staged on node-local disk; return
    seconds spent. Concurrency-safe via flock on the node-local FS -- no torch.distributed dependency, so it
    works for 1 or N ranks and even concurrent jobs on the same node: the first process copies while the rest
    block on the lock, then take the already-staged fast path."""
    import fcntl  # Unix-only; imported here so utils.data stays importable on Windows (e.g. unpickling splits)
    t0 = time.perf_counter()
    dpath_src = paths["img_cache"] / dataset
    if not (dpath_src / "meta.json").exists():
        raise FileNotFoundError(
            f"use-img-cache is enabled but there is no image pack for '{dataset}' at {dpath_src} -- "
            f"build it first: python -m tools.build_img_cache"
        )
    dpath_staged = dpath_img_cache_staged(dataset)
    if _img_cache_staged_valid(dpath_src, dpath_staged):  # lock-free fast path: files are immutable once marked
        return time.perf_counter() - t0
    dpath_staged.mkdir(parents=True, exist_ok=True)
    with open(dpath_staged.parent / f".{dataset}.lock", "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        if _img_cache_staged_valid(dpath_src, dpath_staged):  # another proc staged it while we waited
            return time.perf_counter() - t0
        # drop stale/partial files (marker first) so the space check sees the reclaimable space and a
        # rebuilt-pack restage's transient footprint stays ~1x pack size instead of 2x
        (dpath_staged / "meta.json").unlink(missing_ok=True)
        for fpath_stale in dpath_staged.iterdir():
            fpath_stale.unlink()
        total_bytes = load_json(dpath_src / "meta.json")["total_bytes"]
        free = shutil.disk_usage(dpath_staged).free
        if free < total_bytes * 1.02:
            raise RuntimeError(
                f"staging '{dataset}' image pack needs {total_bytes / 1e9:.1f} GB but node-local "
                f"{dpath_staged} has only {free / 1e9:.1f} GB free"
            )
        print(f"[img cache] staging '{dataset}' ({total_bytes / 1e9:.1f} GB) -> {dpath_staged} ...", flush=True)
        for fname in ("pack.bin", "index.pkl", "meta.json"):  # meta.json last: it is the completion marker
            fpath_tmp = dpath_staged / f"{fname}.tmp"
            shutil.copyfile(dpath_src / fname, fpath_tmp)
            os.replace(fpath_tmp, dpath_staged / fname)
        print(f"[img cache] staged '{dataset}' in {time.perf_counter() - t0:.1f} s", flush=True)
    return time.perf_counter() - t0

_cache_indexes = {}  # dataset -> index dict, shared across the ImageTextDataset instances of one process

def _load_cache_index(dataset, dpath_staged):
    if dataset not in _cache_indexes:
        _cache_indexes[dataset] = load_pickle(dpath_staged / "index.pkl")
    return _cache_indexes[dataset]

class ImageTextDataset(Dataset):

    def __init__(
        self,
        index_data,
        enc2cid,
        text_template,
        img_pp,
        config,
    ):
        self.index_data = index_data
        self.enc2cid = enc2cid
        self.text_template = text_template
        self.img_pp = img_pp
        self.dataset = config.dataset
        self.text_generator = get_text_generator(self.dataset)
        self._aug_seed = getattr(config, "seed", None)

        self.use_img_cache = config.use_img_cache
        if self.use_img_cache:
            stage_img_cache(self.dataset)
            self._fpath_cache_pack = dpath_img_cache_staged(self.dataset) / "pack.bin"
            self._cache_index = _load_cache_index(self.dataset, dpath_img_cache_staged(self.dataset))
            # file handle opened lazily per process: DataLoader workers fork after __init__, and a handle
            # must belong to the process that reads through it. Reads go through os.pread rather than an
            # mmap: mapped pack pages count toward each worker's RSS, and SLURM's proc-summed MaxRSS
            # (what the cluster watchdog polices) double-counts them across workers -- a large pack reads
            # as TBs "used" against the job's request. pread serves from the same page cache without the
            # pages ever entering process RSS.
            self._cache_file = None

        self.n_examples = len(self.index_data)

        self.class_data = load_pickle(paths["metadata"][self.dataset] / "class_data.pkl")
        self.rank_encs = load_pickle(paths["metadata"][self.dataset] / "rank_encs.pkl")

        self.missing_class_data_cids = {
            cid
            for datum in self.index_data
            if (cid := self.enc2cid[datum["class_enc"]]) not in self.class_data
        }
        if self.missing_class_data_cids:
            print(
                "WARNING: Missing class_data for "
                f"{len(self.missing_class_data_cids)} class ids in dataset rows; "
                "using cid-based fallback metadata."
            )

    def __len__(self):
        return self.n_examples
    
    def __getitem__(self, encoded_idx):
        """
        Get processed image tensor, class encoding, and generated text.
        encoded_idx --> example (preprocessed image, class encoding, text)

        encoded_idx encodes both the epoch and the item: encoded_idx = epoch * n_examples + raw_idx.
        This allows augmentation to be seeded per (epoch, item) without passing epoch explicitly
        to workers, which is needed for cross-session reproducibility with persistent workers.

        This method gets called in a background thread/process to prepare batch N+1 while GPU and main process are
        processing batch N.

        Args:
        - encoded_idx --- [int] --- Epoch-encoded example index

        Returns:
        - [torch.Tensor]
        - [int]
        - [str]
        """
        idx = encoded_idx % self.n_examples

        class_enc = self.index_data[idx]["class_enc"]
        cid = self.enc2cid[class_enc]
        meta = self.index_data[idx]["meta"]

        rank_encs = []
        class_data_cid = self.class_data.get(cid)

        for rank_name, rank_map in self.rank_encs.items():
            rank_value = class_data_cid.get(rank_name)
            rank_encs.append(rank_map.get(rank_value, -1))

        text = self.text_generator.generate(class_data_cid, self.text_template, meta)

        if self._aug_seed is not None:
            random.seed(self._aug_seed + encoded_idx)
            torch.manual_seed(self._aug_seed + encoded_idx)

        # load + preprocess image
        if self.use_img_cache:
            if self._cache_file is None:
                self._cache_file = open(self._fpath_cache_pack, "rb")
            offset, length = self._cache_index[self.index_data[idx]["rfpath"]]
            img = Image.open(io.BytesIO(os.pread(self._cache_file.fileno(), length, offset))).convert("RGB")
        else:
            img = Image.open(paths["imgs"][self.dataset] / self.index_data[idx]["rfpath"]).convert("RGB")
        img_t = self.img_pp(img)

        targ_data = {
            "class_enc": class_enc,
            "rank_encs": rank_encs,
            "cid": cid,
            "meta": meta,
            "dataset": self.dataset,
        }

        return img_t, text, class_enc, targ_data

def collate_fn(subbatch):
    imgs_sb, texts_sb, class_encs_sb, targ_data_sb = zip(*subbatch)
    imgs_sb = torch.stack(imgs_sb, dim=0)  # pt[SB, C, H, W]
    class_encs_sb = torch.tensor(class_encs_sb)  # pt[SB]
    return imgs_sb, texts_sb, class_encs_sb, targ_data_sb

def build_cid2enc(index_data, enc2cid):
    cid2enc = {}
    for datum in index_data:
        class_enc = datum["class_enc"]
        cid2enc[enc2cid[class_enc]] = class_enc
    return cid2enc

def spawn_partition_data(config: TrainConfig, partition: str, eval_pt: str = "val"):
    """

    Args:
    - split_type --- [str] --- "train" / "id" / "ood"
    - split --- [str] --- Name of the split directory e.g. "A" / "B" / etc.
    - eval_pt --- [str] --- Eval tier an "id"/"ood" partition resolves against: "val" (val_id/val_ood) or
      "test" (test_id/test_ood); inert for the train partitions
    """
    split = load_split(config.dataset, config.split["split"])
    if partition in ("train", "trainval"):
        index_data = split.get_data(partition)
    else:
        index_data = split.get_data(f"{eval_pt}_{partition}")
    cid2enc = build_cid2enc(index_data, split.enc2cid)
    return index_data, cid2enc, split.enc2cid

def spawn_partition_indexes_txts(cid2enc, text_template, dataset):
    """
    
    Args:
    - cid2enc --- [dict(cid --> class enc)] --- generated by spawn_partition_data()
    """

    index_text_cids = list(cid2enc.keys())
    index_text_class_encs = list(cid2enc.values())
    class_data = load_pickle(paths["metadata"][dataset] / "class_data.pkl")
    text_generator = get_text_generator(dataset)

    index_text = []
    missing_cids = []
    for cid in index_text_cids:
        class_data_cid = class_data.get(cid)
        if class_data_cid is None:
            missing_cids.append(cid)
            class_data_cid = {
                "species": cid,
                "genus": cid,
                "common_name": None,
            }
        index_text.append(text_generator.generate(class_data_cid, text_template))

    if missing_cids:
        print(
            "WARNING: Missing class_data for "
            f"{len(missing_cids)}/{len(index_text_cids)} class ids while generating text indexes; "
            "using cid fallback text for missing entries."
        )

    return index_text, torch.tensor(index_text_class_encs)

def spawn_dataloader(
    index_data: List[Dict[str, Union[int, str]]],
    enc2cid: Dict[int, str],
    text_template: List[List[str]],
    config,
    shuffle: bool,
    drop_last: bool,
    img_pp: Callable,
    exact_distributed: bool = False,
    persistent_workers: bool = True,
) -> Tuple[DataLoader, float | None]:
    """

    Args:
    - index_data ------ Data indexes: Class encodings, relative filepaths to images, species ID's, sex
    - text_template --- List of text prepending selections that are randomly picked from to assemble train texts
    - config ---------- contains 1. batch_size (int), 2. n_workers (int) ~ Parallelism, 
                        3. prefetch_factor (int) ~ How many batches each worker 
                        will load in advance; Higher prefetch_factor increases throughput, higher RAM cost; Only 
                        takes effect when n_workers > 0
    - shuffle --------- Whether to shuffle examples between cycles
    - drop_last ------- Whether to drop partial batch at the end of epoch (only need this arg for train)
    - img_pp ---------- The image preprocessor          
    """

    dataset = ImageTextDataset(index_data, enc2cid, text_template, img_pp, config)

    if exact_distributed:
        sampler = ExactDistributedSampler(
            dataset,
            shuffle=shuffle,
            seed=getattr(config, "seed", 0),
        )
    elif shuffle and config.chain_perms:
        sampler = ChainShuffleDistributedSampler(
            dataset,
            examps_per_pass=config.examps_per_pass,
            seed=shuffle_seed(config.seed),
        )
    else:
        sampler = EpochEncodingDistributedSampler(
            dataset,
            shuffle=shuffle,
            seed=shuffle_seed(config.seed),
            drop_last=drop_last,
        )
    SB = config.general["batch-size"] // dist.get_world_size()
    dataloader = DataLoader(
        dataset,
        batch_size=SB,
        shuffle=False,
        num_workers=config.n_workers,
        pin_memory=config.hw.pin_memory,  # (True) speeds up host --> GPU copies, higher RAM cost
        prefetch_factor=config.prefetch_factor,
        collate_fn=collate_fn,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        sampler=sampler,
        timeout=config.hw.dataloader_timeout,  # a stuck fetch raises instead of idling the GPUs forever
    )

    return dataloader

def gen_text(
    class_data_cid: Mapping[str, Any],
    combo_temp,
    dataset: str,
    meta: Mapping[str, Any] | None = None,
):
    return get_text_generator(dataset).generate(class_data_cid, combo_temp, meta)

_PENULT_KEY: dict[str, str] = {
    "cub": "genus",
    "leps": "genus",
}

def load_cid_2_penult(dataset: str) -> dict:
    class_data = load_pickle(paths["metadata"][dataset] / "class_data.pkl")
    key = _PENULT_KEY[dataset]
    return {cid: entry[key] for cid, entry in class_data.items()}

def load_cid_2_nshot(dataset: str, split: str, eval_pt: str):
    """(cid -> n-shot bucket name, ordered bucket names) for the n-shot buckets of the partition tier `eval_pt`:
    'val' the validation partition's ('train/val' -- the same buckets the learning curves use), 'test' the test
    partition's ('trainval/test' -- the buckets test.py scores by)."""
    sp = load_split(dataset, split)
    bucket_key = {"val": "train/val", "test": "trainval/test"}[eval_pt]
    cid_2_nshot = {cid: name for name in sp.nshot["names"] for cid in sp.nshot["buckets"][bucket_key][name]}
    return cid_2_nshot, list(sp.nshot["names"])
