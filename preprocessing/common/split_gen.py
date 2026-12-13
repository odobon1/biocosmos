import bisect
import copy
import io
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Arc, Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from typing import Dict, List, Tuple, Set, Optional, Any
from pathlib import Path
import pandas as pd

from utils.data import Split, assemble_data_index
from utils.utils import save_pickle, seed_libs, load_pickle
from utils.paths import paths, DATASET_ALIAS2NAME
from utils.config import get_config_splits, load_strat_dist_config_dict


class GenSplitDataManager:

    dataset = None
    cfg_dataset = None  # the dataset's block of the split config: its alloc-frac and ood-tol-frac

    class_data = None

    dpath_split = None
    dpath_figs = None
    dpath_split_dev = None

    @staticmethod
    def setup(dataset):
        GenSplitDataManager.dataset = dataset
        GenSplitDataManager.cfg = cfg = get_config_splits()
        GenSplitDataManager.cfg_dataset = getattr(cfg, dataset)
        print(f"Generating split: '{cfg.split}'...")
        seed_libs(cfg.seed, seed_torch=False)
        GenSplitDataManager.class_data = load_pickle(paths["metadata"][dataset] / "class_data.pkl")

        GenSplitDataManager.dpath_split = paths["metadata"][dataset] / f"splits/{cfg.split}"
        GenSplitDataManager.dpath_figs = GenSplitDataManager.dpath_split / "figures"
        GenSplitDataManager.dpath_split_dev = paths["metadata"][dataset] / "splits/dev"

    @staticmethod
    def get_cids():
        return sorted(GenSplitDataManager.class_data.keys())


def build_penult_2_cids(cids, cid_2_penult):
    penult_2_cids = defaultdict(list)
    for cid in cids:
        penult = cid_2_penult[cid]
        penult_2_cids[penult].append(cid)
    return penult_2_cids

def strat_sample_partition(
    n_strata: int,
    n_draws: int,
    n_units_2_strata: Dict[int, List[str]],
    stratum_2_units: Dict[str, List[str | Tuple[str, int]]],
    units: Set[str | Tuple[str, int]],
    seed: int = None,
) -> Tuple[
    Set[str | Tuple[str, int]],
    Set[str | Tuple[str, int]],
    int,
]:

    def compute_stratum_hits(n_draws, n_strata):
        stratum_hits = [n_draws // n_strata] * n_strata
        plus_ones = n_draws % n_strata
        for i in range(plus_ones):
            stratum_hits[i] += 1
        return stratum_hits

    rng = random.Random(seed)

    units_rem = copy.deepcopy(units)
    units_eval = []

    n_units_rem = len(units_rem)
    n_strata_rem = n_strata
    n_draws_rem = n_draws

    max_count_bucket = max(n_units_2_strata.keys()) if len(n_units_2_strata) > 0 else 0
    i = 0
    while True:
        i += 1
        strata_i = list(n_units_2_strata[i])
        if strata_i:
            n_strata_i = len(strata_i)
            n_units_i = n_strata_i * i
            n_draws_i = round(n_units_i * n_draws_rem / n_units_rem)

            rng.shuffle(strata_i)
            stratum_hits = compute_stratum_hits(n_draws_i, n_strata_i)

            for idx, k in enumerate(stratum_hits):
                stratum = strata_i[idx]
                unit_hits = rng.sample(stratum_2_units[stratum], k)
                units_eval += unit_hits

            n_units_rem -= n_units_i
            n_strata_rem -= n_strata_i
            n_draws_rem -= n_draws_i

        # bucket size at which proportional drawing yields exactly 1 unit per stratum
        # phase 1 exit threshold uses same live ratio as draw calculation
        if i >= (n_units_rem / n_draws_rem) - 1 and (n_draws_rem >= n_strata_rem or n_strata_rem == 0):
            break

        if i >= max_count_bucket:
            break

    if n_draws_rem > 0 and n_strata_rem > 0:
        strata_rem = []
        units_counts_rem = []

        for count in sorted(list(n_units_2_strata.keys())):
            if count <= i:
                continue

            strata = n_units_2_strata[count]
            for stratum in strata:
                strata_rem += [stratum] * count
                units_stratum = stratum_2_units[stratum]
                for unit in units_stratum:
                    units_counts_rem += [(unit, count)]

        _, units_counts_strat2 = train_test_split(
            units_counts_rem,
            stratify=strata_rem,
            test_size=n_draws_rem,
            shuffle=True,
            random_state=seed,
        )

        units_counts_strat2.sort(key=lambda x: (x[1], x[0]))
        units_strat2, _ = zip(*units_counts_strat2)
        units_eval += units_strat2

    units_pt = set(units_eval)
    units_rem -= units_pt

    # i: the draw's sparse cutoff -- the strata of up to i units were the sparse stage's, the larger ones sklearn's
    return units_pt, units_rem, i

# An eval partition's allocation record ("alloc"), kept on the split (Split.allocs, by partition):
#   n_draws         the units its draw was to take -- classes (OOD) / examples (ID)
#   n_units         the units of the pool the draw started from
#   n_singles       the units set aside before the draw, no part of its pool: the examples of single-example classes
#                   (ID; an OOD draw sets none aside)
#   alloc_frac      the fraction of the whole dataset the partition was to hold (the config's alloc-frac for the dataset)
#   sparse_cutoff   the draw's, from strat_sample_partition()
# A partition that was predefined rather than drawn has the record its draw would have had, with no sparse cutoff
# (None) -- predefined_alloc_ood() / predefined_alloc_id().

def strat_sample_partition_ood(
    ekeys_pool: Set[Tuple[str, int]],
    cid_2_penult: Dict[str, str],
    n_cids_all: int,
    n_examps_all: int,
):
    """
    Pick exactly round(n_cids_all * alloc_frac) classes for OOD-val,
    stratified by penultimate class. The draw is redrawn under the next seed
    until its examples are within the dataset's ood-tol-frac of alloc_frac of
    all examples (an ood-tol-frac of 1 takes the first draw: no fraction is
    further than that from another).
    """
    alloc_frac = GenSplitDataManager.cfg_dataset["alloc-frac"]
    ood_tol_frac = GenSplitDataManager.cfg_dataset["ood-tol-frac"]

    cid2sidxs_pool = build_cid2sidxs(ekeys_pool)
    cids_pool = set(cid2sidxs_pool.keys())
    n_cids_pt = round(n_cids_all * alloc_frac)

    penult_2_cids = defaultdict(list)
    for cid in sorted(cids_pool):
        penult_2_cids[cid_2_penult[cid]].append(cid)

    n_units_2_strata_penult_lvl = defaultdict(list)
    for penult, cids in penult_2_cids.items():
        n_units_2_strata_penult_lvl[len(cids)].append(penult)

    sample_once_more = True
    i = 0
    while sample_once_more:
        i += 1
        if i % 10_000 == 0 and i > 0:
            print(f"Warning: {i / 1_000}k seeds searched and no OOD partition found satisfying ood-tol-frac={ood_tol_frac}")
        
        cids_pt, cids_rem, sparse_cutoff = strat_sample_partition(
            n_strata=len(penult_2_cids),
            n_draws=n_cids_pt,
            n_units_2_strata=n_units_2_strata_penult_lvl,
            stratum_2_units=penult_2_cids,
            units=set(cids_pool),
            seed=GenSplitDataManager.cfg.seed + i,
        )

        ekeys_pt = {
            (cid, sidx)
            for cid in cids_pt
            for sidx in cid2sidxs_pool[cid]
        }
        frac_examps_pt = len(ekeys_pt) / n_examps_all
        sample_once_more = abs(frac_examps_pt - alloc_frac) > ood_tol_frac

    ekeys_rem = {
        (cid, sidx)
        for cid in cids_rem
        for sidx in cid2sidxs_pool[cid]
    }

    alloc = {
        "n_draws": n_cids_pt,
        "n_units": len(cids_pool),
        "n_singles": 0,
        "alloc_frac": alloc_frac,
        "sparse_cutoff": sparse_cutoff,
    }

    return ekeys_pt, ekeys_rem, alloc

def strat_sample_partition_id(
    ekeys_pool: Set[Tuple[str, int]], 
    n_examps_all: int,
) -> Tuple[
    Set[Tuple[str, int]],
    Set[Tuple[str, int]],
    Dict[str, Any],
]:

    cid2sidxs_pool = build_cid2sidxs(ekeys_pool)
    cids_pool = set(cid2sidxs_pool.keys())

    cids_pool_singles = {
        cid
        for cid in sorted(cids_pool)
        if len(cid2sidxs_pool[cid]) == 1
    }
    cids_pool_multis = cids_pool - cids_pool_singles

    ekeys_pool_multis = {
        (cid, sidx)
        for cid in cids_pool_multis
        for sidx in cid2sidxs_pool[cid]
    }

    alloc_frac = GenSplitDataManager.cfg_dataset["alloc-frac"]
    n_examps_pt = round(n_examps_all * alloc_frac)

    n_units_2_strata_leaf_lvl = defaultdict(list)
    cid_2_ekeys_pool_multis = defaultdict(list)

    for cid in sorted(cids_pool_multis):
        ekeys_pool_multis_cid = [(cid, sidx) for sidx in sorted(cid2sidxs_pool[cid])]
        cid_2_ekeys_pool_multis[cid] = ekeys_pool_multis_cid
        n_units_2_strata_leaf_lvl[len(ekeys_pool_multis_cid)].append(cid)

    n_units_pool = len(ekeys_pool_multis)
    ekeys_pt, ekeys_pool_multis, sparse_cutoff = strat_sample_partition(
        n_strata=len(cids_pool_multis),
        n_draws=n_examps_pt,
        n_units_2_strata=n_units_2_strata_leaf_lvl,
        stratum_2_units=cid_2_ekeys_pool_multis,
        units=ekeys_pool_multis,
        seed=GenSplitDataManager.cfg.seed,
    )

    ekeys_singles = {
        (cid, cid2sidxs_pool[cid][0])
        for cid in sorted(cids_pool_singles)
    }
    ekeys_pool = ekeys_pool_multis | ekeys_singles

    alloc = {
        "n_draws": n_examps_pt,
        "n_units": n_units_pool,
        "n_singles": len(cids_pool_singles),
        "alloc_frac": alloc_frac,
        "sparse_cutoff": sparse_cutoff,
    }

    return ekeys_pt, ekeys_pool, alloc

def strat_sample_ood_id(
    ekeys_pool: Set[Tuple[str, int]],
    n_cids_all: int,
    n_examps_all: int,
    cid_2_penult: Dict[str, str],
) -> Tuple[
    Set[Tuple[str, int]],
    Set[Tuple[str, int]],
    Set[Tuple[str, int]],
    Dict[str, Any],
    Dict[str, Any],
]:
    ekeys_pt_ood, ekeys_pool, alloc_ood = strat_sample_partition_ood(
        ekeys_pool,
        cid_2_penult,
        n_cids_all,
        n_examps_all,
    )
    ekeys_pt_id, ekeys_pool, alloc_id = strat_sample_partition_id(
        ekeys_pool, 
        n_examps_all, 
    )
    return ekeys_pt_ood, ekeys_pt_id, ekeys_pool, alloc_ood, alloc_id

def predefined_alloc_ood(
    ekeys_pt: Set[Tuple[str, int]],
    ekeys_pool: Set[Tuple[str, int]],
    n_cids_all: int,
) -> Dict[str, Any]:
    """
    The allocation record of the OOD partition `ekeys_pt`, predefined rather than drawn, as strat_sample_partition_ood()
    drawing it out of `ekeys_pool` (the partition's own examples among them) would have had it: its classes over the
    pool's, and the fraction of all `n_cids_all` classes it holds.
    """
    n_cids_pt = len({cid for cid, _ in ekeys_pt})
    return {
        "n_draws": n_cids_pt,
        "n_units": len({cid for cid, _ in ekeys_pool}),
        "n_singles": 0,
        "alloc_frac": n_cids_pt / n_cids_all,
        "sparse_cutoff": None,
    }

def predefined_alloc_id(
    ekeys_pt: Set[Tuple[str, int]],
    ekeys_pool: Set[Tuple[str, int]],
    n_examps_all: int,
) -> Dict[str, Any]:
    """
    The allocation record of the ID partition `ekeys_pt`, predefined rather than drawn, as strat_sample_partition_id()
    drawing it out of `ekeys_pool` (the partition's own examples among them) would have had it: its examples over
    those of the pool's multi-example classes, the examples of its single-example classes set aside, and the fraction
    of all `n_examps_all` examples it holds.
    """
    n_examps_by_cid = [len(sidxs) for sidxs in build_cid2sidxs(ekeys_pool).values()]
    return {
        "n_draws": len(ekeys_pt),
        "n_units": sum(n_examps for n_examps in n_examps_by_cid if n_examps > 1),
        "n_singles": sum(n_examps == 1 for n_examps in n_examps_by_cid),
        "alloc_frac": len(ekeys_pt) / n_examps_all,
        "sparse_cutoff": None,
    }

def build_cid2sidxs(ekeys: Set[Tuple[str, int]]) -> Dict[str, List[int]]:
    cid2sidxs = defaultdict(list)
    for cid, examp_idx in sorted(ekeys):
        cid2sidxs[cid].append(examp_idx)
    return cid2sidxs

def add_trainval(ekeys_pts):
    ekeys_pts["trainval"] = ekeys_pts["train"] | ekeys_pts["val_id"] | ekeys_pts["val_ood"]

def build_nshot(ekeys_pts, cfg=None):

    if cfg is None:
        cfg = GenSplitDataManager.cfg

    cid2sidxs_trainval = build_cid2sidxs(ekeys_pts["trainval"])
    cid2sidxs_test_id = build_cid2sidxs(ekeys_pts["test_id"])

    n_shot_tracker = []
    for _ in range(len(cfg.nst_names)):
        n_shot_tracker.append({"train/val": set(), "trainval/test": set()})

    for cid in sorted(cid2sidxs_trainval):
        n_ekeys_train = 0
        in_val_id = False
        for sidx in cid2sidxs_trainval[cid]:
            if (cid, sidx) in ekeys_pts["train"]:
                n_ekeys_train += 1
            elif (cid, sidx) in ekeys_pts["val_id"]:
                in_val_id = True

        if in_val_id:
            idx_val_id_bucket = bisect.bisect_left(cfg.nst_seps, n_ekeys_train)
            n_shot_tracker[idx_val_id_bucket]["train/val"].add(cid)

        if cid in cid2sidxs_test_id:
            idx_trainval_bucket = bisect.bisect_left(cfg.nst_seps, len(cid2sidxs_trainval[cid]))
            n_shot_tracker[idx_trainval_bucket]["trainval/test"].add(cid)

    nshot = {
        "names": cfg.nst_names,
        "buckets": {
            "train/val": {name: bucket["train/val"]  for name, bucket in zip(cfg.nst_names, n_shot_tracker)},
            "trainval/test": {name: bucket["trainval/test"] for name, bucket in zip(cfg.nst_names, n_shot_tracker)},
        },
    }

    return nshot

def build_global_cid2enc(ekeys_pts):
    all_cids = sorted({cid for ekeys in ekeys_pts.values() for cid, _ in ekeys})
    global_cid2enc = {cid: enc for enc, cid in enumerate(all_cids)}
    return global_cid2enc

def build_class_counts_by_partition(data_indexes, n_classes):
    results = {}
    for pt_name in ("train", "trainval", "whole"):
        counts = np.full(n_classes, np.nan)
        for datum in assemble_data_index(data_indexes, pt_name):
            enc = datum["class_enc"]
            counts[enc] = 1 if np.isnan(counts[enc]) else counts[enc] + 1
        results[pt_name] = counts
    return results

def build_ekey2meta(
    ekeys_pts,
    img_ptrs, 
) -> Dict[Tuple[str, int], Optional[Dict[str, Optional[str]]]]:
    ekeys_all = {ekey for pt in ("train", "val_id", "val_ood", "test_id", "test_ood") for ekey in ekeys_pts[pt]}
    if GenSplitDataManager.dataset == "leps":
        df = pd.read_csv(paths["csv"][GenSplitDataManager.dataset]["imgs"])
        lookup = df.set_index("mask_name")["sex"]
        result = {}
        for ekey in ekeys_all:
            cid, examp_idx = ekey
            fname = img_ptrs[cid][examp_idx].split("/")[-1]
            sex = lookup.get(fname)
            result[(cid, examp_idx)] = {
                "sex": None if pd.isna(sex) else sex,
            }
    else:
        result = {ekey: None for ekey in ekeys_all}
    return result

def build_data_indexes(
    ekeys_pts,
    img_ptrs,
    cid2enc,
    ekey2meta: Dict[Tuple[str, int], Optional[Dict[str, Optional[str]]]],
):

    def build_partition_index(partition):
        data_index = []

        for ekey in sorted(ekeys_pts[partition]):
            cid, examp_idx = ekey
            data_index.append(
                {
                    "class_enc": cid2enc[cid],
                    "rfpath": img_ptrs[cid][examp_idx],
                    "meta": ekey2meta[ekey],
                }
            )
        return data_index

    return {
        "train": build_partition_index("train"),
        "val": {
            "id": build_partition_index("val_id"),
            "ood": build_partition_index("val_ood"),
        },
        "test": {
            "id": build_partition_index("test_id"),
            "ood": build_partition_index("test_ood"),
        },
    }

NORM_STATS_CHUNK_SIZE = 64  # images per worker task of compute_norm_stats()
NORM_STATS_READ_THREADS = 4  # per worker, threads reading a chunk's files ahead of the decode
_U8_MOMENTS = np.stack([np.arange(256.0), np.arange(256.0) ** 2])  # np[2, 256]; each uint8 pixel value's 1st and 2nd power

# worker for compute_norm_stats()
def _img_moment_sums(fpaths: List[Path]) -> np.ndarray:
    """
    Per-image channel means and mean squares (0-255 scale) of a chunk of images, summed over the chunk;
    np[2, 3] = [means, mean squares] x RGB. Both are read off the image's 256-bin channel histograms, which is
    exact and an order of magnitude cheaper than taking float moments over the pixel array. The chunk's files
    are read by threads ahead of the decode, so the worker's CPU is not left idle waiting on the filesystem.
    """
    sums = np.zeros((2, 3))
    with ThreadPoolExecutor(NORM_STATS_READ_THREADS) as tp:
        for data in tp.map(Path.read_bytes, fpaths):
            with Image.open(io.BytesIO(data)) as img:
                hist = np.array(img.convert("RGB").histogram(), dtype=np.float64).reshape(3, 256)
            sums += _U8_MOMENTS @ hist.T / hist[0].sum()  # / pixel count: every image weighs the same
    return sums

def compute_norm_stats(data_indexes: Dict[str, Any]) -> Dict[str, Dict[str, Tuple[float, ...]]]:
    """
    Per-channel RGB mean and std of the train, trainval and whole partitions on the [0, 1] pixel scale, as
    {partition: {"mean": (R, G, B), "std": (R, G, B)}}.

    One pass over the images: the partitions are nested (train < trainval < whole), so each image is decoded
    once into running moment sums, and a partition's stats are read off those sums as soon as the last of its
    images is in -- after train, after the val partitions, after the test partitions. Every image weighs the
    same whatever its resolution (the model sees them all resized to one), and pixels are taken as the
    dataloader takes them (convert("RGB")).

    Images are decoded on every CPU of the allocation, in fixed-size chunks whose sums are added in submission
    order, so the result does not depend on the CPU count.
    """
    imgs_root = paths["imgs"][GenSplitDataManager.dataset]
    index_groups = (  # the images each partition adds to the one before it
        ("train", data_indexes["train"]),
        ("trainval", data_indexes["val"]["id"] + data_indexes["val"]["ood"]),
        ("whole", data_indexes["test"]["id"] + data_indexes["test"]["ood"]),
    )
    sums = np.zeros((2, 3))  # running sums of the per-image channel means / mean squares
    n_imgs = 0
    norm_stats = {}
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex, tqdm(
        total=sum(len(index) for _, index in index_groups), desc="Computing norm stats", file=sys.stdout,
    ) as pbar:
        for pt, index in index_groups:
            fpaths = [imgs_root / datum["rfpath"] for datum in index]
            chunks = [fpaths[i:i + NORM_STATS_CHUNK_SIZE] for i in range(0, len(fpaths), NORM_STATS_CHUNK_SIZE)]
            for chunk, sums_chunk in zip(chunks, ex.map(_img_moment_sums, chunks)):
                sums += sums_chunk
                pbar.update(len(chunk))
            n_imgs += len(fpaths)
            mean = sums[0] / n_imgs / 255.0
            std = np.sqrt(sums[1] / n_imgs / 255.0**2 - mean**2)
            norm_stats[pt] = {"mean": tuple(mean.tolist()), "std": tuple(std.tolist())}
    return norm_stats

def build_dev_ekeys_partitions(ekeys_pts):
    size_dev = GenSplitDataManager.cfg.size_dev
    return {
        pt: set(sorted(ekeys_partition)[:size_dev])
        for pt, ekeys_partition in ekeys_pts.items()
    }

def save_split(data_indexes, enc2cid, nshot, class_counts, norm_stats, allocs, dpath_split) -> None:
    split = Split(data_indexes, enc2cid, nshot, class_counts, norm_stats, allocs)
    os.makedirs(dpath_split, exist_ok=True)
    save_pickle(split, dpath_split / "split.pkl")

def plot_split_distribution(
    panels: List[Dict[str, Tuple[int]]],
    transition_xs: List[Optional[float]],
    legend_notes: List[Tuple[str, bool]],
    title: str,
    x_label: str,
    y_label: str,
    fpath: Path,
    plot_width: float,
    dpi: int,
    marker_heights: Dict[str, float],
    marker_width: float,
    legend_marker_width: float,
) -> None:
    """
    Draw a split-distribution figure and save it to `fpath`: one subplot per entry of `panels`, top to bottom,
    stacked flush on a shared x axis that only the bottom one ticks and labels.

    A panel is {legend label: its count at each x, x = 1, 2, ...}: a set (the "source"), then the two sets it splits into --
    the one left of it ("remaining"), then the one split off it ("allocated") -- drawn in that order as tick
    markers `marker_width` wide and `marker_heights[role]` tall on a symlog y axis. Each subplot's legend is a
    column to its left, its markers `legend_marker_width` wide. The `title` sits over the top subplot, flush with
    its left edge. The figure is `plot_width` inches wide, the legends hanging outside that width, and is saved at
    `dpi` dots per inch.

    `transition_xs` holds, per subplot, the x at which the draw it shows went from the stratified sampler's sparse
    stage (the strata right of it) to sklearn (those left of it) -- sparse_transition_x() -- or None for a set
    that was not sampled: a dashed black line is ruled there, down the subplot's whole height, beneath the markers.
    The grid lines run over both.

    `legend_notes` holds, per subplot, the note to put under its legend, flush with the legend's right edge, and
    whether the note is locked -- a padlock then follows its last line (alloc_legend_note()).
    """
    fig, axes = plt.subplots(len(panels), 1, figsize=(plot_width, 10), sharex=True)

    for ax, panel, transition_x in zip(axes, panels, transition_xs):
        for (label, counts), color, role in zip(panel.items(), ["darkorange", "teal", "crimson"], ["source", "remaining", "allocated"]):
            ax.plot(
                range(1, len(counts) + 1),
                counts,
                color=color,
                label=label,
                marker="|",
                markersize=marker_heights[role],
                markeredgewidth=marker_width,
                linestyle="",
            )

        ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(False)  # the grid goes over the markers and the transition line
        ax.set_ylabel(y_label, fontsize=14, fontweight="bold")

        ax.set_yscale("symlog", linthresh=1.5)
        ax.yaxis.set_major_locator(mticker.SymmetricalLogLocator(linthresh=1.5, base=10, subs=[1.0, 2.0, 5.0]))
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())

        # ruled once the y scale is set: adding the line settles the subplot's y range, on the scale it has by then;
        # zorder: under the markers
        if transition_x is not None:
            ax.axvline(transition_x, color="black", linestyle="--", zorder=1.9)

    axes[0].set_title(title, fontsize=18, fontweight="bold", loc="left")
    axes[-1].set_xlabel(x_label, fontsize=14, fontweight="bold")
    for ax in axes[:-1]:
        ax.tick_params(axis="x", bottom=False)

    fig.align_ylabels(axes)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    # the legends go in once the layout has settled where the y labels sit: each a column left of its subplot's
    for ax, (note, locked) in zip(axes, legend_notes):
        x_ylabel = ax.transAxes.inverted().transform((ax.yaxis.get_tightbbox().x0, 0))[0]
        legend = ax.legend(loc="upper right", bbox_to_anchor=(x_ylabel, 1.0))
        for handle in legend.legend_handles:
            handle.set_markeredgewidth(legend_marker_width)

        fontsize = legend.get_texts()[0].get_fontsize()
        lines = [TextArea(line, textprops={"fontsize": fontsize}) for line in note.split("\n")]
        if locked:
            lines[-1] = HPacker(children=[lines[-1], lock_icon(fontsize)], align="center", pad=0, sep=0.3 * fontsize)
        ax.add_artist(AnnotationBbox(
            VPacker(children=lines, align="right", pad=0, sep=0.3 * fontsize),
            (1, 0),  # the legend's lower right corner
            xycoords=legend,
            xybox=(0, -0.4 * fontsize),
            boxcoords="offset points",
            box_alignment=(1, 1),
            frameon=False,
            pad=0,
        ))
    plt.savefig(fpath, dpi=dpi, bbox_inches="tight")
    plt.close()

def lock_icon(size: float) -> DrawingArea:
    """A padlock `size` points tall -- drawn, no font here or on the cluster having one -- for the legend note of a
    set that was predefined rather than drawn."""
    width = 0.8 * size
    height_body = 0.55 * size
    linewidth = 0.13 * size
    icon = DrawingArea(width, size)
    icon.add_artist(Rectangle((0, 0), width, height_body, facecolor="black", linewidth=0))
    # the shackle: half a ring standing on the body
    icon.add_artist(Arc((width / 2, height_body), 0.55 * width, 2 * (size - height_body) - linewidth, theta1=0, theta2=180,
                        edgecolor="black", linewidth=linewidth))
    return icon

def alloc_legend_note(alloc: Dict[str, Any]) -> Tuple[str, bool]:
    """
    The note under the legend of the split-distribution subplot that shows the allocation `alloc` (an allocation
    record), a line each: the units its draw was to take over those of the pool it started from, as fractions; the singletons set
    aside before the draw, if any were; the allocation fraction. And whether the note is locked: the set was
    predefined, not drawn (no sparse cutoff).
    """
    # {,}: mathtext sets a bare comma off with a space
    n_draws, n_units = (f"{alloc[key]:,}".replace(",", "{,}") for key in ("n_draws", "n_units"))
    lines = [rf"$\dfrac{{D}}{{|U_r|}} = \dfrac{{{n_draws}}}{{{n_units}}}$"]  # dfrac: stacked at the text's own size (frac shrinks)
    if alloc["n_singles"]:
        lines.append(f"(+{alloc['n_singles']:,} singleton{'s' if alloc['n_singles'] > 1 else ''})")
    lines.append(f"($f$ = {alloc['alloc_frac']:.3g})")
    return "\n".join(lines), alloc["sparse_cutoff"] is None

def build_split_distribution_panel(unit_counts: List[Dict[str, int]], labels: List[str]) -> Dict[str, Tuple[int]]:
    """
    One subplot of a split-distribution figure, {legend label: its count per unit}: the `labels` counts of
    `unit_counts` (one {label: count} per unit), over the units the first label counts any of, ordered by that
    count, descending. Units level on that count stay in the order given.
    """
    unit_counts = [counts for counts in unit_counts if counts[labels[0]]]
    unit_counts = sorted(unit_counts, key=lambda counts: counts[labels[0]], reverse=True)
    return {label: tuple(counts[label] for counts in unit_counts) for label in labels}

def sparse_transition_x(panel: Dict[str, Tuple[int]], sparse_cutoff: Optional[int]) -> Optional[float]:
    """
    Where, on the x axis of the split-distribution subplot `panel`, the draw it shows went from the stratified
    sampler's sparse stage to sklearn: halfway between the last stratum sklearn drew from, left of it, and the
    first of the smaller ones that were the sparse stage's, right of it (the subplot's strata sit at x = 1, 2, ...).
    With no stratum small enough to have been the sparse stage's, that is past the right end of the subplot's strata.

    `sparse_cutoff` is the draw's, as its allocation record has it: the strata of up to that many units -- the
    subplot's first series is their unit counts -- were the sparse stage's. None, for a set that was not sampled,
    gives None.
    """
    if sparse_cutoff is None:
        return None
    counts = next(iter(panel.values()))
    return sum(count > sparse_cutoff for count in counts) + 0.5

def gen_strat_dist_plot_ood(
    penult_2_cids: Dict[str, List[str]],
    ekeys_pts: Dict[str, Set[Tuple[str, int]]],
    allocs: Dict[str, Dict[str, Any]],
    plot_width: float,
    dpi: int,
    marker_heights: Dict[str, float],
    marker_width: float,
    legend_marker_width: float,
) -> None:
    """
    Generate the OOD class-distribution plot and save it to disk.

    For each penultimate taxonomic level, counts how many of its classes fall
    into trainval, train, OOD-val, and OOD-test, and draws them as two stacked
    symlog-scale scatters, `strat_dist_ood.png`: the full set against its split
    into trainval and OOD-test above, trainval against its split into train and
    OOD-val below. Each subplot covers the penultimate levels its own first
    series has classes of (below, that leaves out the levels wholly in OOD-test)
    and sorts them by that series (descending), so an x position is not the same
    level in both. A dashed line down a subplot marks where its draw went from
    the sampler's sparse stage (the levels right of it) to sklearn (left of it);
    a subplot whose set was not sampled has none. Under each subplot's legend
    is the note of its set's allocation (alloc_legend_note()).

    Args:
        penult_2_cids: Mapping from penultimate-level group name to its
            list of class IDs.
        ekeys_pts: Dict with partition keys mapping to sets of example 
            keys for each partition.
        allocs: The split's allocation records, by partition (test_ood's
            and val_ood's are this plot's).
        plot_width: Width of the plot.
        dpi: Raster resolution of the plot.
        marker_heights: Heights of the plot's tick markers, by the role of
            the set in its subplot (source / remaining / allocated).
        marker_width: Width of the plot's tick markers.
        legend_marker_width: Width of the markers in the plot's legends.
    """

    cids_trainval = {cid for cid, _ in ekeys_pts["trainval"]}
    cids_train = {cid for cid, _ in ekeys_pts["train"]}
    cids_val_ood = {cid for cid, _ in ekeys_pts["val_ood"]}
    cids_test_ood = {cid for cid, _ in ekeys_pts["test_ood"]}

    penult_counts = [
        {
            "Full": len(cids),
            "TrainVal": sum(cid in cids_trainval for cid in cids),
            "Train": sum(cid in cids_train for cid in cids),
            "OOD Val": sum(cid in cids_val_ood for cid in cids),
            "OOD Test": sum(cid in cids_test_ood for cid in cids),
        }
        for cids in penult_2_cids.values()
    ]

    panels = [
        build_split_distribution_panel(penult_counts, ["Full", "TrainVal", "OOD Test"]),
        build_split_distribution_panel(penult_counts, ["TrainVal", "Train", "OOD Val"]),
    ]
    transition_xs = [
        sparse_transition_x(panels[0], allocs["test_ood"]["sparse_cutoff"]),
        sparse_transition_x(panels[1], allocs["val_ood"]["sparse_cutoff"]),
    ]
    legend_notes = [alloc_legend_note(allocs["test_ood"]), alloc_legend_note(allocs["val_ood"])]
    x_label = "Sorted Superclasses"
    y_label = "Num. Classes"

    dataset_name = DATASET_ALIAS2NAME[GenSplitDataManager.dataset]

    plot_split_distribution(
        panels,
        transition_xs,
        legend_notes,
        title=f"{dataset_name}\nOOD Set Distributions",
        x_label=x_label,
        y_label=y_label,
        fpath=GenSplitDataManager.dpath_figs / "strat_dist_ood.png",
        plot_width=plot_width,
        dpi=dpi,
        marker_heights=marker_heights,
        marker_width=marker_width,
        legend_marker_width=legend_marker_width,
    )

def gen_strat_dist_plot_id(
    cid_2_n_examps: Dict[str, int],
    ekeys_pts: Dict[str, Set[Tuple[str, int]]],
    allocs: Dict[str, Dict[str, Any]],
    plot_width: float,
    dpi: int,
    marker_heights: Dict[str, float],
    marker_width: float,
    legend_marker_width: float,
) -> None:
    """
    Generate the ID class-distribution plot and save it to disk.

    For each ID class of the split, counts how many of its examples fall into
    trainval, train, ID-val, and ID-test, and draws them as two stacked
    symlog-scale scatters, `strat_dist_id.png`: the full set against its split
    into trainval and ID-test above, trainval against its split into train and
    ID-val below. Each subplot covers the classes that are ID at its level --
    trainval's above (no OOD-test classes), train's below (no OOD-val classes
    either) -- and sorts them by its own first series (descending), so an x
    position is not the same class in both. A dashed line down a subplot marks
    where its draw went from the sampler's sparse stage (the classes right of
    it; single-example classes, there too, sat the draw out) to sklearn (left
    of it); a subplot whose set was not sampled has none. Under each subplot's
    legend is the note of its set's allocation (alloc_legend_note()).
    
    Args:
        cid_2_n_examps: Mapping from class ID to total example count.
        ekeys_pts: Dict with partition keys mapping to sets of example 
            keys for each partition.
        allocs: The split's allocation records, by partition (test_id's
            and val_id's are this plot's).
        plot_width: Width of the plot.
        dpi: Raster resolution of the plot.
        marker_heights: Heights of the plot's tick markers, by the role of
            the set in its subplot (source / remaining / allocated).
        marker_width: Width of the plot's tick markers.
        legend_marker_width: Width of the markers in the plot's legends.
    """

    n_ekeys_pts = {pt: Counter(cid for cid, _ in ekeys_pts[pt]) for pt in ("trainval", "train", "val_id", "test_id")}

    cid_counts = [
        {
            "Full": cid_2_n_examps[cid],
            "TrainVal": n_ekeys_pts["trainval"][cid],
            "Train": n_ekeys_pts["train"][cid],
            "ID Val": n_ekeys_pts["val_id"][cid],
            "ID Test": n_ekeys_pts["test_id"][cid],
        }
        for cid in sorted(n_ekeys_pts["trainval"], reverse=True)  # classes level on a subplot's first series go by class ID
    ]
    cid_counts_train = [counts for counts in cid_counts if counts["Train"]]

    panels = [
        build_split_distribution_panel(cid_counts, ["Full", "TrainVal", "ID Test"]),
        build_split_distribution_panel(cid_counts_train, ["TrainVal", "Train", "ID Val"]),
    ]
    transition_xs = [
        sparse_transition_x(panels[0], allocs["test_id"]["sparse_cutoff"]),
        sparse_transition_x(panels[1], allocs["val_id"]["sparse_cutoff"]),
    ]
    legend_notes = [alloc_legend_note(allocs["test_id"]), alloc_legend_note(allocs["val_id"])]
    x_label = "Sorted Classes"
    y_label = "Num. Examples"

    dataset_name = DATASET_ALIAS2NAME[GenSplitDataManager.dataset]

    plot_split_distribution(
        panels,
        transition_xs,
        legend_notes,
        title=f"{dataset_name}\nID Set Distributions",
        x_label=x_label,
        y_label=y_label,
        fpath=GenSplitDataManager.dpath_figs / "strat_dist_id.png",
        plot_width=plot_width,
        dpi=dpi,
        marker_heights=marker_heights,
        marker_width=marker_width,
        legend_marker_width=legend_marker_width,
    )

SUMMARY_DPI = 200  # raster resolution of summary_{nshot,sets}.png, in dots per inch

def save_table_figure(fig, ax, tbl, title: str, fontsize_title: float, fpath: Path, dpi: int) -> None:
    """
    Title the table figure `fig` and save it to `fpath` at `dpi`, the dots per inch it was built at (so that what
    is measured here is what is saved). The `title` goes over the table `tbl` of the axes `ax`, bold at
    `fontsize_title` points: flush with the table's left edge and a fixed share of its font size clear of the
    table's top, wherever in the axes the table's row count puts that. The image is cropped to the table and its
    title, a 0.1in pad around them -- a "tight" bbox takes in the whole axes, blank wherever the table falls short
    of it.
    """
    renderer = fig.canvas.get_renderer()
    bbox_tbl = tbl.get_window_extent(renderer)
    text_title = ax.annotate(
        title,
        ax.transAxes.inverted().transform((bbox_tbl.x0, bbox_tbl.y1)),
        xycoords="axes fraction",
        xytext=(0, 0.3),
        textcoords="offset fontsize",
        ha="left",
        va="bottom",
        fontsize=fontsize_title,
        fontweight="bold",
    )
    bbox = Bbox.union([bbox_tbl, text_title.get_window_extent(renderer)])
    plt.savefig(fpath, dpi=dpi, bbox_inches=bbox.transformed(fig.dpi_scale_trans.inverted()).padded(0.1))
    plt.close()

def generate_n_shot_table(
    nshot,
    ekeys_pts, 
    col_widths=[0.30, 0.20], 
    fontsize_title=8, 
    fontsize=5,
) -> None:
    cid_2_n_val_id = defaultdict(int)
    for cid, _ in ekeys_pts["val_id"]:
        cid_2_n_val_id[cid] += 1
    cid_2_n_test_id = defaultdict(int)
    for cid, _ in ekeys_pts["test_id"]:
        cid_2_n_test_id[cid] += 1

    n_shot_col_names = list(nshot["names"])

    row_values_val = ["Train / ID Val"]
    row_values_test = ["TrainVal / ID Test"]
    for name in nshot["names"]:
        cids_val_id = nshot["buckets"]["train/val"][name]
        cids_test_id = nshot["buckets"]["trainval/test"][name]

        n_classes_val = len(cids_val_id)
        num_examps_val = sum(cid_2_n_val_id[cid] for cid in cids_val_id)
        row_values_val.append(f"{num_examps_val:,} ({n_classes_val:,})")

        n_classes_test = len(cids_test_id)
        num_examps_test = sum(cid_2_n_test_id[cid] for cid in cids_test_id)
        row_values_test.append(f"{num_examps_test:,} ({n_classes_test:,})")

    labels_cols = ["Sets (Train / Eval)"] + n_shot_col_names
    data = [row_values_val, row_values_test]

    fig, ax = plt.subplots(figsize=(5, 2), dpi=SUMMARY_DPI)
    ax.axis("off")

    col_widths = [col_widths[0]] + [col_widths[1]] * (len(labels_cols) - 1)

    tbl = ax.table(
        cellText=data,
        colLabels=labels_cols,
        cellLoc="center",
        loc="center",
        colWidths=col_widths,
    )

    for col_idx, _ in enumerate(labels_cols):
        cell = tbl[0, col_idx]
        cell.get_text().set_fontweight("bold")

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    for (_, _), cell in tbl.get_celld().items():
        cell.set_linewidth(0.5)

    dataset_name = DATASET_ALIAS2NAME[GenSplitDataManager.dataset]
    save_table_figure(
        fig,
        ax,
        tbl,
        f"{dataset_name}\nn-shot Bucket Example (Class) Counts",
        fontsize_title,
        GenSplitDataManager.dpath_figs / "summary_nshot.png",
        SUMMARY_DPI,
    )

def count_unique_cids_from_ekeys(ekeys) -> int:
    return len({cid for cid, _ in ekeys})

def count_total_examples_disjoint_partitions(ekeys_pts) -> int:
    return len(
        ekeys_pts["train"]
        | ekeys_pts["val_id"]
        | ekeys_pts["test_id"]
        | ekeys_pts["val_ood"]
        | ekeys_pts["test_ood"]
    )

def render_set_summary_table(
    labels_cols,
    data,
    title,
    figsize=(5, 2),
    dpi=SUMMARY_DPI,
    fontsize=None,
    scale=None,
) -> None:
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.axis("off")
    tbl = ax.table(
        cellText=data,
        colLabels=labels_cols,
        cellLoc="center",
        loc="center",
    )

    for col_idx, _ in enumerate(labels_cols):
        cell = tbl[0, col_idx]
        cell.get_text().set_fontweight("bold")

    if fontsize is not None:
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(fontsize)

    if scale is not None:
        tbl.scale(*scale)

    save_table_figure(fig, ax, tbl, title, 12, GenSplitDataManager.dpath_figs / "summary_sets.png", dpi)

def generate_set_summary_table(
    ekeys_pts,
    n_cids_total,
    title,
    labels_cols=None,
    figsize=(5, 2),
    dpi=SUMMARY_DPI,
    fontsize=None,
    scale=None,
) -> None:
    if labels_cols is None:
        labels_cols = ["Set", "Num. Classes", "Num. Examples"]

    n_examps_total = count_total_examples_disjoint_partitions(ekeys_pts)
    row_specs = [
        ("Train", "train"),
        ("TrainVal", "trainval"),
        ("ID Val", "val_id"),
        ("ID Test", "test_id"),
        ("OOD Val", "val_ood"),
        ("OOD Test", "test_ood"),
    ]

    data = [["Full", f"{n_cids_total:,} ({1:.2%})", f"{n_examps_total:,} ({1:.2%})"]]
    for row_name, partition in row_specs:
        ekeys_partition = ekeys_pts[partition]
        n_cids_partition = count_unique_cids_from_ekeys(ekeys_partition)
        n_examps_partition = len(ekeys_partition)
        data.append([
            row_name,
            f"{n_cids_partition:,} ({n_cids_partition / n_cids_total:.2%})",
            f"{n_examps_partition:,} ({n_examps_partition / n_examps_total:.2%})",
        ])

    render_set_summary_table(
        labels_cols=labels_cols,
        data=data,
        title=title,
        figsize=figsize,
        dpi=dpi,
        fontsize=fontsize,
        scale=scale,
    )

def generate_splits(
    cids,
    ekeys_pts,
    ekeys_pts_dev,
    img_ptrs,
    penult_2_cids,
    cid_2_n_examps,
    allocs,
) -> None:

    # N-SHOT TRACKING

    print("Constructing n-shot tracking structures...")
    nshot = build_nshot(ekeys_pts)
    print("n-shot tracking complete!")

    # GENERATE DATA INDEXES

    print("Generating data indexes...")
    cid2enc = build_global_cid2enc(ekeys_pts)
    enc2cid = {enc: cid for cid, enc in cid2enc.items()}
    ekey2meta = build_ekey2meta(ekeys_pts, img_ptrs)
    data_indexes = build_data_indexes(ekeys_pts, img_ptrs, cid2enc, ekey2meta)
    data_indexes_dev = build_data_indexes(ekeys_pts_dev, img_ptrs, cid2enc, ekey2meta)
    print("Data indexes complete!")

    # CLASS COUNTS

    print("Generating class counts for train partitions...")
    class_counts = build_class_counts_by_partition(data_indexes, len(cids))
    class_counts_dev = build_class_counts_by_partition(data_indexes_dev, len(cids))
    print("Class counts complete!")

    # NORMALIZATION STATS (the dev split, a per-partition subset, carries the full split's, as it does its allocation records)

    norm_stats = compute_norm_stats(data_indexes)
    print("Norm stats complete!")

    # SAVE SPLITS

    print("Saving splits...")
    save_split(
        data_indexes,
        enc2cid,
        nshot,
        class_counts,
        norm_stats,
        allocs,
        GenSplitDataManager.dpath_split,
    )
    save_split(
        data_indexes_dev,
        enc2cid,
        nshot,
        class_counts_dev,
        norm_stats,
        allocs,
        GenSplitDataManager.dpath_split_dev,
    )
    print("Splits saved!")

    generate_figures(cids, ekeys_pts, penult_2_cids, cid_2_n_examps, nshot, allocs)

    # SPLIT GENERATION COMPLETE

    print("Splits complete!")

def generate_figures(
    cids,
    ekeys_pts,
    penult_2_cids,
    cid_2_n_examps,
    nshot,
    allocs,
) -> None:
    """
    Draw the full split's figures into `GenSplitDataManager.dpath_figs`, replacing whatever the directory held.

    The figures take only per-class example counts off `ekeys_pts` -- how many of a class's examples each
    partition holds -- never an example's index, and the split's own record of its draws (`nshot`,
    `allocs`), so tools/regen_split_figs.py redraws them from a saved split.
    Their render settings are the dataset's in config/render/strat_dist.yaml, read at each call.
    """

    cfg_figs = load_strat_dist_config_dict()[GenSplitDataManager.dataset]

    # FIGURES DIRECTORY (the full split's; the dev split has no figures)

    if os.path.exists(GenSplitDataManager.dpath_figs):
        shutil.rmtree(GenSplitDataManager.dpath_figs)
    os.makedirs(GenSplitDataManager.dpath_figs)

    # OOD STRATIFIED SAMPLING DISTRIBUTION PLOTTING

    print("Generating OOD stratified sampling distribution plot...")
    gen_strat_dist_plot_ood(
        penult_2_cids,
        ekeys_pts,
        allocs,
        cfg_figs["plot-width"],
        cfg_figs["dpi"],
        cfg_figs["marker-heights"],
        cfg_figs["ood"]["marker-width"],
        cfg_figs["ood"]["legend-marker-width"],
    )
    print("OOD stratified sampling distribution plot complete!")

    # ID STRATIFIED SAMPLING DISTRIBUTION PLOTTING

    print("Generating ID stratified sampling distribution plot...")
    gen_strat_dist_plot_id(
        cid_2_n_examps,
        ekeys_pts,
        allocs,
        cfg_figs["plot-width"],
        cfg_figs["dpi"],
        cfg_figs["marker-heights"],
        cfg_figs["id"]["marker-width"],
        cfg_figs["id"]["legend-marker-width"],
    )
    print("ID stratified sampling distribution plot complete!")

    # SET SUMMARY TABLE

    print("Generating set summary table...")
    dataset_name = DATASET_ALIAS2NAME[GenSplitDataManager.dataset]
    generate_set_summary_table(
        ekeys_pts=ekeys_pts,
        n_cids_total=len(cids),
        title=f"{dataset_name} Sets",
    )
    print("Set summary table complete!")

    # N-SHOT BUCKET SUMMARY TABLE

    print("Generating n-shot bucket summary table...")
    generate_n_shot_table(nshot, ekeys_pts)
    print("n-shot tracking table complete!")
