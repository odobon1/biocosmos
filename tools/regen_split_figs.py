"""
python -m tools.regen_split_figs
python -m tools.regen_split_figs DATASET

Re-render the figures of a dataset's split -- metadata/DATASET/splits/<split>/figures/, <split> the split
config/preprocessing/split_gen.yaml names -- from its split.pkl, with the CURRENT plotting code of
preprocessing/common/split_gen.py and config/render/strat_dist.yaml settings: no resampling, no image decoding, and
split.pkl is only read. So edits to the figures' styling/layout take effect for an already-generated split, and it
runs wherever metadata/ is -- the raw dataset is not needed.

DATASET     cub | leps -- that dataset's split alone; omitted, every dataset's

The figures are drawn by the function split generation draws them with (split_gen.generate_figures), from the same
inputs, read back off the split: how many examples of each class every partition holds, the n-shot buckets, the
allocation records of its eval partitions, and each class's penultimate rank (metadata/DATASET/class_data.pkl). The
figures directory is deleted and redrawn whole.
"""

from collections import defaultdict
import sys

from preprocessing.common.split_gen import GenSplitDataManager, add_trainval, build_penult_2_cids, generate_figures
from utils.config import get_config_splits
from utils.data import load_cid_2_penult
from utils.paths import paths
from utils.utils import load_split


def split_ekeys(split):
    """A split's partition example keys as the figure code takes them, {partition: {(cid, examp_idx)}} (trainval
    included), and its classes' example counts over the whole split, {cid: n}. A split.pkl keeps no example index, so
    a class's examples are numbered as they are read -- the figures count a class's examples per partition and never
    look one up. Every image of a split's classes is in one of its partitions, so the counts are the image counts
    the split was generated from."""
    cid_2_n_examps = defaultdict(int)
    ekeys_pts = {}
    for pt in ("train", "val_id", "test_id", "val_ood", "test_ood"):
        ekeys_pts[pt] = set()
        for datum in split.get_data(pt):
            cid = split.enc2cid[datum["class_enc"]]
            ekeys_pts[pt].add((cid, cid_2_n_examps[cid]))
            cid_2_n_examps[cid] += 1
    add_trainval(ekeys_pts)
    return ekeys_pts, dict(cid_2_n_examps)

def regen_split_figs(dataset):
    split_name = get_config_splits().split
    split = load_split(dataset, split_name)
    ekeys_pts, cid_2_n_examps = split_ekeys(split)
    cids = sorted(cid_2_n_examps)
    penult_2_cids = build_penult_2_cids(cids, load_cid_2_penult(dataset))

    # the two fields of the manager the figure code reads; GenSplitDataManager.setup() is split generation's (it
    # announces a generation and seeds one)
    GenSplitDataManager.dataset = dataset
    GenSplitDataManager.dpath_figs = paths["metadata"][dataset] / f"splits/{split_name}/figures"
    generate_figures(cids, ekeys_pts, penult_2_cids, cid_2_n_examps, split.nshot, split.allocs)

def main():
    args = sys.argv[1:]
    if len(args) > 1:
        sys.exit("usage: python -m tools.regen_split_figs [DATASET]")
    for dataset in args or paths["metadata"]:
        print(dataset, flush=True)
        regen_split_figs(dataset)


if __name__ == "__main__":
    main()
