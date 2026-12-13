"""
python -m preprocessing.cub.split_gen
"""

from scipy.io import loadmat
import numpy as np

from preprocessing.common.split_gen import (
    GenSplitDataManager,
    build_dev_ekeys_partitions,
    build_penult_2_cids,
    add_trainval,
    predefined_alloc_id,
    predefined_alloc_ood,
    strat_sample_ood_id,
    generate_splits,
)
from preprocessing.cub.split_gen_utils import build_img_ptrs, normalize_cub_rfpath
from utils.paths import paths


def build_splits() -> None:
    GenSplitDataManager.setup("cub")
    cids = GenSplitDataManager.get_cids()

    fpath_att_splits = paths["data"]["cub"] / "xlsa17/data/CUB/att_splits.mat"
    split_sets = loadmat(fpath_att_splits)

    idxs_pool = (split_sets["trainval_loc"] - 1).squeeze()
    idxs_test_id = (split_sets["test_seen_loc"] - 1).squeeze()
    idxs_test_ood = (split_sets["test_unseen_loc"] - 1).squeeze()

    fpath_res = paths["data"]["cub"] / "xlsa17/data/CUB/res101.mat"
    data = loadmat(fpath_res)
    rfpaths_all = np.array(
        [normalize_cub_rfpath(item[0][0]) for item in data["image_files"]],
        dtype=str,
    )

    rfpaths_pool = rfpaths_all[idxs_pool]
    rfpaths_test_id = rfpaths_all[idxs_test_id]
    rfpaths_test_ood = rfpaths_all[idxs_test_ood]

    img_ptrs, rfpath_2_ekey, _ = build_img_ptrs(rfpaths_all)
    
    cid_2_n_examps = {cid: len(img_ptrs[cid]) for cid in cids}

    n_cids_all = len(cids)
    n_examps_all = sum(cid_2_n_examps.values())

    cid_2_penult = {cid: GenSplitDataManager.class_data[cid]["genus"] for cid in cids}
    penult_2_cids = build_penult_2_cids(cids, cid_2_penult)

    # TEST PARTITIONS

    ekeys_pool = {rfpath_2_ekey[rfpath] for rfpath in rfpaths_pool}  # trainval ekeys
    ekeys_test_id = {rfpath_2_ekey[rfpath] for rfpath in rfpaths_test_id}
    ekeys_test_ood = {rfpath_2_ekey[rfpath] for rfpath in rfpaths_test_ood}

    # VALIDATION PARTITIONS

    print("Constructing OOD + ID validation partitions...")
    ekeys_val_ood, ekeys_val_id, ekeys_train, alloc_val_ood, alloc_val_id = strat_sample_ood_id(
        ekeys_pool,
        n_cids_all,
        n_examps_all,
        cid_2_penult,
    )
    print("OOD + ID validation partitions complete!")

    #############################################################################

    # PARTITION EKEYS (EXAMPLE-KEYS)

    ekeys_pts = {
        "train": ekeys_train,
        "val_id": ekeys_val_id,
        "test_id": ekeys_test_id,
        "val_ood": ekeys_val_ood,
        "test_ood": ekeys_test_ood,
    }
    add_trainval(ekeys_pts)
    ekeys_pts_dev = build_dev_ekeys_partitions(ekeys_pts)

    allocs = {  # the test partitions are CUB's own: not sampled
        "val_id": alloc_val_id,
        "test_id": predefined_alloc_id(ekeys_test_id, ekeys_pool | ekeys_test_id, n_examps_all),
        "val_ood": alloc_val_ood,
        "test_ood": predefined_alloc_ood(ekeys_test_ood, ekeys_pool | ekeys_test_id | ekeys_test_ood, n_cids_all),
    }

    generate_splits(
        cids,
        ekeys_pts,
        ekeys_pts_dev,
        img_ptrs,
        penult_2_cids,
        cid_2_n_examps,
        allocs,
    )

def main():
    build_splits()


if __name__ == "__main__":
    main()
