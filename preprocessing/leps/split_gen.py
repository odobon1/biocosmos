"""
python -m preprocessing.leps.split_gen
"""

from preprocessing.common.split_gen import (
    GenSplitDataManager,
    build_penult_2_cids,
    strat_sample_ood_id,
    add_trainval,
    build_dev_ekeys_partitions,
    generate_splits,
)
from preprocessing.leps.split_gen_utils import build_img_ptrs


def build_splits():
    GenSplitDataManager.setup("leps")
    cids = GenSplitDataManager.get_cids()

    img_ptrs = build_img_ptrs(cids)
    cids = [cid for cid in sorted(cids) if len(img_ptrs[cid]) > 0]  # filter cids

    cid_2_n_examps = {cid: len(img_ptrs[cid]) for cid in cids}

    cid_2_penult = {cid: GenSplitDataManager.class_data[cid]["genus"] for cid in cids}
    penult_2_cids = build_penult_2_cids(cids, cid_2_penult)

    ekeys_pool = {(cid, examp_idx) for cid in cids for examp_idx in img_ptrs[cid]}
    n_cids_all = len(cids)
    n_examps_all = len(ekeys_pool)

    # TEST PARTITIONS

    print("Constructing OOD + ID test partitions...")
    ekeys_test_ood, ekeys_test_id, ekeys_pool, alloc_test_ood, alloc_test_id = strat_sample_ood_id(
        ekeys_pool,
        n_cids_all,
        n_examps_all,
        cid_2_penult,
    )
    print("OOD + ID test partitions complete!")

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

    allocs = {
        "val_id": alloc_val_id,
        "test_id": alloc_test_id,
        "val_ood": alloc_val_ood,
        "test_ood": alloc_test_ood,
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
