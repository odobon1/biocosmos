from tqdm import tqdm

from preprocessing.leps.species_ids import load_imgs


def build_img_ptrs(cids):
    """cid -> {examp_idx: rfpath} over the dataset's images (species_ids.load_imgs)."""

    img_ptrs = {cid: {} for cid in sorted(cids)}
    cid_set = set(cids)
    cid_offsets = {cid: 0 for cid in sorted(cids)}

    df_imgs = load_imgs()

    for row in tqdm(df_imgs.itertuples(index=False), total=len(df_imgs), desc="Indexing Leps images"):
        cid = row.cid

        if cid not in cid_set:
            continue

        rfpath = f"{row.family}/{row.subdir}/{row.mask_name}"
        idx = cid_offsets[cid]
        img_ptrs[cid][idx] = rfpath
        cid_offsets[cid] += 1

    return img_ptrs
