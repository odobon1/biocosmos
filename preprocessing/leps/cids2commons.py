"""
python -m preprocessing.leps.cids2commons
"""

from utils.utils import save_pickle
from utils.paths import paths
from preprocessing.common.cid2commons import build_cids2commons
from preprocessing.leps.species_ids import load_imgs


MAX_WORKERS = 16

def generate_cids2commons() -> None:
    df_imgs = load_imgs()
    fpath_cids2commons = paths["preproc"]["leps"] / "intermediaries/cids2commons.pkl"

    # GBIF keeps a species' common names under the name its own backbone accepts for the species, which is the
    # name of the directory holding the species' images. A class goes by the Catalogue of Life's name, often an
    # older combination that GBIF holds as a synonym, with a poorer list of common names, or another species'
    # (it has "Madeiran Speckled Wood" under Pararge megera, the wall brown). So a class is asked for under the
    # names of its directories, the one holding the most of its images first (of two holding as many, the one
    # that is not named as the class), and failing those under its own name. A directory that a record is only
    # read out of is another species', and a subspecies' common name is not its species': neither is asked.
    df_own = df_imgs[df_imgs.read_as.isna() & (df_imgs.subdir.str.count("_") == 1)]
    names = {}
    for (cid, subdir), n_imgs in df_own.groupby(["cid", "subdir"]).size().items():
        names.setdefault(cid, []).append((-n_imgs, subdir == cid, subdir))
    names = {cid: [subdir for _, _, subdir in sorted(entries)] for cid, entries in names.items()}
    cids = sorted(set(df_imgs.cid))
    commons = build_cids2commons(set(cids).union(*names.values()), max_workers=MAX_WORKERS)

    cids2commons = {
        cid: next((commons[name] for name in names.get(cid, []) + [cid] if commons[name] is not None), None)
        for cid in cids
    }
    save_pickle(cids2commons, fpath_cids2commons)

def main() -> None:
    print("Building cids2commons mapping...")
    generate_cids2commons()
    print("cids2commons mapping complete")


if __name__ == "__main__":
    main()
