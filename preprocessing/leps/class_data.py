"""
python -m preprocessing.leps.class_data

Creates:
metadata/leps/class_data.pkl

A class id is the name the species goes by, which is also the name the text side of training uses for it:
the Catalogue of Life's accepted name for the species (species_ids.load_imgs), and for a name the release
does not hold, that name. Its family, subfamily and tribe are the release's classification of the species
(col.taxonomy_of), its genus the first part of its name.

Structure:
class_data = {
    cid: {
        "family": "<family>",
        "subfamily": "<subfamily>",
        "tribe": "<tribe>",
        "genus": "<genus>",
        "species": "<species>",
        "common_name": "<common_name>",
    },
    ...
}
"""

from tqdm import tqdm

from utils.utils import load_pickle, save_pickle
from utils.paths import paths
from preprocessing.leps.col import load_col, taxonomy_of
from preprocessing.leps.species_ids import get_cids_leps

import pdb


def generate_class_data() -> None:
    cids = get_cids_leps()
    col = load_col()
    cids2commons = load_pickle(paths["preproc"]["leps"] / "intermediaries/cids2commons.pkl")

    class_data = {}
    for family_dir in tqdm(cids.keys(), desc="Generating class data"):
        for cid in cids[family_dir]:
            tax = taxonomy_of(cid, col)
            if tax["family"] is None:
                # the release holds nothing of the name: the image directory is the only family label there is
                tax["family"] = family_dir

            class_data[cid] = {
                "family": tax["family"],
                "subfamily": tax["subfamily"],
                "tribe": tax["tribe"],
                "genus": tax["genus"],
                "species": cid,
                "common_name": cids2commons[cid],
            }

    save_pickle(class_data, paths["metadata"]["leps"] / "class_data.pkl")

def main() -> None:
    print("Building class data...")
    generate_class_data()
    print("Class data complete")


if __name__ == "__main__":
    main()
