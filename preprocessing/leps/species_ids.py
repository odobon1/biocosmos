import pandas as pd
from tqdm import tqdm

from utils.paths import paths
from preprocessing.leps.col import load_col, species_of, taxonomy_of

import pdb


# an image the dorsal/ventral classifier calls dorsal with less confidence than this is left out of the dataset:
# about half of those are undersides (nearly all dorsal images score above 0.999)
CONF_DORSAL_MIN = 0.9

# specimen records reviewed by hand: the name the museum gave the specimen is, in the Catalogue of Life, another
# species than its directory's name. The record is read under the name in `read_as`, the museum's name for it
# as the release holds it, whether or not a directory is named after that species; with none it is left out
FPATH_RECORD_ADJUSTMENTS = paths["data"]["leps"] / "record_adjustments.csv"

# The dataset is of butterflies, and so are its trees: a species the Catalogue of Life has in one of these
# families, which are not the butterflies', is left out. The castniids are moths. Their specimens came in with
# the butterflies under a genus name that is theirs and a butterfly's too (nymphalidae/elina_*: the museums
# record them as Castnia), and under a name GBIF's backbone took for a swallowtail's (papilionidae/papilio_licus:
# the museum records them as Papilio linus Cramer, 1779, another castniid than the one the release reads the
# directory's name as). No tip of the trees is of the family, so the tree has no place for its species
FAMILIES_LEFT_OUT = ["castniidae"]


def load_imgs() -> pd.DataFrame:
    """
    The dataset's images, as their rows of the images CSV: the dorsal images, one per specimen record (`uuid`),
    without the records a reviewed table leaves out (FPATH_RECORD_ADJUSTMENTS) and the species of a family that
    is not the butterflies' (FAMILIES_LEFT_OUT).
    Adds each image's `family` directory, species directory (`subdir`), `read_as`, `name_src` and `cid`.

    `read_as` is the name the reviewed table reads the image's record under (the museum's name for the
    specimen as the Catalogue of Life holds it, not its directory's), unset for nearly all images.
    `name_src` is the name the image comes with: that one, or else its directory's, all its parts.
    `cid` is the image's class id: the species that name is in the Catalogue of Life (col.species_of). A
    subspecies is its species', and two names the release holds under one species are one class.

    Dorsal: the classifier's call (`class_dv`) where it is confident (`confidence_dv`), unless the source's own
    label (`position`, mostly unset) says ventral.

    A record's images are mostly near-duplicate photos of the one specimen, which a split would otherwise draw
    onto both sides of the ID evaluation. The record keeps its most confidently dorsal image (ties: the first
    by file name): where its images are the specimen's two sides, the underside the classifier took for dorsal
    is usually the less confident one.
    """
    usecols = ["mask_path", "mask_name", "class_dv", "confidence_dv", "position", "uuid"]
    df_imgs = pd.read_csv(paths["csv"]["leps"]["imgs"], usecols=usecols)
    records = pd.read_csv(FPATH_RECORD_ADJUSTMENTS, usecols=["uuid", "read_as"], dtype=str)
    read_as = records.dropna(subset=["read_as"]).set_index("uuid").read_as
    left_out = set(records.uuid) - set(read_as.index)
    df_imgs = df_imgs[~df_imgs.uuid.astype(str).isin(left_out)]
    df_imgs = df_imgs[df_imgs.class_dv == "dorsal"]
    n_imgs_class_dv = len(df_imgs)
    df_imgs = df_imgs[(df_imgs.confidence_dv >= CONF_DORSAL_MIN) & (df_imgs.position != "ventral")]
    n_imgs_dorsal = len(df_imgs)
    df_imgs = df_imgs.sort_values(["confidence_dv", "mask_name"], ascending=[False, True]).drop_duplicates("uuid").sort_index()
    n_imgs_record = len(df_imgs)

    dirs = df_imgs.mask_path.str.strip().str.split("/")
    df_imgs["family"] = dirs.str[-3]
    df_imgs["subdir"] = dirs.str[-2]
    df_imgs["read_as"] = df_imgs.uuid.astype(str).map(read_as)
    df_imgs["name_src"] = df_imgs.read_as.fillna(df_imgs.subdir)
    col = load_col()
    cids = {name: species_of(name, col) for name in df_imgs.name_src.unique()}
    df_imgs["cid"] = df_imgs.name_src.map(cids)
    cids_left_out = {cid for cid in cids.values() if taxonomy_of(cid, col)["family"] in FAMILIES_LEFT_OUT}
    df_imgs = df_imgs[~df_imgs.cid.isin(cids_left_out)]
    print(
        f"Images classified dorsal: {n_imgs_class_dv:,} -> {n_imgs_dorsal:,} confidently, and not ventral by "
        f"their source -> {n_imgs_record:,} at one per specimen record -> {len(df_imgs):,} of butterflies"
    )

    return df_imgs

def get_cids_leps():
    """
    Family directory -> sorted `cid`s (species_ids.load_imgs): the species that directory holds at least one
    of the dataset's images of.
    """
    df_imgs = load_imgs()
    return {family: sorted(set(df_family.cid)) for family, df_family in df_imgs.groupby("family")}
