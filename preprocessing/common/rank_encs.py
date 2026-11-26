from typing import Sequence
from bidict import bidict

from utils.utils import load_pickle, save_pickle
from utils.paths import paths


def build_rank_encs(
    dataset: str,
    ranks: Sequence[str],
) -> dict[str, bidict]:
    """
    Build rank key maps with deterministic ordering.

    Args:
    - dataset: dataset name, e.g. "leps"
    - ranks: ordered list of ranks to build, e.g. ["genus", "species"]

    Returns:
    - dict rank_name -> bidict(rank_value -> integer_key)
    """
    class_data = load_pickle(paths["metadata"][dataset] / "class_data.pkl")
    cids_sorted = sorted(class_data.keys())

    rank_encs: dict[str, bidict] = {rank: bidict() for rank in ranks}

    for rank in ranks:
        rank_values = sorted({class_data[cid][rank] for cid in cids_sorted})
        for rkey, value in enumerate(rank_values):
            rank_encs[rank][value] = rkey

    save_pickle(rank_encs, paths["metadata"][dataset] / "rank_encs.pkl")
