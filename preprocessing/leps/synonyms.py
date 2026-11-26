"""
python -m preprocessing.leps.synonyms

Creates:
preprocessing/leps/intermediaries/synonyms.pkl

A class is a species as the Catalogue of Life holds it, under the release's accepted name
(species_ids.load_imgs). The trees were labelled by their builders, often with another
name of the species: the tree has boloria_euphrosyne where the class is
clossiana_euphrosyne. This step finds the tips that are the classes' species and
records them, a map per tree: {"leps": {tip: cid}, "nymph": {tip: cid}}. The phylo step
renames each of those tips to its class id, so that the class takes the tip's place on
the tree instead of being grafted.

A tip is the species its label is in the release, read as any other name is
(col.species_of). The reviewed list (name_adjustments.CID_TO_TIP_ADJUSTMENTS) says it
for a label the release does not hold: another spelling, a genus name the release
lacks, or a label older than the species' name (the tip burnsius_albescens is the
voucher of Burnsius albezens). A tip is used where its species is a class.

The release holds as one species many that the trees keep apart, so one class can
have several tips on a tree. Its tip is then the one the reviewed list gives it,
else the one labelled with the class's own name, else the only one carrying its
epithet (pick_tip). Where none of these singles one out, the step fails until the
class is given a tip, or none, in the reviewed list: nothing here should pick among
tips by the order of their names. A class the list gives None takes no tip and is
grafted by its taxonomy.

The two trees are handled apart, and each keeps its own map: a class may stand on a
tip of each, and the phylo step's merge of the trees decides which of the two places
it. A tree's map is for that tree alone. The two trees can give one class tips of
different labels (poladryas_minuta stands on poladryas_arachne on the Lepidoptera tree
and on poladryas_minuta on the Nymphalidae tree, which has both), so one tree's map
applied to the other would put the class on two of its tips.
"""
from typing import Dict, List, Optional, Set, Tuple

from preprocessing.leps.col import load_col, species_of
from preprocessing.leps.name_adjustments import CID_TO_TIP_ADJUSTMENTS
from preprocessing.leps.phylo import build_tree_leps, build_tree_nymph
from preprocessing.leps.species_ids import load_imgs
from utils.utils import save_pickle
from utils.paths import paths

import pdb


def get_raw_tree_tips() -> Tuple[Set[str], Set[str]]:
    tips_leps = {tip.name for tip in build_tree_leps().get_terminals()}
    tips_nymph = {tip.name for tip in build_tree_nymph().get_terminals()}
    return tips_leps, tips_nymph

def pick_tip(cid: str, tips: List[str]) -> str:
    """
    The tip of a class among the tips of one tree that are its species (`tips`): the only one, else the one
    labelled with the class's own name, else the only one carrying its epithet. Without such a tip nothing
    here tells them apart (the order of their names must not), and the step fails: the class needs a reviewed
    tip, or to be reviewed as having none (name_adjustments.CID_TO_TIP_ADJUSTMENTS).
    """
    if len(tips) == 1:
        return tips[0]
    if cid in tips:
        return cid
    epithet = cid.split("_", 1)[1]
    tips_epithet = [tip for tip in tips if tip.split("_")[1] == epithet]
    if len(tips_epithet) != 1:
        raise ValueError(f"No rule picks the tree tip of {cid} among the tips that are its species ({sorted(tips)}): give it one, or None, in CID_TO_TIP_ADJUSTMENTS")
    return tips_epithet[0]

def assign_tips(
    tips: Set[str],
    cids: Set[str],
    tip_2_cid_reviewed: Dict[str, str],
    col: Dict[str, Dict[str, Optional[str]]],
) -> Dict[str, str]:
    """
    tip -> cid for the tips of one tree that classes stand on. A tip the reviewed list names is that class's;
    any other is the class its label's species is (col.species_of). A class with reviewed tips on the tree
    takes its tip among those, any other class among all the tips that are its species (pick_tip).
    """
    tips_cid: Dict[str, List[str]] = {}
    tips_cid_reviewed: Dict[str, List[str]] = {}
    for tip in sorted(tips):
        if tip in tip_2_cid_reviewed:
            tips_cid_reviewed.setdefault(tip_2_cid_reviewed[tip], []).append(tip)
        else:
            tips_cid.setdefault(species_of(tip, col), []).append(tip)

    tip_2_cid = {}
    for cid in sorted((set(tips_cid) | set(tips_cid_reviewed)) & cids):
        tip = pick_tip(cid, tips_cid_reviewed.get(cid) or tips_cid[cid])
        if cid in tips and tip != cid:
            # the phylo step renames `tip` to the class id, which the tree would then carry twice
            raise ValueError(f"The reviewed list gives {cid} the tip {tip}, on a tree that has a tip labelled {cid}")
        tip_2_cid[tip] = cid
    return tip_2_cid

def main():
    print("Finding the classes' tree tips...")

    cids = set(load_imgs().cid)
    col = load_col()
    tips_leps, tips_nymph = get_raw_tree_tips()

    # the reviewed list: the tips it gives a species, and the classes it gives none
    tip_2_cid_reviewed = {tip: species_of(name, col) for name, tip in CID_TO_TIP_ADJUSTMENTS.items() if tip is not None}
    cids_no_tip = {species_of(name, col) for name, tip in CID_TO_TIP_ADJUSTMENTS.items() if tip is None}

    tip_2_cid = {
        "leps": assign_tips(tips_leps, cids - cids_no_tip, tip_2_cid_reviewed, col),
        "nymph": assign_tips(tips_nymph, cids - cids_no_tip, tip_2_cid_reviewed, col),
    }

    save_pickle(tip_2_cid, paths["preproc"]["leps"] / "intermediaries/synonyms.pkl")
    n_cids_tip = len(set(tip_2_cid["leps"].values()) | set(tip_2_cid["nymph"].values()))
    print(f"Tree tips complete: {n_cids_tip:,} of {len(cids):,} classes stand on a tip of a source tree")


if __name__ == "__main__":
    main()
