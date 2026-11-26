"""
python -m preprocessing.leps.phylo
"""

from Bio import Phylo
from Bio.Phylo.BaseTree import Clade, Tree
from collections import Counter
from copy import deepcopy
from typing import Dict, List, Optional, Set

from utils.utils import load_pickle, save_pickle
from utils.paths import paths
from preprocessing.common.phylo import augment_tree_with_polytomies, find_graft_points, get_leaf_names, prune_tree
from preprocessing.leps.col import load_col, species_of, taxonomy_of


def build_tree_leps() -> Tree:
    # the tips keep their builders' labels, subspecies included: the synonym step says which species each is
    return Phylo.read(paths["raw_tree"]["leps"], "newick")

def build_tree_nymph() -> Tree:
    tree = Phylo.read(paths["raw_tree"]["leps_nymph"], "newick")
    for tip in tree.get_terminals():
        if tip.name in ("sp_1", "genus2_annette", "genus2_andromica"):
            tree.prune(target=tip.name)
    return tree

def combine_trees_leps_nymph(
    tree_leps: Tree,
    tree_nymph: Tree,
    tip_data: Dict[str, Dict[str, str | None]],
) -> Tree:
    """
    Merge the Lepidoptera tree with the Nymphalidae tree.

        Design goals
        ------------
        - Keep the Leps tree as the global backbone.
        - Preserve the Nymph tree's Nymphalidae clade exactly, without branch-length scaling.
        - Keep every Leps tip outside Nymphalidae in place.

        The Nymph tree is rooted with a few outgroup tips of other families; only
        its Nymphalidae clade is merged (the outgroups would otherwise set the height
        the attachment has to accommodate, and carry no placement the backbone lacks).
        That clade replaces the Leps tree's own Nymphalidae tips: it is attached at
        the lowest ancestor on the original Leps Nymphalidae path that can still keep
        the merged tree ultrametric at the Leps depth. A Leps-only Nymphalidae tip is
        left off the merged tree: the clade has no placement for it, and its class
        is grafted by its taxonomy like any other the tree lacks
        (augment_tree_with_polytomies).

        Families and genera are the tips' own (tip_data, see build_tip_data), not
        read off their names: the Catalogue of Life's for the species a tip is.
    """

    out = deepcopy(tree_leps)

    leps_tips = tip_names(out.root)
    leps_nymphalidae_tips = {
        cid
        for cid in leps_tips
        if tip_data.get(cid, {}).get("family") == "nymphalidae"
    }
    if not leps_nymphalidae_tips:
        return out

    nymph_nymphalidae_tips = {
        cid
        for cid in tip_names(tree_nymph.root)
        if tip_data.get(cid, {}).get("family") == "nymphalidae"
    }
    nymph_root = deepcopy(tree_nymph.common_ancestor(sorted(nymph_nymphalidae_tips)))
    nymph_tips = tip_names(nymph_root)

    # Leps tips the Nymph clade replaces: the backbone's own Nymphalidae, plus any tip the clade itself carries
    replaced_tips = leps_nymphalidae_tips | (leps_tips & nymph_tips)

    target_height = tree_height(out)
    nymph_anchor = out.common_ancestor(sorted(leps_nymphalidae_tips))
    anchor = lowest_feasible_anchor(out, nymph_anchor, subtree_height(nymph_root), target_height)
    if anchor is None:
        return out

    # Attach first, then drop the replaced tips (by object: the clade carries the shared names too). The anchor
    # keeps the Nymph clade as a child throughout, so pruning beneath it can never collapse it away.
    replaced = [tip for tip in out.get_terminals() if tip.name in replaced_tips]
    attach_subtree_at_anchor(out, anchor, nymph_root, target_height)
    for tip in replaced:
        out.prune(tip)

    return out

# combine_trees_leps_nymph() helper
def tip_names(clade: Clade) -> Set[str]:
    return {tip.name for tip in clade.get_terminals() if tip.name is not None}

# combine_trees_leps_nymph() helper
def tree_height(tree: Tree) -> float:
    root = tree.root
    return max(tree.distance(root, tip) for tip in tree.get_terminals())

# combine_trees_leps_nymph() helper
def subtree_height(clade: Clade) -> float:
    if not clade.clades:
        return 0.0
    return max((child.branch_length or 0.0) + subtree_height(child) for child in clade.clades)

# combine_trees_leps_nymph() helper
def find_parent(root: Clade, target: Clade) -> Optional[Clade]:
    for parent in root.find_clades(order="level"):
        for child in parent.clades:
            if child is target:
                return parent
    return None

# combine_trees_leps_nymph() helper
def path_to_clade(root: Clade, target: Clade) -> List[Clade]:
    path: List[Clade] = []

    def dfs(cur: Clade) -> bool:
        path.append(cur)
        if cur is target:
            return True
        for child in cur.clades:
            if dfs(child):
                return True
        path.pop()
        return False

    found = dfs(root)
    return path if found else []

# combine_trees_leps_nymph() helper
def lowest_feasible_anchor(
    tree: Tree,
    target: Clade,
    required_height: float,
    target_height: float,
) -> Optional[Clade]:
    path = path_to_clade(tree.root, target)
    if not path:
        return None

    for node in reversed(path):
        node_depth = tree.distance(tree.root, node)
        if node_depth + required_height <= target_height + 1e-8:
            return node

    return None

# combine_trees_leps_nymph() helper
def replace_child(parent: Clade, old_child: Clade, new_child: Clade) -> None:
    for idx, child in enumerate(parent.clades):
        if child is old_child:
            parent.clades[idx] = new_child
            return

# combine_trees_leps_nymph() helper
def attach_subtree_at_anchor(tree: Tree, anchor: Clade, residual_root: Clade, target_height: float) -> None:
    """
    Attach residual_root under anchor while preserving all existing Leps terminals
    and keeping terminal depth at target_height.
    """

    anchor_depth = tree.distance(tree.root, anchor)
    residual_root.branch_length = max(
        0.0,
        target_height - anchor_depth - subtree_height(residual_root),
    )

    if not anchor.is_terminal():
        anchor.clades.append(residual_root)
        return

    parent = find_parent(tree.root, anchor)
    if parent is None:
        # Defensive fallback: this should not happen for a normal rooted tree.
        anchor.clades.append(residual_root)
        return

    # Split a terminal anchor into a small internal node so the original Leps
    # tip remains terminal and keeps its original root distance.
    old_branch = anchor.branch_length or 0.0
    anchor.branch_length = 0.0

    wrapper = Clade(name=None, branch_length=old_branch)
    wrapper.clades = [anchor, residual_root]
    replace_child(parent, anchor, wrapper)

# main() helper
def build_tip_data(
    tips: Set[str],
    class_data: Dict[str, Dict[str, str | None]],
) -> Dict[str, Dict[str, str | None]]:
    """
    Taxonomy of the trees' tips, {tip: {"family", "subfamily", "tribe", "genus"}}: which tips locate each
    taxon on the trees. A tip a class stands on (the synonym step renamed it to the class id) has the class's
    taxonomy. Any other has the Catalogue of Life's for the species its label is (col.species_of), as a class
    of that species would: a tip counts for the genus the release has its species in, not for the one in its
    label. Tips the release gives no family get no entry.
    """
    col = load_col()

    tip_data = {}
    for tip in tips:
        if tip in class_data:
            tip_data[tip] = {rank: class_data[tip][rank] for rank in ["family", "subfamily", "tribe", "genus"]}
        else:
            tax = taxonomy_of(species_of(tip, col), col)
            if tax["family"] is not None:
                tip_data[tip] = tax
    return tip_data

# main() helper
def rename_class_tips(tree: Tree, tip_2_cid: Dict[str, str]) -> None:
    """
    Rename the tips the synonym step found classes to stand on (tip -> cid) to their class ids, so those
    classes take their real tree placements instead of being polytomy-grafted. `tip_2_cid` is the synonym
    step's map for this tree: the other tree's would name two of this one's tips after one class, and the
    merge and the pruning that follow find tips by name.
    """
    for tip in tree.get_terminals():
        if tip.name in tip_2_cid:
            tip.name = tip_2_cid[tip.name]

    tips_twice = sorted(tip for tip, n_tips in Counter(get_leaf_names(tree)).items() if n_tips > 1)
    if tips_twice:
        raise ValueError(f"Tips of one tree carry a name twice after the classes' tips are renamed: {tips_twice}")

def main():
    print("Building Lepidoptera tree...")

    tree_leps = build_tree_leps()
    tree_nymph = build_tree_nymph()

    tip_2_cid = load_pickle(paths["preproc"]["leps"] / "intermediaries/synonyms.pkl")
    rename_class_tips(tree_leps, tip_2_cid["leps"])
    rename_class_tips(tree_nymph, tip_2_cid["nymph"])

    class_data = load_pickle(paths["metadata"]["leps"] / "class_data.pkl")
    tip_data = build_tip_data(tip_names(tree_leps.root) | tip_names(tree_nymph.root), class_data)

    tree_merge = combine_trees_leps_nymph(tree_leps, tree_nymph, tip_data)
    # trained-on tree minus the polytomy grafts: real placements only
    tree_prepoly = prune_tree(tree_merge, class_data)
    tree_poly = augment_tree_with_polytomies(tree_merge, class_data, tip_data)
    tree_poly_pruned = prune_tree(tree_poly, class_data)
    # the phylo targets index the tree's tips by class id: a class on two tips would have both written into
    # its one row of the covariance matrix
    if sorted(get_leaf_names(tree_poly_pruned)) != sorted(class_data):
        raise ValueError("The tips of the finished tree are not the classes, each once")
    # how each class came by its place on the tree: "tip" (it stands on a tip of a source tree), or the rank of
    # the taxon it was grafted by ("genus", "tribe", ..., "root")
    placements = {cid: "tip" for cid in get_leaf_names(tree_prepoly)}
    placements.update({cid: rank for cid, (rank, _) in find_graft_points(tree_merge, class_data, tip_data).items()})

    save_pickle(tree_prepoly, paths["preproc"]["leps"] / "intermediaries/tree_prepoly.pkl")
    save_pickle(tree_poly_pruned, paths["metadata"]["leps"] / "tree.pkl")
    save_pickle(placements, paths["preproc"]["leps"] / "intermediaries/tree_placements.pkl")
    print("Lepidoptera tree complete")


if __name__ == "__main__":
    main()
