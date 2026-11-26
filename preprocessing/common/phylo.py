from collections import Counter, defaultdict
from copy import deepcopy
from typing import Dict, List, Optional, Tuple
from Bio.Phylo.BaseTree import Tree, Clade

import pdb


# Default rank order from broad -> specific (excluding species)
RANK_ORDER = ["order", "family", "subfamily", "tribe", "genus"]


def get_leaf_names(tree: Tree) -> List[str]:
    return [leaf.name for leaf in tree.get_terminals() if leaf.name is not None]

# augment_tree_with_polytomies() helper
def get_available_ranks(
    class_data: Dict[str, Dict[str, Optional[str]]],
    candidate_ranks: Optional[List[str]] = None,
) -> List[str]:
    """
    Detect which taxonomic ranks are actually available (non-None) in class_data.
    Returns ranks in order from broadest to most specific.

    Parameters
    ----------
    class_data
        Dict of class-id -> {rank: value, ...}
    candidate_ranks
        Optional list of ranks to check. If None, uses RANK_ORDER.
        Should be ordered from broad to specific.

    Returns
    -------
    available_ranks
        Subset of candidate_ranks that have at least one non-None value in class_data.
        Ordered from broad to specific (genus last).
    """
    if candidate_ranks is None:
        candidate_ranks = RANK_ORDER

    available = []
    for rank in candidate_ranks:
        # Check if this rank has any non-None values in the class_data
        for cid_data in class_data.values():
            if cid_data.get(rank) is not None:
                available.append(rank)
                break

    return available

# augment_tree_with_polytomies() helper
def add_child_as_polytomy(
    node: Clade,
    cid: str,
    branch_length: Optional[float] = 0.0,
) -> None:
    node.clades.append(Clade(name=cid, branch_length=branch_length))

# augment_tree_with_polytomies() helper
def build_mean_tip_depth_map(tree: Tree, depths: Dict) -> Dict[Clade, float]:
    """
    node -> mean depth of its descendant tips. Grafted tips attach with branch length mean - depth(node),
    extending them to the mean tip depth of the clade they join -- never negative, since every descendant
    tip is at least as deep as the node.
    """
    means: Dict[Clade, float] = {}

    def walk(node: Clade) -> Tuple[float, int]:
        if not node.clades:
            return depths[node], 1
        total, count = 0.0, 0
        for child in node.clades:
            child_total, child_count = walk(child)
            total += child_total
            count += child_count
        means[node] = total / count
        return total, count

    walk(tree.root)
    return means

# augment_tree_with_polytomies() helper
def find_taxon_anchors(
    tree: Tree,
    tip_data: Dict[str, Dict[str, Optional[str]]],
    rank_order: List[str],
) -> Dict[Tuple[str, str], Clade]:
    """
    (rank, taxon) -> the node a missing member of the taxon attaches at, from the tips `tip_data` puts in
    the taxon:

    - two or more tips: their most recent common ancestor.
    - one tip: its nearest ancestor that also holds a tip of another taxon of that rank, i.e. the point where
      the taxon splits from its nearest neighbour. No entry when the tree has no tip of another taxon.

    Every tip of the taxon counts, so the node does not depend on tip names or order. Tips without a
    `tip_data` entry, or with no value at a rank, are not evidence at that rank.
    """
    parent: Dict[Clade, Clade] = {}
    for node in tree.find_clades():
        for child in node.clades:
            parent[child] = node

    lineages: Dict[str, List[Clade]] = {}  # tip name -> [tip, ..., root]
    for tip in tree.get_terminals():
        if tip.name in tip_data:
            lineage = [tip]
            while lineage[-1] in parent:
                lineage.append(parent[lineage[-1]])
            lineages[tip.name] = lineage

    anchors: Dict[Tuple[str, str], Clade] = {}
    for rank in rank_order:
        tips_by_taxon: Dict[str, List[str]] = defaultdict(list)
        for name in lineages:
            taxon = tip_data[name][rank]
            if taxon is not None:
                tips_by_taxon[taxon].append(name)

        n_tips_below = Counter()  # node -> tips of any taxon of this rank beneath it
        for names in tips_by_taxon.values():
            for name in names:
                n_tips_below.update(lineages[name])

        for taxon, names in tips_by_taxon.items():
            n_taxon_below = Counter()  # node -> tips of this taxon beneath it
            for name in names:
                n_taxon_below.update(lineages[name])
            # rootward from one of the taxon's tips: the first node holding all of them (and, for a lone
            # tip, a tip of another taxon as well)
            for node in lineages[names[0]]:
                if n_taxon_below[node] == len(names) and (len(names) > 1 or n_tips_below[node] > 1):
                    anchors[(rank, taxon)] = node
                    break

    return anchors

def find_graft_points(
    tree: Tree,
    class_data: Dict[str, Dict[str, Optional[str]]],
    tip_data: Dict[str, Dict[str, Optional[str]]],
) -> Dict[str, Tuple[str, Clade]]:
    """
    Class missing from the tree -> (rank, node): the node it attaches at, and the rank of the taxon that puts it
    there. That is the most specific taxon of the class with a tip on the tree (find_taxon_anchors): its genus,
    else its tribe, subfamily, family, ... (the ranks `class_data` carries, skipping those the class has no
    value for). A class none of whose taxa has a tip goes to the root, under the rank "root".
    """
    rank_order = get_available_ranks(class_data)
    anchors = find_taxon_anchors(tree, tip_data, rank_order)

    points = {}
    for cid in sorted(set(class_data.keys()) - set(get_leaf_names(tree))):
        points[cid] = ("root", tree.root)
        for rank in reversed(rank_order):
            anchor = anchors.get((rank, class_data[cid][rank]))
            if anchor is not None:
                points[cid] = (rank, anchor)
                break

    return points

def augment_tree_with_polytomies(
    tree: Tree,
    class_data: Dict[str, Dict[str, Optional[str]]],
    tip_data: Dict[str, Dict[str, Optional[str]]],
) -> Tree:
    """
    Add the classes missing from a phylogenetic tree as polytomies, placed by their taxonomy.

    A missing class attaches where its most specific taxon with a tip on the tree sits (find_graft_points):
    its genus if the genus is on the tree, else its tribe, subfamily, family, ... (the ranks `class_data`
    carries, skipping those the class has no value for), else the root. That node is the taxon's own most
    recent common ancestor when it has two or more tips, and its split from the nearest other taxon of that
    rank when it has one (find_taxon_anchors).

    Branch length: mean pre-graft tip depth of the attachment node's clade minus the node's depth, extending
    each tip to the average depth of the clade it joins.

    Parameters
    ----------
    tree
        Bio.Phylo tree with some subset of classes already present as leaves.
    class_data
        The classes the tree must carry, class id -> {rank: taxon or None, ...}, e.g.
            {"A": {"family": "family1", "subfamily": "sub1" or None, "tribe": "tribe1" or None, "genus": "genus1"}, ...}
        Available ranks are auto-detected from it.
    tip_data
        The taxonomy of the tree's tips, tip name -> {rank: taxon or None, ...}: which tips locate each
        taxon on the tree. A tip need not be a class, and a class' entry here need not equal its
        `class_data` one (a tip standing for a species under another name counts for that species' taxa).

    Returns
    -------
    augmented_tree
        Copy of the tree with the missing classes added as polytomies.
    """
    tree = deepcopy(tree)

    points = find_graft_points(tree, class_data, tip_data)

    if not points:
        return tree

    # Pre-graft structures. Node objects persist through grafting (children are only appended), so they
    # stay valid for every attachment below; the root's mean is the global mean tip depth.
    depths = tree.depths()
    mean_tip_depth = build_mean_tip_depth_map(tree, depths)

    for cid, (_, graft_node) in points.items():
        add_child_as_polytomy(
            node=graft_node,
            cid=cid,
            branch_length=mean_tip_depth[graft_node] - depths[graft_node],
        )

    return tree

def prune_tree(tree, class_data):
    tree = deepcopy(tree)
    for tip in tree.get_terminals():
        if tip.name not in class_data.keys():
            tree.prune(target=tip.name)
    return tree
