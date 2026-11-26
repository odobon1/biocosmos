"""
python -m pytest tests/unit/test_phylo.py

Tests for the phylo preprocessing pipeline: tree merge and taxonomic polytomy
fill.  Integration tests use real trees via the shared tree_bundle fixture;
unit tests for augment_tree_with_polytomies operate on small synthetic trees.
"""

from io import StringIO
from itertools import combinations
import random

import pytest
from Bio import Phylo

from preprocessing.leps.phylo import (
    build_tree_leps,
    build_tree_nymph,
    build_tip_data,
    combine_trees_leps_nymph,
    rename_class_tips,
    tip_names,
)
from utils.utils import load_pickle
from utils.paths import paths
from preprocessing.common.phylo import (
    augment_tree_with_polytomies,
    find_graft_points,
    prune_tree,
)


SAMPLE_SIZE = 50

# Treat this entire module as slow so it can be excluded with: -m "not slow".
pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_tree(newick: str):
    return Phylo.read(StringIO(newick), "newick")


def _sample(values: set[str], k: int) -> list[str]:
    vals = sorted(values)
    if len(vals) <= k:
        return vals
    return random.sample(vals, k)


# ---------------------------------------------------------------------------
# Fixtures — integration (real trees)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tree_bundle():

    tree_leps = build_tree_leps()
    tree_nymph = build_tree_nymph()

    # as the phylo step builds them: the tips the classes stand on renamed to their class ids, each tree by its
    # own map of the synonym step
    tip_2_cid = load_pickle(paths["preproc"]["leps"] / "intermediaries/synonyms.pkl")
    rename_class_tips(tree_leps, tip_2_cid["leps"])
    rename_class_tips(tree_nymph, tip_2_cid["nymph"])

    class_data = load_pickle(paths["metadata"]["leps"] / "class_data.pkl")
    tip_data = build_tip_data(tip_names(tree_leps.root) | tip_names(tree_nymph.root), class_data)

    tree_merge = combine_trees_leps_nymph(tree_leps, tree_nymph, tip_data)
    cids_merge = {tip.name for tip in tree_merge.get_terminals()}

    tree_poly = augment_tree_with_polytomies(tree_merge, class_data, tip_data)
    tree_poly_pruned = prune_tree(tree_poly, class_data)

    cids_leps = {tip.name for tip in tree_leps.get_terminals()}
    cids_nymph = {tip.name for tip in tree_nymph.get_terminals()}

    cids_leps_only = cids_leps - cids_nymph
    cids_nymph_only = cids_nymph - cids_leps
    cids_shared = cids_leps & cids_nymph

    cids_leps_cdnymph = {
        cid
        for cid in cids_leps
        if tip_data.get(cid, {}).get("family", "") == "nymphalidae"
    }

    cids_nymph_only_cdnymph = {
        cid
        for cid in cids_nymph_only
        if tip_data.get(cid, {}).get("family", "") == "nymphalidae"
    }

    # the Nymph tree's Nymphalidae clade: all of it but the outgroup tips it is rooted with
    cids_nymph_clade = tip_names(tree_nymph.common_ancestor(sorted(
        cid
        for cid in cids_nymph
        if tip_data.get(cid, {}).get("family", "") == "nymphalidae"
    )))
    # Leps tips of a known family other than Nymphalidae, untouched by the merge
    cids_leps_other_fams = {
        cid
        for cid in cids_leps - cids_leps_cdnymph - cids_nymph_clade
        if cid in tip_data
    }

    bundle = {
        "class_data": class_data,
        "tip_data": tip_data,
        "tree": {
            "leps": tree_leps,
            "nymph": tree_nymph,
            "merge": tree_merge,
            "poly": tree_poly,
            "poly_pruned": tree_poly_pruned,
        },
        "cids": {
            "leps": cids_leps,
            "nymph": cids_nymph,
            "merge": cids_merge,
            "nymph_only": cids_nymph_only,
            "nymph_only_cdnymph": cids_nymph_only_cdnymph,
            "nymph_clade": cids_nymph_clade,
            "leps_cdnymph": cids_leps_cdnymph,
            "leps_other_fams": cids_leps_other_fams,
            "leps_only_non_cdnymph": cids_leps_only - cids_leps_cdnymph,
            "shared_cdnymph": cids_shared & cids_leps_cdnymph,
        }
    }

    return bundle


# ---------------------------------------------------------------------------
# Fixtures — unit (synthetic trees)
# ---------------------------------------------------------------------------

@pytest.fixture()
def tree_pyrisitia():
    """
    Tiny ultrametric tree mimicking the Pyrisitia / Leucidia situation.

    Tree before augmentation (pyrisitia_chamberlaini and pyrisitia_venusta are missing):
        ((pyrisitia_lisa:14.69, leucidia_elvina:14.69):14.69,
          colias_palaeno:29.38);

    After augmentation the three pairs should each be ~29.38:
        pyrisitia_chamberlaini <-> pyrisitia_lisa  ≈ 29.38
        pyrisitia_chamberlaini <-> pyrisitia_venusta ≈ 29.38
        pyrisitia_chamberlaini <-> leucidia_elvina  ≈ 29.38
    """
    newick = (
        "((pyrisitia_lisa:14.69, leucidia_elvina:14.69):14.69, "
        "colias_palaeno:29.38);"
    )
    return _build_tree(newick)


@pytest.fixture()
def class_data_pyrisitia():
    return {
        "pyrisitia_lisa": {
            "family": "Pieridae",
            "subfamily": "Coliadinae",
            "tribe": "Coliadini",
            "genus": "pyrisitia",
        },
        "pyrisitia_chamberlaini": {
            "family": "Pieridae",
            "subfamily": "Coliadinae",
            "tribe": "Coliadini",
            "genus": "pyrisitia",
        },
        "pyrisitia_venusta": {
            "family": "Pieridae",
            "subfamily": "Coliadinae",
            "tribe": "Coliadini",
            "genus": "pyrisitia",
        },
        "leucidia_elvina": {
            "family": "Pieridae",
            "subfamily": "Coliadinae",
            "tribe": "Coliadini",
            "genus": "leucidia",
        },
        "colias_palaeno": {
            "family": "Pieridae",
            "subfamily": "Coliadinae",
            "tribe": "Coliadini",
            "genus": "colias",
        },
    }


# ---------------------------------------------------------------------------
# Integration tests: tree merge
# ---------------------------------------------------------------------------

def test_merge_terminal_taxa(tree_bundle) -> None:
    """
    The merged tree carries, each exactly once: every Leps tip outside Nymphalidae and
    every tip of the Nymph tree's Nymphalidae clade. The Leps-only Nymphalidae tips,
    for which that clade has no placement, and the Nymph tree's outgroup tips are left
    off it.
    """
    cids = tree_bundle["cids"]
    tips_merge = [tip.name for tip in tree_bundle["tree"]["merge"].get_terminals()]

    cids_expected = (cids["leps"] - cids["leps_cdnymph"]) | cids["nymph_clade"]

    assert len(tips_merge) == len(set(tips_merge)), "Merged tree carries a tip twice"
    assert set(tips_merge) == cids_expected, (
        "Merged tree terminals differ from the expected set: "
        f"missing={sorted(cids_expected - set(tips_merge))[:10]}, "
        f"unexpected={sorted(set(tips_merge) - cids_expected)[:10]}"
    )

def test_merge_ultrametric(tree_bundle) -> None:
    """
    Test that all tips of merged tree are equidistant from root within a small tolerance
    """
    tree_merge = tree_bundle["tree"]["merge"]

    tips = tree_merge.get_terminals()
    root = tree_merge.root
    distances = [tree_merge.distance(root, tip) for tip in tips]

    min_dist = min(distances)
    max_dist = max(distances)

    assert (max_dist - min_dist) <= 1e-4, (
        "Merged tree is not ultrametric within tolerance: "
        f"min={min_dist}, max={max_dist}"
    )

def test_merge_tree_depth(tree_bundle) -> None:
    """
    Test that depth of merged tree is approximately the same as depth of Leps tree.
    """
    tree_leps = tree_bundle["tree"]["leps"]
    tree_merge = tree_bundle["tree"]["merge"]

    leps_tips = tree_leps.get_terminals()
    merge_tips = tree_merge.get_terminals()

    depth_leps = max(tree_leps.distance(tree_leps.root, tip) for tip in leps_tips)
    depth_merge = max(tree_merge.distance(tree_merge.root, tip) for tip in merge_tips)

    assert depth_merge == pytest.approx(depth_leps), (
        "Merged tree depth changed relative to Leps tree: "
        f"leps={depth_leps}, merged={depth_merge}"
    )

def test_merge_preserves_dists_nymph(tree_bundle) -> None:
    """
    The Nymph subtree is inserted without any branch-length scaling: the Nymph root is
    attached at depth T - h_nymph so that every Nymph tip reaches exactly depth T.
    Therefore all pairwise distances between shared (Leps ∩ Nymph) Nymphalidae taxa
    must be identical in the Nymph source tree and the merged tree.
    """
    tree_nymph = tree_bundle["tree"]["nymph"]
    tree_merge = tree_bundle["tree"]["merge"]
    cids_shared_cdnymph_sample = _sample(tree_bundle["cids"]["shared_cdnymph"], SAMPLE_SIZE)

    for cid_a, cid_b in combinations(cids_shared_cdnymph_sample, 2):
        dist_nymph = tree_nymph.distance(cid_a, cid_b)
        dist_merge = tree_merge.distance(cid_a, cid_b)
        assert dist_merge == pytest.approx(dist_nymph), (
            f"Nymph pairwise distance changed for {cid_a} vs {cid_b}: "
            f"nymph={dist_nymph}, merged={dist_merge}"
        )

def test_merge_keeps_backbone_placement_of_nymph_outgroups(tree_bundle) -> None:
    """
    The Nymph tree is rooted with outgroup tips of other families, which are not merged:
    a Leps tip that is also one of them keeps its Leps placement, i.e. its distances to
    the other Leps tips outside Nymphalidae.
    """
    tree_leps = tree_bundle["tree"]["leps"]
    tree_merge = tree_bundle["tree"]["merge"]
    cids = tree_bundle["cids"]

    cids_outgroup_on_leps = (cids["nymph"] - cids["nymph_clade"]) & cids["leps_other_fams"]
    assert cids_outgroup_on_leps

    cids_other_sample = _sample(cids["leps_other_fams"] - cids_outgroup_on_leps, SAMPLE_SIZE)
    for cid_a in sorted(cids_outgroup_on_leps):
        for cid_b in cids_other_sample:
            dist_leps = tree_leps.distance(cid_a, cid_b)
            dist_merge = tree_merge.distance(cid_a, cid_b)
            assert dist_merge == pytest.approx(dist_leps), (
                f"Pairwise distance changed for {cid_a} vs {cid_b}: "
                f"leps={dist_leps}, merged={dist_merge}"
            )

def test_merge_preserves_dists_nymph_to_other_families(tree_bundle) -> None:
    """
    The Nymph clade is attached where the Leps tree's own Nymphalidae meet their sister
    lineage (its outgroup tips, which would force the attachment a node higher, are not
    merged), so the distance from a shared Nymphalidae tip to a Leps tip of another family
    is the same in the Leps tree and the merged tree.
    """
    tree_leps = tree_bundle["tree"]["leps"]
    tree_merge = tree_bundle["tree"]["merge"]

    cids_shared_cdnymph_sample = _sample(tree_bundle["cids"]["shared_cdnymph"], SAMPLE_SIZE)
    cids_other_sample = _sample(tree_bundle["cids"]["leps_other_fams"], SAMPLE_SIZE)
    for cid_a in cids_shared_cdnymph_sample:
        for cid_b in cids_other_sample:
            dist_leps = tree_leps.distance(cid_a, cid_b)
            dist_merge = tree_merge.distance(cid_a, cid_b)
            assert dist_merge == pytest.approx(dist_leps), (
                f"Cross-family distance changed for {cid_a} vs {cid_b}: "
                f"leps={dist_leps}, merged={dist_merge}"
            )

def test_merge_preserves_dists_leps_only_non_nymph(tree_bundle) -> None:
    """
    All non-Nymphalidae Leps-only taxa lie entirely outside the replaced Nymphalidae
    subtree, so their pairwise distances must be identical between the Leps source tree
    and the merged tree. Samples SAMPLE_SIZE taxa from that partition and checks every pair.
    """
    tree_leps = tree_bundle["tree"]["leps"]
    tree_merge = tree_bundle["tree"]["merge"]

    cids_leps_only_non_cdnymph_sample = _sample(tree_bundle["cids"]["leps_only_non_cdnymph"], SAMPLE_SIZE)
    for cid_a, cid_b in combinations(cids_leps_only_non_cdnymph_sample, 2):
        dist_leps = tree_leps.distance(cid_a, cid_b)
        dist_merge = tree_merge.distance(cid_a, cid_b)

        assert dist_merge == pytest.approx(dist_leps), (
            f"Pairwise distance changed for {cid_a} vs {cid_b}: "
            f"leps={dist_leps}, merged={dist_merge}"
        )

def test_merge_preserves_dists_nymph_only(tree_bundle) -> None:
    """
    Nymph-only Nymphalidae taxa remain inside the intact inserted Nymph subtree, so their
    pairwise distances must be exactly preserved in the merged tree.
    """
    tree_nymph = tree_bundle["tree"]["nymph"]
    tree_merge = tree_bundle["tree"]["merge"]

    cids_nymph_only_sample = _sample(tree_bundle["cids"]["nymph_only_cdnymph"], SAMPLE_SIZE)
    for cid_a, cid_b in combinations(cids_nymph_only_sample, 2):
        dist_nymph = tree_nymph.distance(cid_a, cid_b)
        dist_merge = tree_merge.distance(cid_a, cid_b)
        assert dist_merge == pytest.approx(dist_nymph), (
            f"Nymph-only pairwise distance changed for {cid_a} vs {cid_b}: "
            f"nymph={dist_nymph}, merged={dist_merge}"
        )

def test_merge_preserves_dists_nymph_only_and_shared(tree_bundle) -> None:
    """
    Cross-pair distances between Nymph-only Nymphalidae taxa and shared (Leps ∩ Nymph)
    Nymphalidae taxa are preserved exactly because that clade is inserted without scaling.
    Checks every pair in the cross-product of sampled nymph_only_cdnymph x shared_cdnymph.
    """
    cids_nymph_only_sample = _sample(tree_bundle["cids"]["nymph_only_cdnymph"], SAMPLE_SIZE)
    cids_shared_cdnymph_sample = _sample(tree_bundle["cids"]["shared_cdnymph"], SAMPLE_SIZE)
    tree_nymph = tree_bundle["tree"]["nymph"]
    tree_merge = tree_bundle["tree"]["merge"]
    for cid_a in cids_nymph_only_sample:
        for cid_b in cids_shared_cdnymph_sample:
            dist_nymph = tree_nymph.distance(cid_a, cid_b)
            dist_merge = tree_merge.distance(cid_a, cid_b)
            assert dist_merge == pytest.approx(dist_nymph), (
                f"Nymph cross-pair distance changed for {cid_a} vs {cid_b}: "
                f"nymph={dist_nymph}, merged={dist_merge}"
            )


# ---------------------------------------------------------------------------
# Integration tests: poly tree
# ---------------------------------------------------------------------------

def test_poly_ultrametric(tree_bundle) -> None:
    """
    Test that all tips of the poly-pruned tree are equidistant from root within
    a small tolerance.
    """
    tree_poly_pruned = tree_bundle["tree"]["poly_pruned"]

    tips = tree_poly_pruned.get_terminals()
    root = tree_poly_pruned.root
    distances = [tree_poly_pruned.distance(root, tip) for tip in tips]

    min_dist = min(distances)
    max_dist = max(distances)

    assert (max_dist - min_dist) <= 1e-4, (
        "Poly-pruned tree is not ultrametric within tolerance: "
        f"min={min_dist}, max={max_dist}"
    )

def test_poly_tree_depth(tree_bundle) -> None:
    """
    Test that depth of the poly-pruned tree is approximately the same as depth
    of the Leps tree.
    """
    tree_leps = tree_bundle["tree"]["leps"]
    tree_poly_pruned = tree_bundle["tree"]["poly_pruned"]

    leps_tips = tree_leps.get_terminals()
    poly_tips = tree_poly_pruned.get_terminals()

    depth_leps = max(tree_leps.distance(tree_leps.root, tip) for tip in leps_tips)
    depth_poly = max(tree_poly_pruned.distance(tree_poly_pruned.root, tip) for tip in poly_tips)

    assert depth_poly == pytest.approx(depth_leps), (
        "Poly-pruned tree depth changed relative to Leps tree: "
        f"leps={depth_leps}, poly_pruned={depth_poly}"
    )


def test_poly_tips_are_the_classes_each_once(tree_bundle) -> None:
    """
    The trained-on tree carries every class on one tip, and nothing else: the phylo targets
    index its tips by class id.
    """
    tips = [tip.name for tip in tree_bundle["tree"]["poly_pruned"].get_terminals()]

    assert sorted(tips) == sorted(tree_bundle["class_data"])


def test_poly_no_class_hangs_at_the_root(tree_bundle) -> None:
    """
    Every class has a taxon with a tip on the trees, its family at the least: a class that
    none of its taxa places would hang at the root, as far from its own family as from any
    other, which is no place on the tree.
    """
    graft_points = find_graft_points(tree_bundle["tree"]["merge"], tree_bundle["class_data"], tree_bundle["tip_data"])

    assert not sorted(cid for cid, (rank, _) in graft_points.items() if rank == "root")


def test_poly_families_are_clades(tree_bundle) -> None:
    """
    In the trained-on tree every family is one clade: the MRCA of a family's classes has
    no class of another family beneath it. Holds for the real placements only if the
    family labels agree with the trees, and for the grafted classes only if none is
    attached above its own family's crown.
    """
    tree_poly_pruned = tree_bundle["tree"]["poly_pruned"]
    class_data = tree_bundle["class_data"]

    tips_by_family = {}
    for tip in tree_poly_pruned.get_terminals():
        tips_by_family.setdefault(class_data[tip.name]["family"], []).append(tip)

    for family, tips in sorted(tips_by_family.items()):
        crown = tree_poly_pruned.common_ancestor(tips) if len(tips) > 1 else tips[0]
        cids_foreign = sorted(tip_names(crown) - {tip.name for tip in tips})
        assert not cids_foreign, (
            f"{len(cids_foreign)} classes of other families sit inside {family}: {cids_foreign[:10]}"
        )


# ---------------------------------------------------------------------------
# Unit tests: augment_tree_with_polytomies (synthetic trees)
# ---------------------------------------------------------------------------

def _genus_class_data(cids, family="family1"):
    """class_data for classes named <genus>_<x> of one family, with no subfamily / tribe."""
    return {
        cid: {"family": family, "subfamily": None, "tribe": None, "genus": cid.split("_")[0]}
        for cid in cids
    }


@pytest.fixture()
def class_data_nonultra():
    return {
        # on the tree
        "alpha_1": {"family": "F1", "subfamily": "S1", "genus": "alpha"},
        "alpha_2": {"family": "F1", "subfamily": "S1", "genus": "alpha"},
        "beta_1":  {"family": "F1", "subfamily": "S1", "genus": "beta"},
        "zeta_1":  {"family": "F2", "subfamily": "SZ", "genus": "zeta"},
        # missing
        "alpha_3": {"family": "F1", "subfamily": "S1", "genus": "alpha"},  # genus on the tree
        "gamma_1": {"family": "F1", "subfamily": "S2", "genus": "gamma"},  # genus and subfamily not on it -> family
    }


def test_poly_grafts_extend_to_local_mean_tip_depth(class_data_nonultra) -> None:
    """
    Non-ultrametric tree (tip depths 10/10/4/4). alpha_3 joins its genus' ancestor, the deep
    node at depth 9, and extends to that clade's mean tip depth 10 -- branch +1, where a
    global-average rule would give 7 - 9 = -2 (grafted branch lengths must never go
    negative). gamma_1 joins its family's ancestor, the root, and extends to the global
    mean tip depth 7.
    """
    newick = "((alpha_1:1, alpha_2:1):9, beta_1:4, zeta_1:4);"
    tree = augment_tree_with_polytomies(_build_tree(newick), class_data_nonultra, class_data_nonultra)

    depths = {tip.name: tree.distance(tree.root, tip) for tip in tree.get_terminals()}
    assert depths["alpha_3"] == pytest.approx(10.0)
    assert depths["gamma_1"] == pytest.approx(7.0)

    for cid in ("alpha_3", "gamma_1"):
        assert tree.find_any(name=cid).branch_length >= 0.0
    # alpha_3 hangs off the deep node joining alpha_1/alpha_2, one unit above its clade's tips
    assert tree.find_any(name="alpha_3").branch_length == pytest.approx(1.0)


class TestPolytomyPlacement:

    def test_poly_missing_pyrisitia_get_correct_distances(
        self, tree_pyrisitia, class_data_pyrisitia
    ):
        """
        Missing Pyrisitia species join the tree where their genus' only tip splits from
        the nearest other genus (the Pyrisitia/Leucidia divergence, not the root), giving
        ~29.38 distances to all congeners and to leucidia.

        This is a regression test for the bug where missing congeners were
        assigned 0-length branches to the root, resulting in wrong distances
        (~19.95 instead of ~29.38).
        """
        expected = 29.38

        tree = augment_tree_with_polytomies(tree_pyrisitia, class_data_pyrisitia, class_data_pyrisitia)

        pairs = [
            ("pyrisitia_chamberlaini", "pyrisitia_lisa"),
            ("pyrisitia_chamberlaini", "pyrisitia_venusta"),
            ("pyrisitia_chamberlaini", "leucidia_elvina"),
            ("pyrisitia_lisa", "leucidia_elvina"),
        ]
        for a, b in pairs:
            d = tree.distance(a, b)
            assert abs(d - expected) < 0.01, (
                f"{a} <-> {b}: got {d:.4f}, expected ~{expected}"
            )

    def test_poly_noop_when_no_missing_species(self, tree_pyrisitia, class_data_pyrisitia):
        """
        When no class is missing the tree should be unchanged.
        """
        class_data = {
            cid: class_data_pyrisitia[cid]
            for cid in ("pyrisitia_lisa", "leucidia_elvina", "colias_palaeno")
        }
        tree = augment_tree_with_polytomies(tree_pyrisitia, class_data, class_data)

        assert sorted(tip_names(tree.root)) == sorted(tip_names(tree_pyrisitia.root))

    def test_poly_own_ancestor_or_split_from_neighbour(self):
        """
        A taxon with two or more tips on the tree takes missing members at those tips'
        common ancestor; one with a single tip, where that tip splits from the nearest
        other taxon of its rank. A genus with no tip is placed the same way by the next
        rank up that has one.
        """
        # On the tree: genus1_a, genus1_b, genus2_d, genus4_i
        # Missing: genus1_c, genus2_e/genus2_f, genus3_g/genus3_h
        tree = _build_tree("(((genus1_a:1,genus1_b:1):1,genus2_d:2):2,genus4_i:4);")
        class_data = _genus_class_data(
            ["genus1_a", "genus1_b", "genus1_c", "genus2_d", "genus2_e", "genus2_f", "genus3_g", "genus3_h"]
        ) | _genus_class_data(["genus4_i"], family="family2")

        tree = augment_tree_with_polytomies(tree, class_data, class_data)

        # Genus1 (two tips) attaches at their common ancestor, below the genus1/genus2 divergence.
        assert tree.distance("genus1_c", "genus1_a") == pytest.approx(tree.distance("genus1_a", "genus1_b"))
        assert tree.distance("genus1_c", "genus2_d") == pytest.approx(tree.distance("genus1_b", "genus2_d"))

        # Genus2 (one tip) attaches at the genus1/genus2 divergence.
        assert tree.distance("genus2_e", "genus2_d") == pytest.approx(tree.distance("genus1_b", "genus2_d"))
        assert tree.distance("genus2_e", "genus2_f") == pytest.approx(tree.distance("genus1_b", "genus2_d"))

        # Genus3 (no tip) attaches at its family's common ancestor, below the inter-family divergence.
        assert tree.distance("genus3_g", "genus3_h") == pytest.approx(tree.distance("genus1_a", "genus2_d"))
        assert tree.distance("genus3_g", "genus4_i") == pytest.approx(tree.distance("genus1_a", "genus4_i"))

    @pytest.mark.parametrize("inner, outer", [("genus1_a", "genus1_b"), ("genus1_z", "genus1_b")])
    def test_poly_scattered_genus_uses_all_its_tips(self, inner, outer):
        """
        A genus that is not one clade on the tree takes missing members at the common
        ancestor of all its tips -- whichever of them sorts first by name.
        """
        # genus1's two tips sit either side of the root; `inner` pairs with genus2_d
        tree = _build_tree(f"(({inner}:1,genus2_d:1):3,{outer}:4);")
        class_data = _genus_class_data([inner, outer, "genus1_c", "genus2_d"])

        tree = augment_tree_with_polytomies(tree, class_data, class_data)

        assert tree.distance("genus1_c", inner) == pytest.approx(tree.distance(inner, outer))
        assert tree.distance("genus1_c", outer) == pytest.approx(tree.distance(inner, outer))

    def test_poly_tips_locate_taxa_by_tip_data_not_by_name(self):
        """
        Which taxon a tip locates is its tip_data entry, not its name or its class_data
        entry: class genus1_x stands on a genus2 species' tip, so it counts toward genus2
        and not toward genus1.
        """
        tree = _build_tree("(((genus2_a:1,genus1_x:1):1,genus2_b:2):2,(genus1_a:2,genus1_b:2):2);")
        class_data = _genus_class_data(
            ["genus1_a", "genus1_b", "genus1_c", "genus1_x", "genus2_a", "genus2_b", "genus2_c"]
        )
        tip_data = {cid: dict(class_data[cid]) for cid in tip_names(tree.root)}
        tip_data["genus1_x"]["genus"] = "genus2"

        tree = augment_tree_with_polytomies(tree, class_data, tip_data)

        # genus1 is located by genus1_a/genus1_b alone; by name its ancestor would be the root
        assert tree.distance("genus1_c", "genus1_a") == pytest.approx(tree.distance("genus1_a", "genus1_b"))
        # genus2's ancestor covers the tip standing for one of its species
        assert tree.distance("genus2_c", "genus2_b") == pytest.approx(tree.distance("genus1_x", "genus2_b"))

    def test_poly_tips_without_tip_data_are_not_evidence(self):
        """
        A tip with no tip_data entry (one the Catalogue of Life gives no family) locates
        no taxon: genus1's lone tip splits from the nearest other genus at the
        genus1/genus2 divergence, not at the unlabelled tip beside it.
        """
        tree = _build_tree("(((genus1_a:0,genus9_a:0):2,genus2_d:2):2,genus4_i:4);")
        class_data = _genus_class_data(["genus1_a", "genus1_c", "genus2_d", "genus4_i", "genus9_a"])
        tip_data = {cid: class_data[cid] for cid in ("genus1_a", "genus2_d", "genus4_i")}

        tree = augment_tree_with_polytomies(tree, class_data, tip_data)

        assert tree.distance("genus1_c", "genus1_a") == pytest.approx(tree.distance("genus1_a", "genus2_d"))

    def test_poly_whole_missing_genus_climbs_the_ranks(self):
        """
        A genus with no tip is placed by its tribe, else its subfamily, else its family;
        a class no rank can place joins the root.
        """
        # tips at depth 4: tribe1 {ga_1, gb_1}, tribe2 {gc_1} in subfam1; subfam2 {gd_1, ge_1} with no tribe
        tree = _build_tree("(((ga_1:1,gb_1:1):1,gc_1:2):2,(gd_1:2,ge_1:2):2);")

        def entry(genus, subfamily, tribe, family="family1"):
            return {"family": family, "subfamily": subfamily, "tribe": tribe, "genus": genus}

        tip_data = {
            "ga_1": entry("ga", "subfam1", "tribe1"),
            "gb_1": entry("gb", "subfam1", "tribe1"),
            "gc_1": entry("gc", "subfam1", "tribe2"),
            "gd_1": entry("gd", "subfam2", None),
            "ge_1": entry("ge", "subfam2", None),
        }
        class_data = tip_data | {
            "gv_1": entry("gv", "subfam1", "tribe1"),  # tribe with two tips
            "gw_1": entry("gw", "subfam1", "tribe2"),  # tribe with one tip
            "gx_1": entry("gx", "subfam2", "tribe9"),  # tribe not on the tree -> subfamily
            "gy_1": entry("gy", None, None),           # family only
            "gz_1": entry("gz", None, None, family="family9"),  # nothing on the tree
        }

        ranks = {cid: rank for cid, (rank, _) in find_graft_points(tree, class_data, tip_data).items()}
        tree = augment_tree_with_polytomies(tree, class_data, tip_data)

        assert ranks == {"gv_1": "tribe", "gw_1": "tribe", "gx_1": "subfamily", "gy_1": "family", "gz_1": "root"}
        assert tree.distance("gv_1", "ga_1") == pytest.approx(2.0)  # tribe1's ancestor
        assert tree.distance("gw_1", "gc_1") == pytest.approx(4.0)  # where tribe2 splits from tribe1
        assert tree.distance("gx_1", "gd_1") == pytest.approx(4.0)  # subfam2's ancestor
        assert tree.distance("gy_1", "ga_1") == pytest.approx(8.0)  # family1's ancestor, the root
        assert tree.find_any(name="gz_1") in tree.root.clades
