import numpy as np
import torch
from typing import Dict, List

from utils.utils import load_pickle
from utils.paths import paths


def compute_rank_encs(dataset: str, cids: List[str]) -> List[List[int]]:
    """
    Per-class taxonomy rank-encoding vectors (the `rank_encs` ImageTextDataset builds per example) from the
    dataset's class_data / rank_encs metadata; [K, R] for K class ids.
    """
    class_data = load_pickle(paths["metadata"][dataset] / "class_data.pkl")
    rank_maps = load_pickle(paths["metadata"][dataset] / "rank_encs.pkl")
    return [[rank_map.get(class_data[cid].get(rank_name), -1) for rank_name, rank_map in rank_maps.items()] for cid in cids]

def shuffle_rank_encs(dataset: str, seed: int) -> Dict[str, List[int]]:
    """
    Per class id of the dataset, the taxonomy rank-encoding vector of the class a seed-derived permutation of the
    classes hands it (ht.shuffle on a tax target): scrambles which class sits where in the taxonomy, the set of
    pairwise rank distances preserved. The permutation PhyloVCV's shuffle applies to the phylogeny's tips -- the
    sorted class ids under the same seed -- so with every class a tip, tax and phylo targets scramble alike.
    """
    cids = sorted(load_pickle(paths["metadata"][dataset] / "class_data.pkl"))
    rank_encs = compute_rank_encs(dataset, cids)
    perm = np.random.default_rng(seed).permutation(len(cids))
    return {cid: rank_encs[perm[i]] for i, cid in enumerate(cids)}

def compute_rank_dists(rank_encs_b: List[List[int]]):
    """
    Computes rank distance between every pair of taxonomy-encoding vectors (e.g. same species = 0, same genus = 1, etc.)

    Args:
    - rank_encs_b ------ (B, R) batch of taxonomy-encoding vectors (R = tree depth considered)

    Returns:
    - [Tensor(B, B)] --- Tensor where entry (i, j) represents the rank at which vectors i and j differ
    """
    tax_vecs_b = torch.tensor(rank_encs_b)

    R = tax_vecs_b.size(1)  # number of ranks
    
    # expand dimensions to compare every pair (i, j)
    x1 = tax_vecs_b.unsqueeze(1)  # ----------------- Tensor(B, 1, R)
    x2 = tax_vecs_b.unsqueeze(0)  # ----------------- Tensor(1, B, R)

    # compare each level of the tree between every vector
    eq_mask = (x1 == x2)  # ------------------------- Tensor(B, B, R)

    # invert to find divergence points
    neq_mask = ~eq_mask  # -------------------------- Tensor(B, B, R)
    neq_mask = neq_mask.int()  # convert to int so we can do argmax

    # argmax over levels to find the first divergence, returns the first True along R (first differing level)
    divergence_levels = neq_mask.argmax(dim=2)  # --- Tensor(B, B)

    # argmax is undefined for vectors that completely match, set to R
    all_eq_mask = neq_mask.sum(dim=2) == 0
    divergence_levels[all_eq_mask] = R

    rank_dists = R - divergence_levels

    return rank_dists

def compute_rank_dists_chunked(rank_encs_b, chunk_size=1024):
    """
    Memory-efficient version to compute rank distance in chunks.
    Sacrifices a bit of speed for scalability (e.g. batch size = 32k)
    Can adjust `chunk_size` to trade off speed vs. memory usage ~ memory usage scales as O(chunk_size x B x R) instead of O(B^2 x R)

    This can easily be adapted for parallelization across multiple workers or devices
    Maybe could modify such that computations aren't all duplicated i.e. only need to compute the upper or lower triangle bc rank_dists matrix is symmetric
    """
    tax_vecs_b = torch.tensor(rank_encs_b)

    B, R = tax_vecs_b.shape
    rank_dists = torch.empty((B, B), dtype=torch.int16, device=tax_vecs_b.device)

    for i_start in range(0, B, chunk_size):
        i_end = min(i_start + chunk_size, B)
        chunk_i = tax_vecs_b[i_start:i_end]

        for j_start in range(0, B, chunk_size):
            j_end = min(j_start + chunk_size, B)
            chunk_j = tax_vecs_b[j_start:j_end]

            x1 = chunk_i.unsqueeze(1)
            x2 = chunk_j.unsqueeze(0)

            eq_mask = (x1 == x2)
            neq_mask = ~eq_mask
            neq_mask = neq_mask.int()

            divergence_levels = neq_mask.argmax(dim=2)
            all_eq_mask = neq_mask.sum(dim=2) == 0
            divergence_levels[all_eq_mask] = R

            rank_dists[i_start:i_end, j_start:j_end] = R - divergence_levels

    return rank_dists
