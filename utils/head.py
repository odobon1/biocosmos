import torch


def compute_sim(embs_img, embs_txt, sim_type):
    """
    For batch of image and text embeddings, both of shape (B, D), produces (B, B) similarity matrix

    Whether cosine similarity or geodesic distance is used, outputs are cast to range [-1, 1]
    for application of logit scale and bias.
    """
    cos_sim = embs_img @ embs_txt.T

    if sim_type == "cos":
        sim = cos_sim
    elif sim_type == "geo":
        # fp32: in bf16 the eps bounds round to +/-1.0 (guard no-op), and acos
        # backward at |cos| = 1 is inf
        cos_sim = cos_sim.float()
        eps      = 1e-6
        geo_dist = torch.acos(torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps))  # geodesic distance on range [0, pi]
        sim = 1.0 - 2.0 * (geo_dist / torch.pi)  # reverse + map to [-1, 1]

    return sim

# FOSA helper function
def gen_masks(emb_dim, inflection_points, sharpness=20.0, offset_root=0.0, offset_tips=0.0):
    """Attractive and repulsive masks [R, C, D] for [R, C] pair memberships in [0, 1]."""
    if not offset_root + offset_tips < 1:
        raise ValueError("FOSA offsets must sum to less than 1")
    if not 0 < sharpness < float("inf"):
        raise ValueError("FOSA sharpness must be finite and positive")

    x = torch.linspace(0, 1, emb_dim, device=inflection_points.device, dtype=inflection_points.dtype)
    start = offset_root
    end = 1.0 - offset_tips
    center = start + inflection_points * (end - start)
    x_adjusted = sharpness * (x[None, None, :] - center[..., None]) / (end - start)
    mask_pos = torch.sigmoid(-x_adjusted)
    mask_neg = torch.sigmoid(x_adjusted)
    return mask_pos, mask_neg

def compute_fosa_sims(img, txt, Q, cfg):
    """Return active raw dots, divisors and BCE weights in (++, --[, +-, -+]) order.

    Q positions the masks for each image/text pair. Disabling orth skips the cross
    products entirely. The first two branches keep their original normalization.
    """
    if img.ndim != 2 or txt.ndim != 2 or img.size(1) != txt.size(1):
        raise ValueError("FOSA requires two embedding matrices with the same width")
    if Q.shape != (img.size(0), txt.size(0)):
        raise ValueError("FOSA expects Q of shape [image rows, text rows]")

    # Keep all pairwise products and reductions in at least fp32 under autocast.
    dtype = torch.float64 if torch.float64 in (img.dtype, txt.dtype) else torch.float32
    pos, neg = gen_masks(img.size(1), Q.to(dtype), cfg["sharpness"], cfg["offset-root"], cfg["offset-tips"])
    x, y = img.to(dtype)[:, None, :], txt.to(dtype)[None, :, :]
    orth = cfg["orth"]
    weights = (pos.square(), neg.square())
    products = x * y
    dots = tuple((products * w).sum(-1) for w in weights)
    if orth:
        overlap = pos * neg
        weights += (overlap,)
        cross = (products * overlap).sum(-1)
        # Independent views keep the two incoming gradients distinct for diagnostics.
        dots += (cross.view_as(cross), cross.view_as(cross))

    def branch_factors(values):
        # A single overlap mass or RMS, when present, applies to both cross terms.
        return (*values, values[2]) if orth else values

    sim_type, weighting = cfg["sim-type"], cfg["loss-weighting"]
    eps = 1e-12
    factors = {None: None}
    if sim_type == "mass-scaled" or weighting == "mass":
        factors["mass"] = branch_factors(tuple(w.mean(-1) for w in weights))
    if sim_type == "rms-scaled" or weighting == "rms":
        factors["rms"] = branch_factors(tuple(w.square().mean(-1).sqrt() for w in weights))

    if sim_type == "dot":
        divisors = None
    elif sim_type in ("mass-scaled", "rms-scaled"):
        kind = "mass" if sim_type == "mass-scaled" else "rms"
        divisors = tuple(v.clamp_min(eps) for v in factors[kind])
    elif sim_type in ("cos", "wtd-cos"):
        # ||v||_w = sqrt(sum w_k v_k^2). Floor the squared norm BEFORE sqrt so
        # empty support also has a finite backward. Both cosine modes agree on ++, --.
        def norms(v):
            squared = v.square()
            used = weights[:2] if sim_type == "cos" else weights
            return tuple((w * squared).sum(-1).clamp_min(eps ** 2).sqrt() for w in used)

        nx, ny = norms(x), norms(y)
        divisors = (nx[0] * ny[0], nx[1] * ny[1])
        if orth:
            if sim_type == "cos":
                # The same cross numerator has two different denominators.
                divisors += (nx[0] * ny[1], nx[1] * ny[0])
            else:
                # Both embeddings receive the same geometric-mean mask.
                overlap_norm = nx[2] * ny[2]
                divisors += (overlap_norm, overlap_norm)
    else:
        raise ValueError(f"Unknown fosa.sim-type: {sim_type!r}")

    return dots, divisors, factors[weighting]
