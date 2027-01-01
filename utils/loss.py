import torch
import torch.nn.functional as F
import torch.distributed as dist
import abc
from contextlib import nullcontext
import math

from utils.rank_encs import compute_rank_dists, compute_rank_dists_chunked, compute_rank_encs, shuffle_rank_encs
from utils.phylo import PhyloVCV
from utils.imb import build_wting, compute_cls_imb_wts, _pair_prob_freqs, _compute_wts
from utils.head import compute_fosa_sims, compute_sim
from utils.utils import load_split

import pdb


_phylo_vcv_cache: dict[tuple, PhyloVCV] = {}
_tax_avg_dist_cache: dict[tuple, float] = {}
_tax_shuffle_cache: dict[tuple, dict] = {}
_htarg_params: dict | None = None


def configure_htargs(split: str, train_pt: str, batch_size: int, kernel: str, beta: float,
                     shuffle: bool, seed: int | None) -> None:
    """Set the hierarchical-target (tax / phylo) params for this run; call once at setup before any loss is
    computed."""
    global _htarg_params
    _htarg_params = {
        "split": split,
        "train_pt": train_pt,
        "batch_size": batch_size,
        "kernel": kernel,
        "beta": beta,
        "shuffle": shuffle,
        "seed": seed,
    }

def get_phylo_vcv(dataset: str) -> PhyloVCV:
    key = (dataset, *_htarg_params.values())
    if key not in _phylo_vcv_cache:
        _phylo_vcv_cache[key] = PhyloVCV(dataset=dataset, **_htarg_params)
    return _phylo_vcv_cache[key]

def tax_rank_encs(targ_data_b):
    """
    The batch's taxonomy rank-encoding vectors, [B, R]: each example's own, or under ht.shuffle the one its class
    is handed (utils.rank_encs.shuffle_rank_encs) -- which class sits where in the taxonomy scrambled by a
    seed-derived permutation of the classes, as PhyloVCV scrambles the phylogeny's tips.
    """
    if not _htarg_params["shuffle"]:
        return [td["rank_encs"] for td in targ_data_b]
    key = (targ_data_b[0]["dataset"], _htarg_params["seed"])
    if key not in _tax_shuffle_cache:
        _tax_shuffle_cache[key] = shuffle_rank_encs(*key)
    rank_encs = _tax_shuffle_cache[key]
    return [rank_encs[td["cid"]] for td in targ_data_b]

def tax_dists(rank_dists, kernel):
    """The exp-decay kernels' tree metric on the taxonomy read as a tree of unit-length ranks, where a pair's
    patristic distance is 2 * rank_dist: (laplace) its square root, (ou) the distance itself -- PhyloVCV's
    metrics on the phylogeny."""
    patristic = 2.0 * rank_dists
    return torch.sqrt(patristic) if kernel == "laplace" else patristic

def get_tax_avg_dist(dataset: str) -> float:
    """
    The exp-decay kernels' distance normalizer for tax targets: the pair-probability-frequency-weighted mean
    of the tax tree metric (tax_dists) over the train partition's classes, same-class d = 0 pairs included --
    PhyloVCV._avg_dist on the taxonomy, and like it the unshuffled tree's whatever ht.shuffle says: the shuffle
    scrambles the classes over a kernel it leaves as built. A dataset-level constant, identical across batches
    and DDP ranks.
    """
    split, train_pt, batch_size, kernel = (_htarg_params[k] for k in ("split", "train_pt", "batch_size", "kernel"))
    key = (dataset, split, train_pt, batch_size, kernel)
    if key not in _tax_avg_dist_cache:
        split_obj = load_split(dataset, split)
        counts = torch.tensor(split_obj.class_counts[train_pt], dtype=torch.float64)
        encs = (~torch.isnan(counts)).nonzero(as_tuple=True)[0]  # classes present in the partition
        cids = [split_obj.enc2cid[int(enc)] for enc in encs]
        rank_dists = compute_rank_dists_chunked(compute_rank_encs(dataset, cids))
        dists = tax_dists(rank_dists.double(), kernel)  # [K, K]
        pair_freqs = _pair_prob_freqs(counts, encs, batch_size)
        _tax_avg_dist_cache[key] = float((pair_freqs * dists).sum() / pair_freqs.sum())
    return _tax_avg_dist_cache[key]

def tax_kernel_fn(targ_data_b):
    """
    rank_dists -> tax targets, for a batch's dataset: the hierarchical-target kernel (ht.kernel) on the taxonomy
    read as a tree of unit-length ranks -- R ranks deep, a pair's MRCA at depth R - rank_dist, so the tree's
    Brownian-motion VCV is C_ab = R - rank_dist with C_aa = R, and the patristic distance 2 * rank_dist.
    (bm) C_ab / sqrt(C_aa * C_bb) = 1 - rank_dist / R; (laplace | ou) exp(-beta * d / avg_dist) over tax_dists'
    metric d, avg_dist the dataset's get_tax_avg_dist -- the kernels PhyloVCV builds on the phylogeny.
    """
    kernel = _htarg_params["kernel"]
    if kernel == "bm":
        R = len(targ_data_b[0]["rank_encs"])  # tree depth (max rank_dist)
        return lambda rank_dists: 1 - rank_dists / R
    beta = _htarg_params["beta"]
    avg_dist = get_tax_avg_dist(targ_data_b[0]["dataset"])
    return lambda rank_dists: torch.exp(-beta * tax_dists(rank_dists, kernel) / avg_dist)

def compute_targets(targ_type, batch_size, class_encs_b, targ_data_b, device):
    if targ_type == "sp":
        targs = compute_targs_iw(batch_size)
    elif targ_type == "mp":
        targs = compute_targs_sw(class_encs_b)
    elif targ_type == "tax":
        targs = compute_targs_tax(targ_data_b)
    elif targ_type == "phylo":
        targs = compute_targs_phylo(targ_data_b)
    targs = targs.to(device)  # pt[B, B]

    return targs

def compute_targs_iw(batch_size):
    targs = torch.eye(batch_size)
    return targs

def compute_targs_sw(class_encs_b):
    targs = (class_encs_b.unsqueeze(0) == class_encs_b.unsqueeze(1)).float()
    return targs

def compute_targs_tax(targ_data_b):
    rank_dists = compute_rank_dists(tax_rank_encs(targ_data_b))
    targs = tax_kernel_fn(targ_data_b)(rank_dists)
    return targs

def compute_targs_phylo(targ_data_b):
    dataset = targ_data_b[0]["dataset"]
    targs = get_phylo_vcv(dataset).get_targs_batch(targ_data_b)
    return targs

def targ_specs(lambda_, cfg_loss1, cfg_loss2):
    """
    The live (weight, target cfg) pairs of the target blend Y = (1 - lambda) * Y1 + lambda * Y2 -- cfg_loss1 /
    cfg_loss2 the primary / secondary target params (targ type + InfoNCE tsm). A spec with zero weight
    (loss2 at lambda 0.0, loss1 at lambda 1.0) is dropped outright: its target is never computed.
    """
    return [(w, cfg_targ) for w, cfg_targ in ((1.0 - lambda_, cfg_loss1), (lambda_, cfg_loss2)) if w != 0.0]

def sep_logit_scalars(cfg_loss):
    """
    Whether each loss term runs on its own logit scalars (scale + bias; the model's logit_scale / logit_bias
    for loss1's term, logit_scale2 / logit_bias2 for loss2's): loss.logits.scalars.shared false under a loss blend
    (loss.blend.type loss) of two live targets -- a target blend or a lone target is one loss on one set of
    logits, which leaves nothing to separate. Both pairs follow the one loss.logits block (init, freeze,
    clamp, center, lr-factor).
    """
    return not cfg_loss["logits"]["scalars"]["shared"] and cfg_loss["blend"]["type"] == "loss" and 0.0 < cfg_loss["blend"]["lambda"] < 1.0

def variance_penalty(embs_img, embs_txt, c, eps=1e-8):
    """
    The VICReg-style variance penalty (loss.vicreg.var) of each modality, unweighted:

        L_var = mean_k max(0, c - sqrt(D * V_k + eps))

    over the global batch's full unit-length embeddings pt[B, D], each modality on its own: V_k is dimension k's
    variance over the batch (biased: the mean squared deviation from the batch mean), so sqrt(D * V_k) is its
    standard deviation in units of the isotropic one, 1 / sqrt(D), and c the fraction of that below which the
    dimension is penalized. It reads the embeddings alone -- no sims, logits or targets -- so it goes with any
    criterion and carries no gradient to the logit scalars.

    Returned as pt[2], the image's then the text's, so each tower's can be told apart (the Var. Penalty curve
    panel); what a training loss takes on top of its criterion's is lambda * B * (L_var(img) + L_var(txt)) / 2.

    In float32 whatever the embeddings came in as, as the head runs (VLMWrapper.compute_logits).
    """
    def hinge(embs):
        embs = embs.float()
        std = torch.sqrt(embs.size(1) * embs.var(dim=0, correction=0) + eps)  # pt[D], in units of the isotropic std
        return F.relu(c - std).mean()

    return torch.stack([hinge(embs_img), hinge(embs_txt)])

def decorr_penalty(embs_img, embs_txt, type_decorr, eps=1e-8):
    """
    The VICReg-style decorrelation penalty (loss.vicreg.decorr) of each modality, unweighted -- the off-diagonal
    energy of its dimensions' batch covariance (type_decorr "cov") or correlation ("corr") matrix:

        L_cov  = (1 / D) * sum_{k != l} (D * C_kl)^2
        L_corr = (1 / D) * sum_{k != l} R_kl^2,   R_kl = D * C_kl / sqrt((D * V_k + eps) * (D * V_l + eps))

    over the global batch's full unit-length embeddings pt[B, D], each modality on its own: C is the dimensions'
    (biased) covariance over the batch and V its diagonal, their variances -- both in units of the isotropic
    variance, 1 / D, as the variance penalty reads its standard deviations (variance_penalty). It reads the
    embeddings alone, so it goes with any criterion and carries no gradient to the logit scalars.

    A finite batch leaves off-diagonal covariance behind even where there is none to find: embeddings drawn
    uniformly off the unit sphere land near (D - 1) / B under either type, the reference an observed value reads
    against (the Decorr. Penalty curve panel).

    Returned as pt[2], the image's then the text's; what a training loss takes on top of its criterion's is
    lambda_decorr * B * (L(img) + L(txt)) / 2.

    The off-diagonal sum is taken over the [D, D] matrix itself, its diagonal zeroed -- not as its squared
    Frobenius norm less its squared diagonal (nor off the [B, B] Gram matrix sharing that norm, where B < D): in
    float32 that difference of two near-equal sums loses the off-diagonal terms where they are small beside the
    diagonal, which is what a collapse onto a few dimensions looks like, and can come out negative. In float32
    with autocast off whatever the embeddings came in as.
    """
    def off_diag(embs):
        with torch.autocast(device_type=embs.device.type, enabled=False):
            embs = embs.float()
            B, D = embs.shape
            x = (embs - embs.mean(dim=0)) * math.sqrt(D)  # pt[B, D]: x.T @ x / B is D * C
            if type_decorr == "corr":
                x = x / torch.sqrt(x.square().mean(dim=0) + eps)  # ... and now R
            return (x.T @ x / B).fill_diagonal_(0.0).square().sum() / D

    return torch.stack([off_diag(embs_img), off_diag(embs_txt)])

class Criterion(abc.ABC):
    """
    A loss over the blended target distribution Y = sum_k w_k Y_k -- w = (1 - lambda, lambda) over the primary /
    secondary target specs (targ_specs), each Y_k its target matrix Q_k under the criterion (targ_dists) --
    paired with the class-imbalance weighting it consumes. The weighting dimensionality is a property of
    the loss (`wting_dim`) -- 1D per-class weights for InfoNCE and bifurcated BCE (per-anchor), 2D
    per-class-pair weights for BCE.

    The training loss is a sum of terms (loss_terms) blended by their coefficients (term_coeffs): under
    loss.blend.type targ the one loss against the blended distribution, under loss.blend.type loss each
    spec's own loss L(Y_k) weighted w_k -- one criterion, similarity and weighting config either way. On
    shared logit scalars the loss is affine in the target, so the two coincide (value and gradients) unless
    a target-dependent factor is on: focal, DSMR and targ-mass-neut read the term's own target, and
    loss.unitless rescales each term to unit magnitude. Under separate logit scalars (sep_scalars) each
    term of a loss blend is scored on its own logits -- the one sim matrix under the term's own scale / bias.

    Only the class counts and the normalization scalar are held; batch weights are computed from
    them on the fly, so no n_classes (1D) / n_classes^2 (2D) weight buffer persists for the run.
    """

    wting_dim: int
    bifurcated = False  # True -> consumes the (i2t, t2i) branch logits pair (see BifurcatedBCECriterion)
    lambda_eff = None  # the last training batch's effective lambda (term_coeffs), or None
    dlogscale_correction = None  # this forward's block-res correction to logit_scale's gradient, or None
    block_stats = None  # this forward's block-res batch record (the correction(s) applied, per-term coverage), or None

    def __init__(self, cfg_loss, cfg_loss1, cfg_loss2, dataset, split, train_pt, device, batch_size, *, cfg_fosa):
        self.cfg = cfg_loss
        self.fosa = cfg_fosa
        self.targ_specs = targ_specs(cfg_loss["blend"]["lambda"], cfg_loss1, cfg_loss2)
        self.device = device
        self.batch_size = batch_size
        counts, self.wt_mean = build_wting(cfg_loss["wting"]["cls-imb"], dataset, split, train_pt, self.wting_dim, batch_size)
        self.counts = counts.to(device)

    @staticmethod
    def build(cfg_loss, cfg_loss1, cfg_loss2, dataset, split, train_pt, device, batch_size, *, cfg_fosa):
        crit_cls = {
            "xnce": InfoNCECriterion,
            "bce":     BCECriterion,
            "bif-bce": BifurcatedBCECriterion,
        }[cfg_loss["crit"]]

        return crit_cls(cfg_loss, cfg_loss1, cfg_loss2, dataset, split, train_pt, device, batch_size, cfg_fosa=cfg_fosa)

    def _targets(self, batch_size, class_encs_b, targ_data_b):
        """The live target specs' matrices Q_k, in targ_specs order; pt[B, B] each."""
        return [compute_targets(cfg_targ["targ"], batch_size, class_encs_b, targ_data_b, self.device) for _, cfg_targ in self.targ_specs]

    def targ_memb(self, Qs):
        """The blended target matrix Q = sum_k w_k Q_k from the specs' matrices Qs (_targets): the pair
        memberships in [0, 1] the batch stats read (target histogram, hard-pair margins, positive / negative
        mass masks). The distribution the loss trains against is targ_dist.

        A lone spec is always at full weight (targ_specs drops the zero-weight one), so its blend is the
        matrix itself and the result is returned as-is rather than as a fresh 1.0 * Q -- the copy it skips
        is a full BxB, twice per InfoNCE batch (the membership blend and the float64 distribution blend,
        48 MB between them at B 2048). The result then ALIASES Qs[0], so nothing may write into a blended
        target in place; nothing does (the only in-place ops in the loss path are scalar accumulators, and
        the collectives all reduce freshly built stat buffers, never a target)."""
        if len(Qs) == 1:
            return Qs[0]
        return sum(w * Q for (w, _), Q in zip(self.targ_specs, Qs))

    @property
    def sep_scalars(self):
        """Whether each loss term runs on its own logit scalars (sep_logit_scalars): __call__ then takes
        per-term logits and log-scales."""
        return sep_logit_scalars(self.cfg)

    def _per_term(self, fn, x, n):
        """fn(x) per loss term (or spec), `n` of them: fn over each term's own entry of `x` under separate
        logit scalars (x then holds one entry per term), else fn(x) once, shared by every term."""
        return [fn(x_k) for x_k in x] if self.sep_scalars else [fn(x)] * n

    def targ_dists(self, Qs, logit_scales):
        """Each live spec's target distribution Y_k from its matrix Q_k (_targets), in targ_specs order: for
        the BCE family each pair's own target probability, Q_k itself; InfoNCE row-normalizes / softmaxes
        Q_k under the spec's own tsm, at the spec's log logit scale (`logit_scales`, one per spec)."""
        return Qs

    def targ_dist(self, Qs, logit_scales):
        """The blended target distribution Y = sum_k w_k Y_k over the specs' distributions (targ_dists)."""
        return self.targ_memb(self.targ_dists(Qs, logit_scales))

    def loss_terms(self, Ys, Y):
        """The (weight, target distribution) terms the training loss sums over, from the specs'
        distributions Ys (targ_dists) and their blend Y (targ_dist): the loss against Y alone under
        loss.blend.type targ, each spec's own loss weighted w_k under loss.blend.type loss."""
        if self.cfg["blend"]["type"] == "targ":
            return [(1.0, Y)]
        return [(w, Y_k) for (w, _), Y_k in zip(self.targ_specs, Ys)]

    def term_coeffs(self, ws, losses):
        """The blend coefficients c_k of the terms' weighted losses L_k (loss = sum_k c_k L_k): the term
        weights `ws`, each divided under loss.unitless by its term's detached magnitude, so every term
        enters at unit magnitude (L_k / L_k.detach()) and its weight is its share of the loss reading (a
        lone term reads a constant 1.0). A bifurcated loss reads 2x its gradient scale (un-halved branch
        sum, 1x grads), so its normalizer is L_k / 2 -- the gradient-scale-equivalent value (a lone term
        reads 2.0).

        Records `lambda_eff` for the batch stats (the lambda_eff learning-curve strip): under loss.unitless
        over a loss blend's two terms, loss2's term's share of the blend coefficients, c_2 / (c_1 + c_2) =
        lambda L_1 / (lambda L_1 + (1 - lambda) L_2) -- with target-independent weights on shared logit
        scalars the lambda of the target blend the gradient follows; None otherwise (a lone term, or the
        static weights)."""
        if not self.cfg["unitless"]:
            self.lambda_eff = None
            return ws
        coeffs = [w / (L.detach() / (2.0 if self.bifurcated else 1.0)).clamp_min(1e-12) for w, L in zip(ws, losses)]
        self.lambda_eff = coeffs[1] / (coeffs[0] + coeffs[1]) if len(coeffs) > 1 else None
        return coeffs

    def _cls_imb_wts(self, class_encs_b):
        return compute_cls_imb_wts(self.cfg["wting"]["cls-imb"], self.counts, class_encs_b, self.wting_dim, self.wt_mean, self.batch_size)

    def _focal_2d(self, Z, Y):
        if "focal-gamma" not in self.cfg["wting"]:
            return torch.ones_like(Y)
        gamma = self.cfg["wting"]["focal-gamma"]
        return torch.abs(Y - self._preds(Z)).clamp_min(1e-12).pow(gamma)

    @abc.abstractmethod
    def _preds(self, Z):
        """Logits -> prediction probabilities under this criterion's link (for focal weighting)."""
        raise NotImplementedError

    @abc.abstractmethod
    def __call__(self, logits, class_encs_b, targ_data_b, train, logit_scale, sim):
        """
        Computes loss for a batch given logits and target data. `logits` is the full-batch logit
        matrix pt[B, B]; for a bifurcated criterion, the (i2t, t2i) branch pair, both
        [img-row, txt-col]. `logit_scale` is the learnable log logit scale param (model.logit_scale),
        raw (pre-clamp). Under separate logit scalars (sep_scalars) both are per loss term: a list of the
        terms' logits and of their log-scale params, in targ_specs order.

        `sim` is the batch's similarity matrix pt[B, B] the logits were scaled from (branch values are
        identical, so the first branch carries it), read only by an InfoNCE loss blocking residuals --
        the one quantity the logits cannot stand in for. It is what the log-scale parameter's own
        gradient contracts against (compute_logits' sim_scaled = sim * logit_scale.exp() has local
        derivative sim), so it is handed over as is rather than recovered as logits / alpha: that is a
        round trip through the logits' exponent, exact in exact arithmetic and lossy in any other (an
        offset on the logits, were one ever present, is what makes it catastrophic -- see
        infonce_block_resid). Like logit_scale, the BCE-family criteria take it and never read it.

        Returns:
        - loss ------- Weighted scalar loss (== loss_raw when not training)
        - loss_raw --- Unweighted scalar loss: the terms' raw losses under their weights (the blended
                       target's raw loss on shared logits, the loss being affine in the target)
        - targs ------ Blended target matrix Q (targ_memb); pt[B, B]
        - y ---------- Target distribution Y trained against (targ_dist; a training InfoNCE loss returns
                       the distribution its blended gradient follows -- see InfoNCECriterion); pt[B, B].
                       float64 under InfoNCE (the batch stats are its only consumer and its tsm is
                       solved there -- see InfoNCECriterion._tsm), the loss's own dtype otherwise
        """
        raise NotImplementedError

# The scale through which residuals are supported: a conservative cutoff, NOT the underflow point --
# tests.unit.infonce_reference states the same bound, and a test holds the two equal. It keeps the floor r c >= r / B
# a normal float64 up to B = 2^20; r = exp(-2 alpha) itself only denormalizes at alpha ~354 and underflows at ~372
# (at 345 it is 2e-300, still normal), and a residual computed past the cutoff may be a fine number or may carry
# few significant bits. Past it corrections are SKIPPED as unsupported, closed forms and active sets alike
# (infonce_train_resid): a policy, so the coverage never counts as applied a residual the arithmetic is not
# trusted to have resolved.
ALPHA_SUPPORTED_MAX = 340.0

def infonce_hard_resid(Q, alpha):
    """
    The residual p* - y of a HARD BINARY target row, in closed form: pt[B, B] from the 0/1 memberships
    Q (a row's K positives at y = 1/K, its M = B - K negatives at exactly 0) at logit scale `alpha`.

    Such a target sits outside the reachable set at every finite alpha -- a finite-logit softmax puts
    strictly positive mass on every entry -- so p* is the two-level distribution the ideal geometry
    s* = 2q - 1 realizes, and with r = exp(-2 alpha) (UniCL_Residual_Gradient_Bounded_Cosine.ipynb)

        p*_+ = 1 / (K + M r),   p*_- = r / (K + M r)
        p*_+ - y_+ = -(M / K) lam,   p*_- - y_- = lam,   lam = r / (K + M r).

    Taken this way rather than by subtracting Y from infonce_p_opt's solve, which loses the positives'
    half: it sits a factor exp(-2 alpha) under p*_+ itself, so past alpha ~ 17 the subtraction returns
    the bisection's own float64 noise in p* there rather than the residual (~1e-15 against a true
    ~1e-22 at alpha 25, and floored at that noise rather than decaying), and from alpha ~ 19 the
    difference is under an ulp of 1/K outright, while the negatives' half, whose y is exactly 0, comes
    through clean to alpha ~ 370. The two halves are the same order and pull opposite ways -- their sum
    is what pushes alpha up while positives outrank negatives -- so a subtracted residual is not merely
    a coarser one; its sign is not even reliable.

    Shared by the loss-path correction (infonce_train_resid) and the batch stats' residual strips
    (infonce_resid), which must report the quantity the correction removes where it is applied.
    """
    Q = Q.double()
    K = Q.sum(dim=1, keepdim=True)  # positives per anchor row; pt[B, 1]
    M = Q.size(1) - K               # ... and negatives
    r = torch.exp(-2.0 * torch.as_tensor(alpha, dtype=torch.float64, device=Q.device))
    lam = r / (K + M * r)
    return torch.where(Q > 0, -(M / K) * lam, lam)

def infonce_hard_kl_ir(Q, alpha):
    """
    D_KL(y || p*) per anchor row for a hard binary target (infonce_hard_resid's p*), pt[B]: only the
    positives carry target mass, so it collapses to

        sum_j y_j log(y_j / p*_j) = log((K + M r) / K) = log1p(M r / K),   r = exp(-2 alpha)

    -- the kl_ir strip's irreducible divergence. In log1p form because the subtraction it replaces,
    -H(y) - sum_j y_j log p*_j, differences two nearly equal quantities and floors on the same float64
    noise the residual does (~1e-15 from alpha ~ 17, against a true ~1e-21 at alpha 25).
    """
    Q = Q.double()
    K = Q.sum(dim=1)
    M = Q.size(1) - K
    r = torch.exp(-2.0 * torch.as_tensor(alpha, dtype=torch.float64, device=Q.device))
    return torch.log1p(M * r / K)

def tsm_target_scale(cfg_tsm, alpha):
    """
    The scale the target simplex mapping puts on the memberships Q before its row softmax
    (InfoNCECriterion._tsm's constants): 2 alpha under sm-scale pinned, alpha under pinned1, 4 alpha under
    pinned4, c itself under a fixed c -- and inf under the linear tsm, whose zeros sit at minus infinity in the
    log. For a two-level row of binary memberships it is the log ratio of the positive level to the negative
    one, and for any Q in [0, 1] (every target type's) a row's log range is at most this, so a mapping at or
    under the band 2 alpha keeps every row of every target inside it (infonce_train_resid). `alpha` post-clamp,
    as _tsm and the logits take it.
    """
    if cfg_tsm["type"] == "linear":
        return math.inf
    scale_Q = cfg_tsm["sm-scale"]
    if scale_Q in ("pinned", "pinned1", "pinned4"):
        return {"pinned": 2.0, "pinned1": 1.0, "pinned4": 4.0}[scale_Q] * alpha
    return scale_Q

def infonce_train_resid(Y, alpha, s, binary, inside):
    """
    The residual p* - y the training correction (infonce_block_resid) may use, per row of one term's target
    distribution Y at logit scale `alpha` -- RELIABILITY-GATED: a row's residual is used only where it is
    resolved (a closed form, or the projection's checked active sets), and a row whose residual is not is
    SKIPPED, its correction zero and its ordinary, unblocked gradient untouched. Read off Y, the
    distribution the term scores against, never off
    the memberships Q (infonce_resid on why) -- plus what the term's spec says about how Y was made: `s` the
    tsm's target scale (tsm_target_scale: the log ratio of a two-level row's levels, inf under the linear tsm;
    None where the term is a blend of two specs and says nothing), `binary` whether the spec's memberships are
    binary (targ sp / mp), and `inside` whether the mapping keeps every row inside the band by construction
    (a softmax tsm at s <= 2 alpha: sm-scale pinned, pinned1, a fixed c <= 2 alpha; Q in [0, 1] for every target).

    Per row, in this order:
    - inside: every row is feasible, exactly -- the boundary included (pinned: s = 2 alpha), where the stored
      floats' rounding would otherwise leave it ambiguous. Nothing is computed.
    - a TWO-LEVEL row -- every entry EXACTLY the row's max or EXACTLY its min (a uniform row is not one) -- with
      K entries at the top level and M = B - K at the bottom has its projection in closed form: with r =
      exp(-2 alpha) and t the bottom-to-top ratio exp(-s), p* puts the top level at the band's cap and the
      bottom at its floor (1 / (K + M r) and r / (K + M r)), so

          R_top = -M (r - t) / D,   R_bottom = K (r - t) / D,   D = (K + M r) (K + M t),

      r - t taken as -r expm1(2 alpha - s) so that a t close to r loses nothing to cancellation. t = 0 is the
      hard binary row (infonce_hard_resid, kept for those rows so the hard-target path reads exactly as
      before), and no spec is needed to know a stored zero is a zero. A soft bottom level (t > 0) takes the
      spec's t only where the spec makes the row two-level BY CONSTRUCTION, binary memberships under a softmax
      tsm: a graded target's row that happens to hold two levels has a ratio of its own, and goes below.
    - a row whose log range max_j log y_j - min_j log y_j is within the band, by that direct criterion on its
      stored floats (on the boundary included: its residual is zero to rounding): feasible, nothing to apply.
    - every other row -- a graded row outside the band (the linear tsm on tax / phylo, pinned4 on them, a
      target blend's rows): the projection's active-set closed form (infonce_active_set_resid), resolved
      where its sets pass their optimality conditions and its residual its sign and magnitude checks --
      numerically checked, not certified: to relative precision where the row is well past the band, and to
      about an ulp of its entries where it is barely past it, there the residual being itself ulp-sized. A
      row it does not resolve is SKIPPED.

    Past ALPHA_SUPPORTED_MAX, a conservative cutoff and not the underflow point (its comment), corrections are
    skipped as unsupported: rows past the band read skipped there, closed forms included. The batch's
    coverage (infonce_block_resid) reports the three outcomes.

    - Y ------- [B, B] the term's target distribution, float64 with rows summing to 1 (Criterion.targ_dists)
    - alpha --- the logit scale alpha = exp(logit_scale) the logits carry (post-clamp)
    - s ------- the term's tsm target scale at that alpha (tsm_target_scale), or None
    - binary -- whether the term's memberships are binary by spec (loss1 / loss2 targ in {sp, mp})
    - inside -- whether the term's tsm keeps every row inside the band (bool)

    Returns (R, applied, feasible, skipped): R float64 in Y's shape, exactly zero on every row not applied
    (selected by torch.where, never by a multiply, so a non-finite value cannot leak through a zero mask), and
    the three per-row masks, exactly one of them true per row.
    """
    Y = Y.detach().double()
    alpha = torch.as_tensor(alpha, dtype=torch.float64, device=Y.device)
    B = Y.size(1)
    y_max, y_min = Y.amax(dim=1), Y.amin(dim=1)
    top = Y == y_max[:, None]
    two_level = (top | (Y == y_min[:, None])).all(dim=1) & (y_max > y_min)
    hard = two_level & (y_min == 0)
    band = 2 * alpha
    R = infonce_hard_resid(Y > 0, alpha)  # exact on the hard rows; the other rows are never read from it
    closed = hard
    if s is not None and not inside:
        s = torch.as_tensor(s, dtype=torch.float64, device=Y.device)
        soft = two_level & (y_min > 0) & binary
        K = top.sum(dim=1).double()
        M = B - K
        r, t = torch.exp(-band), torch.exp(-s)
        d = -r * torch.expm1(band - s)  # r - t
        D = (K + M * r) * (K + M * t)
        R = torch.where(soft[:, None], torch.where(top, (-M * d / D)[:, None], (K * d / D)[:, None]), R)
        closed = closed | soft
    if inside:
        feasible = torch.ones_like(hard)
    else:
        log_Y = Y.log()
        feasible = (log_Y.amax(dim=1) - log_Y.amin(dim=1)) <= band  # inf where the row holds a zero
    feasible = feasible & ~closed
    if not binary and not inside:  # the rows the spec leaves to the active sets exist only here
        R_set, resolved = infonce_active_set_resid(Y, alpha)
        take = ~(closed | feasible) & resolved
        R = torch.where(take[:, None], R_set, R)
        closed = closed | take
    applied = closed & torch.isfinite(R).all(dim=1) & (alpha <= ALPHA_SUPPORTED_MAX)  # past it, nothing resolves
    R = torch.where(applied[:, None], R, torch.zeros_like(R))
    feasible = feasible & ~applied
    return R, applied, feasible, ~(applied | feasible)

def infonce_block_resid(Y, sim, logit_scale, clamp, full, coeff, spec=None, type_res="res"):
    """
    The zero-valued loss term that blocks the residual part of one InfoNCE term's gradient
    (loss.xnce.block-res) -- the logit scale's alone (alpha-*), or the whole model's: the scale's and,
    through the similarities, the towers' (full-*) -- leaving its structural part to flow alone, on the
    anchor rows whose residual is reliably known (infonce_train_resid) and nowhere else; the whole
    residual, or one of its two parts along s* (*-res, *-ires, *-ures: `type_res`).

    Per pair and anchor direction the term's gradient at the logits z = alpha * s splits as

        dL/dz = (p - y) / B = (p - p*) / B + (p* - y) / B,

    p* = infonce_p_opt(Y, alpha) the closest distribution a row softmax can realize under bounded-cosine
    logits: the structural part is what the model could still remove at this alpha, the residual (its
    ures + ires halves alike) what no similarity geometry can. Everything downstream of the logits reads
    that split through its own Jacobian -- the scale's gradient (infonce_scale_grad_sums) as

        dL/dscale = (p - y) s = (p - p*) s + (p* - y) s,

    the similarities' as dL/ds = alpha (p - y) / B. Blocked, a target the logits cannot reach stops
    pushing on the scale by being unreachable (alpha), or on the model at all (full): its towers then
    receive the gradient the loss would send them against p* in place of y, the reachable optimum,
    while the loss reading keeps scoring y.

    The residual's scale gradient splits once more along s* = infonce_s_opt(p*, alpha), the geometry
    realizing p* (the dscale strips' ures / ires):

        (p* - y) s = (p* - y)(s - s*) + (p* - y) s*    (ures + ires),

    the structural-residual interaction, carried by the model's geometry standing off the optimal one and
    vanishing as s approaches s*, and the irreducible residual, what the optimal geometry itself still
    pushes on alpha. type_res blocks both (res), the irreducible part alone (ires) or the interaction alone
    (ures). The similarities' residual gradient alpha (p* - y) / B belongs to the interaction: the
    irreducible divergence E_ir = D_KL(y || p*) does not depend on the similarities, and its scale gradient
    is the ires strip itself (by the envelope theorem over the minimizer s*; on a hard row both read
    -2 M lam), so the three variants are the gradients of the potentials alpha <R, s> / B, alpha <R, s*> / B
    and alpha <R, s - s*> / B with R and s* held fixed -- and under full the towers' residual is blocked
    under res and ures, never under ires, where full would coincide with alpha (so there is no full-ires
    value). s* is taken off the residual
    the correction uses, p* = y + R on the applied rows (the closed forms', the active sets'), so the
    blocked quantity is the strip the correction removes where it is applied; the diagnostics' strips
    read infonce_s_opt off the solve's p* on the rows this one leaves to the subtraction, as their R does.

    The residual is infonce_train_resid's: resolved on every row it
    is applied to (a two-level row's closed form, exact; the projection's checked active sets', to relative
    precision well past the band and to rounding at it), zero on feasible
    rows, and zero on SKIPPED rows -- those left unresolved -- which keep their ordinary, unblocked gradient. Rows are selected per anchor
    BEFORE the two directions fold, so a skipped anchor i drops only its own contributions (R_i. against
    sim_i. and sim_.i, and its half of every cell (i, j)) and never the correction anchor j contributes to
    the same cell.

    The term carries the term's loss coefficient `coeff` itself (under loss.unitless up to 1e12): residual,
    contraction and coefficient are multiplied in float64 and cast once, to the parameter's dtype, at the
    end -- a tiny residual is never cast down before it meets a large coefficient.

    Both anchor directions score Y's rows (as InfoNCECriterion does) with the one residual R, so their
    per-anchor residual sums fold into one contraction against sim + sim.T for the scale, and into
    R + R.T against sim for the similarities.

    - Y ------------ [B, B] the term's target distribution (Criterion.targ_dists), float64 with rows summing to 1
    - sim ---------- [B, B] the batch's similarity matrix, the quantity the log-scale parameter's own
                     gradient contracts against (compute_logits scales the logits from it, so its local
                     derivative there IS sim). Taken directly rather than recovered from the logits as
                     Z / alpha, a round trip that is only exact in exact arithmetic: any offset on the
                     logits cancels in the contraction algebraically (the residual rows sum to zero) but
                     not numerically -- in bf16 a -12.9 one carries alpha * sim to an exponent that drops
                     the pairs' differences below an ulp, the recovered matrix comes back constant and
                     the correction silently zero. InfoNCE's logits carry no bias and come off a float32
                     head (models.py), so the live path no longer builds such logits; the correction
                     does not depend on that staying true. Read detached for the scale's part, so under
                     alpha the term never touches the embeddings' dL/dsim; under full the similarities'
                     part reads it live, that being the path the residual leaves the towers by
    - logit_scale -- the term's raw log logit-scale parameter (model.logit_scale)
    - clamp -------- logits.scalars.scale.clamp, so the term takes compute_logits' clamp-then-exp path and is
                     held at zero with the parameter once the cap holds
    - full --------- block the residual from the similarities' gradient too (full-*), not the scale's
                     alone (alpha-*); nothing to block there under type_res ires
    - coeff -------- the term's detached loss coefficient c_k (Criterion.term_coeffs): its blend weight, or
                     under loss.unitless that weight over its detached loss; applied here, once, and not by
                     the caller
    - spec --------- the term's target spec (loss1 / loss2: targ + xnce.tsm), from which
                     infonce_train_resid takes the tsm's target scale, whether the memberships are binary
                     and whether the mapping keeps every row inside the band (a fixed sm-scale c decides
                     that against alpha's value: one device sync, that configuration alone); None for a
                     term that blends two specs (loss.blend.type targ), which says nothing about its rows
    - type_res ----- which part of the residual is blocked (loss.xnce.block-res' second half): res (the whole),
                     ires (the irreducible part, (p* - y) s*) or ures (the interaction, (p* - y)(s - s*))

    Returns (term, correction, coverage, bound):
    - term -------- a scalar of value exactly 0 whose gradient is minus the (type_res) residual part of the
                    term's d(loss)/d(log logit scale) -- and, under full, of its d(loss)/d(sim) -- over the
                    applied rows, times coeff; added to the loss it leaves the loss reading untouched
    - correction -- the gradient `term` ADDS to the raw log-scale parameter, detached: signed as a delta,
                    so grad_after = grad_before + correction, and it is MINUS the blocked residual (a
                    residual pushing alpha up is negative, its correction positive); skipped rows add zero.
                    It is the correction the parameter actually receives, not the analytic one it would:
                    taken through the same clamp-then-exp Jacobian d(alpha)/d(log alpha_raw) the term itself
                    backpropagates through (by autograd off a detached copy, as infonce_batch_stats takes
                    it, so exactly at the cap it follows the running torch's clamp backward) -- zero once
                    the clamp holds -- and zero outright where the parameter takes no gradient
                    (logits.scalars.scale.freeze). Reported as the dlogscale_correction strip, the one exact reading
                    of the intervention: under a loss blend the dscale family's struct entry is the BLENDED
                    target's structural part, and p* is not linear in the target (see infonce_batch_stats)
    - coverage ---- [3] float64, the batch's anchor-row fractions [applied, feasible, skipped]
                    (infonce_train_resid): a batch with a non-zero third entry was only partly blocked
    - bound ------- [2] float64, magnitude bounds, recorded beside the correction and nothing more (not
                    an accuracy certificate, not a skip threshold): U = 2 (B - 1) r / (1 + (B - 1) r),
                    r = exp(-2 alpha), which bounds every infeasible row's |p* - y|_1 (the one-hot row
                    attains it: with F floor and C >= 1 cap entries, mass balance gives
                    lam <= 1 / (|F| + e^{2 alpha}) and |R|_1 = 2 sum_F R_j <= 2 |F| lam), and the
                    correction's bound after the coefficient and the reduction, |coeff| d(alpha)/d(log
                    alpha_raw) t U, since |0.5 mean_i sum_j R_ij T_ij| <= t U with |T_ij| <= 2 t: t = 1
                    under res / ires (each direction's |s|, |s*| <= 1), t = 2 under ures (|s - s*| <= 2)
    """
    alpha = (logit_scale.clamp(max=math.log(100)) if clamp else logit_scale).exp()
    alpha64 = alpha.detach().double()
    R, applied, feasible, skipped = _block_resid_rows(Y, alpha64, spec)
    coeff = torch.as_tensor(coeff, dtype=torch.float64, device=R.device).detach()
    S = sim.detach().double()
    S_opt = _block_resid_s_opt(Y, R, applied, alpha64) if type_res != "res" else None
    T = _resid_contract(S, S_opt, type_res) + _resid_contract(S.T, S_opt, type_res)  # both anchor directions contracted at once
    resid = coeff * 0.5 * (R * T).sum(dim=1).mean()  # float64 through the coefficient
    resid = resid.to(alpha.dtype)  # the one cast, of the finished product
    correction, bound = _block_resid_record(logit_scale, clamp, alpha, resid, coeff, Y.size(1), type_res)
    term = -(alpha - alpha.detach()) * resid
    if full and type_res != "ires":
        # the residual's part of dL/dsim: per pair alpha (p* - y) / B, the two anchor directions folded
        # (R_ij scores z_ij, R_ji scores z_ji, and both are alpha * s_ij) AFTER the per-anchor selection,
        # so cell (i, j) keeps anchor j's half where anchor i is skipped. Off the live sim, so the gradient
        # reaches the towers; alpha detached, the scale's own part being the term above. The interaction's
        # alone (docstring): nothing under ires
        G = coeff * 0.5 * alpha64 * (R + R.T) / Y.size(0)
        term = term - ((sim - sim.detach()) * G).sum().to(term.dtype)
    coverage = torch.stack([applied, feasible, skipped]).double().mean(dim=1)
    return term, correction, coverage, bound

def _block_resid_s_opt(Y, R, applied, alpha64):
    """
    The geometry s* realizing the reachable optimum p* = Y + R of a term's APPLIED rows (infonce_s_opt, off the
    residual the correction uses rather than the solve's p*), and exactly zero on every other row (their p* is
    replaced by a constant row, whose recentered log is zero -- so no log of a target's zero is ever taken, and
    the rows the correction skips contract to nothing by selection, as their R already does). `Y`, `R`, `applied`
    as infonce_train_resid returns them for a term's target distribution or a row tile of it ([R, B], float64),
    `alpha64` the term's post-clamp logit scale, detached float64. What type_res ires / ures contract the
    residual against (_resid_contract); shared by the full-batch term (infonce_block_resid) and the tiled one
    (chunked_infonce_loss_backward).
    """
    P_opt = torch.where(applied[:, None], Y + R, torch.ones_like(Y))
    return infonce_s_opt(P_opt, alpha64)

def _resid_contract(S, S_opt, type_res):
    """
    What one anchor direction's residual rows are contracted against for the scale's part of the correction
    (loss.xnce.block-res' second half, `type_res`): the direction's own sims (res: the whole residual strip (p* - y) s), the
    optimal geometry (ires: (p* - y) s*) or the model's geometry standing off it (ures: (p* - y)(s - s*)). `S` the
    direction's detached float64 sims ([R, B]: sim's rows for image anchors, sim.T's for text anchors), `S_opt`
    _block_resid_s_opt's for the same anchor rows (one geometry for both directions, as p* is), None under res.
    """
    if type_res == "res":
        return S
    return S_opt if type_res == "ires" else S - S_opt

def _block_resid_rows(Y, alpha64, spec):
    """
    infonce_train_resid over the rows of one term's target distribution `Y` ([R, B], float64; the full matrix or
    a row tile of it) under what the term's `spec` says of them (infonce_block_resid's): the tsm's target scale,
    whether the memberships are binary and whether the mapping keeps every row inside the band (a fixed
    sm-scale c decides that against alpha's value: one device sync, that configuration alone). `alpha64` the
    term's post-clamp logit scale, detached float64. Shared by the full-batch term (infonce_block_resid) and the
    tiled one (chunked_infonce_loss_backward).
    """
    if spec is None:
        s, binary, inside = None, False, False
    else:
        tsm = spec["xnce"]["tsm"]
        s, binary = tsm_target_scale(tsm, alpha64), spec["targ"] in ("sp", "mp")
        if tsm["type"] == "linear" or tsm["sm-scale"] == "pinned4":
            inside = False
        elif tsm["sm-scale"] in ("pinned", "pinned1"):
            inside = True  # s = 2 alpha / alpha: inside by construction, whatever alpha is
        else:
            inside = bool(s <= 2 * alpha64)  # a fixed c: inside iff c <= 2 alpha
    return infonce_train_resid(Y, alpha64, s, binary, inside)

def _block_resid_record(logit_scale, clamp, alpha, resid, coeff, B, type_res):
    """
    infonce_block_resid's (correction, bound) for one term, from its finished contraction `resid` (the
    coefficient applied, cast to the parameter's dtype): the delta the term adds to the raw log-scale
    parameter's gradient, through the clamp-then-exp Jacobian d(alpha)/d(log alpha_raw) -- zero where the
    parameter takes no gradient -- and the magnitude bounds [U, the correction's]. `alpha` the term's post-clamp
    scale, `coeff` its float64 coefficient, `B` the batch size (a target row's length), `type_res` what the
    residual was contracted against (the correction's bound doubles under ures: |s - s*| <= 2 where |s|, |s*| <= 1).
    Shared by the full-batch term and the tiled one (chunked_infonce_loss_backward), whose contraction is summed
    over tiles.
    """
    if logit_scale.requires_grad:
        log_alpha = logit_scale.detach().requires_grad_(True)
        (dscale_dlog,) = torch.autograd.grad((log_alpha.clamp(max=math.log(100)) if clamp else log_alpha).exp(), log_alpha)
        correction = -dscale_dlog * resid
    else:
        dscale_dlog = torch.zeros_like(alpha)
        correction = torch.zeros_like(resid)
    alpha64 = alpha.detach().double()
    n_minus = B - 1
    U = 2 * n_minus * torch.exp(-2 * alpha64) / (1 + n_minus * torch.exp(-2 * alpha64))
    t = 2.0 if type_res == "ures" else 1.0
    bound = torch.stack([U, coeff.abs() * dscale_dlog.detach().double().abs() * t * U])
    return correction, bound

class InfoNCECriterion(Criterion):
    """
    InfoNCE weighted by 1D per-class weights, applied to per-example cross-entropy terms.

    Note: may need to be adjusted for multiple GPUs (wrt reduction)
    """

    wting_dim = 1

    def _preds(self, Z):
        return F.softmax(Z, dim=1)

    def _tsm(self, Q, cfg_tsm, logit_scale):
        """One target spec's simplex mapping: its Q row-normalized (linear) or row-softmaxed (softmax).

        Solved and returned in float64. The softmax's negatives reach exp(-2 alpha), which flushes to
        exact zero in float32 from alpha ~ 50.6 -- past the base-model scales the run starts from
        (clip-vitb16 ~100, siglip-vitb16 ~117) under sm-scale pinned. That costs the loss nothing (a
        flushed entry contributes ~1e-86 to its CE) but it destroys the row-wise target-implied scale
        bound the batch stats read off Y: scale_req = 0.5 * log(max Y / min Y) goes to infinity where
        the true bound is alpha * (max_j Q_ij - min_j Q_ij), at most alpha itself -- pinned means the
        target is always exactly reachable at the current scale, which is the line worth seeing. The
        row sums land on 1 to ~1e-16 here rather than the ~1e-8 float32 manages, which is what
        infonce_p_opt's reachable-set solve needs (see infonce_batch_stats). __call__ takes float32
        copies for the loss and hands these on for the stats. `logit_scale` is left in its own dtype
        so alpha is bit-identical to the one infonce_batch_stats derives from the same parameter.
        """
        Q = Q.double()
        Q_mass = Q.sum(dim=1)

        if cfg_tsm["type"] == "linear":
            Y = Q / Q_mass[:, None]  # pt[B, B]; for MP + HCon (note: symmetrical for MP, non-symmetrical for HCon)
        elif cfg_tsm["type"] == "softmax":
            scale_Q = cfg_tsm["sm-scale"]
            if scale_Q in ("pinned", "pinned1", "pinned4"):
                logit_scale = logit_scale.detach()
                if self.cfg["logits"]["scalars"]["scale"]["clamp"]:
                    logit_scale = logit_scale.clamp(max=math.log(100))
                if scale_Q == "pinned":
                    Y = F.softmax(2 * Q * torch.exp(logit_scale), dim=1)  # pt[B, B]; for HCon (note: symmetrical for MP, non-symmetrical for HCon)
                elif scale_Q == "pinned1":
                    Y = F.softmax(Q * torch.exp(logit_scale), dim=1)  # pt[B, B]; for HCon (note: symmetrical for MP, non-symmetrical for HCon)
                elif scale_Q == "pinned4":
                    Y = F.softmax(4 * Q * torch.exp(logit_scale), dim=1)  # pt[B, B]; for HCon (note: symmetrical for MP, non-symmetrical for HCon)
            else:
                Y = F.softmax(Q * scale_Q, dim=1)  # pt[B, B]; for MP + HCon (note: symmetrical for MP, non-symmetrical for HCon)
        return Y

    def targ_dists(self, Qs, logit_scales):
        return [self._tsm(Q, cfg_targ["xnce"]["tsm"], logit_scale) for (_, cfg_targ), Q, logit_scale in zip(self.targ_specs, Qs, logit_scales)]

    def _set_block_stats(self, corrections, coverages, bounds):
        """
        The batch's record of loss.xnce.block-res' intervention (block_stats;
        TrainPipeline._record_train_batch reads it whether or not the sim-targ-stats diagnostics are on), from
        the terms' (correction, coverage, bound) as infonce_block_resid returns them: the delta it made to each
        logit-scale parameter's gradient (grad_after = grad_before + it) -- every term's on logit_scale under
        shared scalars, the primary term's on logit_scale and the second's on logit_scale2 under separate ones --
        and each term's coverage, the anchor-row fractions [applied, feasible, skipped], and its magnitude bounds
        [U, the correction's]. Shared by the full-batch path (__call__) and the tiled one
        (chunked_infonce_loss_backward).
        """
        corrections = [g.double() for g in corrections]
        self.dlogscale_correction = corrections[0] if self.sep_scalars else sum(corrections)
        scalars = [self.dlogscale_correction] + (corrections[1:] if self.sep_scalars else [])
        packed = torch.cat([torch.stack(scalars), *coverages, *bounds]).tolist()  # one device sync
        n_s, n_b = len(scalars), len(coverages)
        self.block_stats = {
            "dlogscale_correction": packed[0],
            "block_coverage": [packed[n_s + 3 * k:n_s + 3 * k + 3] for k in range(n_b)],
            "block_bound": [packed[n_s + 3 * n_b + 2 * k:n_s + 3 * n_b + 2 * k + 2] for k in range(n_b)],
        }
        if self.sep_scalars:
            self.block_stats["dlogscale_correction2"] = packed[1]

    def __call__(self, logits, class_encs_b, targ_data_b, train, logit_scale, sim):
        B = class_encs_b.size(0)
        self.dlogscale_correction = None  # per forward: an eval call must not report the last training batch's
        self.block_stats = None

        Qs = self._targets(B, class_encs_b, targ_data_b)
        Q = self.targ_memb(Qs)  # pt[B, B]
        # the tsm runs in float64 (see _tsm): the batch stats read those, the loss takes float32 copies of
        # just the targets its terms actually score against
        Ys64 = self.targ_dists(Qs, self._per_term(lambda t: t, logit_scale, len(Qs)))  # pt[B, B] per live spec
        Y64 = self.targ_memb(Ys64)  # pt[B, B]
        terms64 = self.loss_terms(Ys64, Y64)
        terms = [(w, Y_k.float()) for w, Y_k in terms64]
        Zs = self._per_term(lambda Z: Z, logits, len(terms))  # pt[B, B] per term
        log_ps = self._per_term(lambda Z: (F.log_softmax(Z, dim=1), F.log_softmax(Z.T, dim=1)), logits, len(terms))
        losses_raw = [(-Y_k * log_p_i2t, -Y_k * log_p_t2i) for (_, Y_k), (log_p_i2t, log_p_t2i) in zip(terms, log_ps)]  # pt[B, B] pairs

        # per-anchor CE (row sum) averaged over anchors -- CLIP's /B, the scale the weighted loss carries
        loss_raw = sum(
            w * 0.5 * (loss_i2t_raw.sum(dim=1).mean() + loss_t2i_raw.sum(dim=1).mean())
            for (w, _), (loss_i2t_raw, loss_t2i_raw) in zip(terms, losses_raw)
        )

        if self.sep_scalars:
            # no one distribution is trained against across two sets of logits: the batch stats read the
            # primary term's, with its logits and scale (VLMWrapper._batch_stats)
            Y64 = terms64[0][1]

        if not train:
            return loss_raw, loss_raw, Q, Y64

        W_ci = self._cls_imb_wts(class_encs_b)  # class-imbalance weights; pt[B]
        if self.cfg["wting"]["cls-imb"]["norm"]:
            W_ci = W_ci / W_ci.mean()  # pt[B]

        losses = []
        for (_, Y_k), Z, (loss_i2t_raw, loss_t2i_raw) in zip(terms, Zs, losses_raw):
            # Note: 2D-focal is still used despite 1D class-imbalance weighting (reduces to standard focal loss in the SP setting)
            W_i2t = self._focal_2d(Z,   Y_k) * W_ci[:, None]  # pt[B, B]
            W_t2i = self._focal_2d(Z.T, Y_k) * W_ci[:, None]  # pt[B, B]

            loss_i2t = (W_i2t * loss_i2t_raw).sum(dim=1)
            loss_t2i = (W_t2i * loss_t2i_raw).sum(dim=1)

            losses.append(0.5 * (loss_i2t.mean() + loss_t2i.mean()))

        coeffs = self.term_coeffs([w for w, _ in terms], losses)
        loss = sum(c * L for c, L in zip(coeffs, losses))

        block = self.cfg["xnce"]["block-res"]
        if block is not None:
            # each term's residual is its own target's, the float64 distribution it scores against: the
            # blend's under blend.type targ, spec k's under blend.type loss. The one sim matrix serves
            # every term -- it is the terms' logit scalars that differ, not it. Each term carries its own
            # coefficient (a unitless one included), applied inside the term in float64
            clamp = self.cfg["logits"]["scalars"]["scale"]["clamp"]
            type_block, type_res = block.split("-")  # {alpha, full}-{res, ires, ures} (infonce_block_resid)
            log_scales = self._per_term(lambda t: t, logit_scale, len(terms))
            # each term's spec: its own under blend.type loss or a lone target; none for the one term of a
            # target blend, whose rows no spec describes
            term_specs = [cfg_targ for _, cfg_targ in self.targ_specs] if len(terms) == len(self.targ_specs) else [None]
            blocks = [infonce_block_resid(Y_k, sim, log_scale, clamp, type_block == "full", c, spec, type_res)
                      for (_, Y_k), log_scale, c, spec in zip(terms64, log_scales, coeffs, term_specs)]
            loss = loss + sum(term for term, *_ in blocks)
            self._set_block_stats(*zip(*((g, cov, bound) for _, g, cov, bound in blocks)))

        if self.cfg["unitless"] and not self.sep_scalars:
            # the distribution the blended gradient follows: the terms' targets under their normalized blend
            # coefficients (the loss is linear in the target) -- unitless reweights a loss blend's terms
            # away from (1 - lambda, lambda), so the batch stats read this Y rather than the static blend
            Y64 = sum(c * Y_k for c, (_, Y_k) in zip(coeffs, terms64)) / sum(coeffs)

        return loss, loss_raw, Q, Y64

def fosa_block(img, txt, Q, crit, compute_logits, *, scores_only=False):
    """One dense or tiled FOSA block. Q positions the masks. Only active branches enter BCE.

    Return the raw dots for diagnostics, including for cosine and scaled logits. All
    normalization and weighting is inside the loss graph in training.
    """
    sims, divisors, weights = compute_fosa_sims(img, txt, Q, crit.fosa)
    if scores_only:
        # Evaluation needs only partial derivatives with respect to the active raw dots.
        sims = tuple(s.detach().requires_grad_() for s in sims)
    inputs = sims if divisors is None else tuple(s / n for s, n in zip(sims, divisors, strict=True))
    clamp = crit.cfg["logits"]["scalars"]["scale"]["clamp"]
    logits = tuple(compute_logits(s, clamp, None) for s in inputs)
    labels = (1.0, 0.0, 0.5, 0.5) if crit.fosa["orth"] else (1.0, 0.0)
    terms = tuple(
        F.binary_cross_entropy_with_logits(z, torch.full_like(z, target), reduction="none")
        for z, target in zip(logits, labels, strict=True)
    )
    if weights is not None:
        # Keep each selected weight, including when the two cross terms are absent.
        terms = tuple(w * term for w, term in zip(weights, terms, strict=True))
    return sum(terms), logits, sims


def fosa_full_batch(img, txt, class_encs_b, targ_data_b, crit, compute_logits, train):
    """Dense FOSA with one live target and the same per-anchor reduction as BCECriterion."""
    B = class_encs_b.size(0)
    (Q,) = crit._targets(B, class_encs_b, targ_data_b)
    loss_2d, logits, sims = fosa_block(img, txt, Q, crit, compute_logits)
    loss = loss_2d.sum() / B
    loss_raw = loss.detach()
    return (loss if train else loss_raw), loss_raw, logits, sims, Q, Q


class BCECriterion(Criterion):
    """
    Sigmoid BCE weighted by 2D per-class-pair weights.
    """

    wting_dim = 2

    def _preds(self, Z):
        return torch.sigmoid(Z)

    def __call__(self, logits, class_encs_b, targ_data_b, train, logit_scale, sim):
        B = class_encs_b.size(0)

        Qs = self._targets(B, class_encs_b, targ_data_b)
        Y = self.targ_memb(Qs)  # pt[B, B]; the blended targets are the pair probabilities trained against
        terms = self.loss_terms(Qs, Y)

        # fp32: cos-path logits are bf16 under autocast, where sigmoid saturates to exactly 1.0 at
        # |logit| >~ 6 (zeroing focal weights on the easy set, quantizing the rest); upcast once and
        # reuse for both focal preds and the BCE loss. No-op when logits are already fp32 (geo sim).
        logits_f = self._per_term(lambda Z: Z.float(), logits, len(terms))  # pt[B, B] per term

        # Unweighted loss matrices
        losses_2d_raw = [F.binary_cross_entropy_with_logits(Z, Y_k, reduction="none") for (_, Y_k), Z in zip(terms, logits_f)]  # pt[B, B] each
        loss_raw = sum(w * loss_2d_raw.detach().sum() for (w, _), loss_2d_raw in zip(terms, losses_2d_raw)) / B

        if not train:
            return loss_raw, loss_raw, Y, Y

        W_ci = self._cls_imb_wts(class_encs_b)  # class-imbalance weights; pt[B, B]
        if self.cfg["wting"]["cls-imb"]["norm"]:
            W_ci = W_ci / W_ci.mean()

        losses = []
        for (_, Y_k), Z, loss_2d_raw in zip(terms, logits_f, losses_2d_raw):
            W = W_ci * self._focal_2d(Z, Y_k)  # pt[B, B]
            if self.cfg["wting"]["bce"]["dsmr"]:
                mass_pos = torch.sum(Y_k)
                mass_neg = torch.sum(1.0 - Y_k)
                W = W * _dsmr_weight(Y_k, mass_pos, mass_neg, B)

            losses.append((W * loss_2d_raw).sum() / B)

        coeffs = self.term_coeffs([w for w, _ in terms], losses)
        loss = sum(c * L for c, L in zip(coeffs, losses))

        return loss, loss_raw, Y, Y

class BifurcatedBCECriterion(Criterion):
    """
    Sigmoid BCE with a per-direction anchor branch, weighted by 1D per-class (per-anchor) weights.

    Bifurcated: `logits` is the branch pair (logits_bif_i2t, logits_bif_t2i), both [img-row,
    txt-col]; the t2i branch is consumed as its transposed [txt-row, img-col] view, so each
    direction's anchors are rows and per-anchor weighting/reduction is row-wise in both branches
    (pairing the transposed view against Y relies on Y being symmetric, which holds for every
    targ type and hence for their blend). The i2t branch backprops into the image tower only (txt detached upstream), t2i
    into the text tower only. The un-halved branch sum makes the loss value (and loss_raw) 2x the
    non-bifurcated reading, but with identical weighting on both branches every gradient matches
    non-bifurcated 1x: towers live in one branch each, and the logit scale/bias are half-live
    upstream (compute_logits) so their two branch contributions sum to 1x.
    """

    wting_dim = 1
    bifurcated = True

    def _preds(self, Z):
        return torch.sigmoid(Z)

    def __call__(self, logits, class_encs_b, targ_data_b, train, logit_scale, sim):
        B = class_encs_b.size(0)

        Qs = self._targets(B, class_encs_b, targ_data_b)
        Y = self.targ_memb(Qs)  # pt[B, B]; the blended targets are the pair probabilities trained against
        terms = self.loss_terms(Qs, Y)

        # fp32: cos-path logits are bf16 under autocast, where sigmoid saturates to exactly 1.0 at
        # |logit| >~ 6 (zeroing focal weights on the easy set, quantizing the rest); upcast once and
        # reuse for both focal preds and the BCE loss. No-op when logits are already fp32 (geo sim).
        # Per term its (i2t, t2i) pair, the t2i branch transposed: anchors as rows
        logits_f = self._per_term(lambda Zs: (Zs[0].float(), Zs[1].T.float()), logits, len(terms))

        # Unweighted loss matrices
        losses_2d_raw = [
            tuple(F.binary_cross_entropy_with_logits(Z, Y_k, reduction="none") for Z in Zs)  # pt[B, B] each
            for (_, Y_k), Zs in zip(terms, logits_f)
        ]
        loss_raw = sum(
            w * (loss_i2t_2d_raw.detach().sum() / B + loss_t2i_2d_raw.detach().sum() / B)
            for (w, _), (loss_i2t_2d_raw, loss_t2i_2d_raw) in zip(terms, losses_2d_raw)
        )

        if not train:
            return loss_raw, loss_raw, Y, Y

        # per-anchor weights are row weights in both branches (rows = each direction's anchors;
        # paired image/text share the class, so w_ci indexes both directions)
        w_ci = self._cls_imb_wts(class_encs_b)  # class-imbalance weights; pt[B]
        if self.cfg["wting"]["cls-imb"]["norm"]:
            w_ci = w_ci / w_ci.mean()

        losses = []
        for (_, Y_k), (logits_i2t_f, logits_t2i_f), (loss_i2t_2d_raw, loss_t2i_2d_raw) in zip(terms, logits_f, losses_2d_raw):
            W_i2t = w_ci[:, None] * self._focal_2d(logits_i2t_f, Y_k)  # pt[B, B]
            W_t2i = w_ci[:, None] * self._focal_2d(logits_t2i_f, Y_k)  # pt[B, B]
            if self.cfg["wting"]["bce"]["dsmr"]:
                W_dsmr = _dsmr_weight_rows(Y_k, B)  # pt[B, B]
                W_i2t = W_i2t * W_dsmr
                W_t2i = W_t2i * W_dsmr

            # 2D --> 1D: per-anchor (row) reduction
            loss_i2t_1d = (W_i2t * loss_i2t_2d_raw).sum(dim=1)  # pt[B]
            loss_t2i_1d = (W_t2i * loss_t2i_2d_raw).sum(dim=1)  # pt[B]

            if self.cfg["bce"]["targ-mass-neut"]:
                Y_mass = Y_k.sum(dim=1)  # pt[B]
                loss_i2t_1d = loss_i2t_1d / Y_mass
                loss_t2i_1d = loss_t2i_1d / Y_mass

            # Batch-mean over anchors, branches summed un-halved
            losses.append(loss_i2t_1d.mean() + loss_t2i_1d.mean())

        coeffs = self.term_coeffs([w for w, _ in terms], losses)
        loss = sum(c * L for c, L in zip(coeffs, losses))

        return loss, loss_raw, Y, Y

def _dsmr_weight(targs, mass_pos, mass_neg, B):
    """
    DSMR (dynamic same-class mass reweighting) pair weight from the global pos/neg target mass. Shared
    by the full-batch (BCECriterion.__call__) and tiled (chunked) paths -- for a tile, `targs` is the
    [C, B] block and (mass_pos, mass_neg) are the full-BxB masses. mass_neg == 0 (all-positive batch)
    is masked to 1.0 (scale -> inf otherwise).
    """
    scale = B**2 / (2 * mass_pos * mass_neg)  # mass_neg == 0 --> inf here, but masked below (guard against div-by-zero for all-positive batch)
    wt_neg = scale * mass_pos
    wt_pos = scale * mass_neg
    W_dsmr = torch.where(
        mass_neg == 0, 
        torch.ones_like(targs), 
        targs * wt_pos + (1 - targs) * wt_neg
    )
    return W_dsmr

def _dsmr_weight_rows(targs, B):
    """
    Row-wise DSMR: _dsmr_weight applied independently per row, with each row's pos/neg target mass in
    place of the global masses (row weight mass sums to B, split evenly between pos and neg). Rows must
    span the full B columns (holds for tiles too -- a [C, B] block has complete rows). All-positive rows
    (mass_neg == 0) are masked to 1.0.
    """
    mass_pos = targs.sum(dim=1, keepdim=True)          # pt[B, 1]
    mass_neg = (1 - targs).sum(dim=1, keepdim=True)    # pt[B, 1]
    scale = B / (2 * mass_pos * mass_neg)
    wt_neg = scale * mass_pos
    wt_pos = scale * mass_neg
    W_dsmr = torch.where(  # guard against div-by-zero for all-positive rows
        mass_neg == 0,
        torch.ones_like(targs),
        targs * wt_pos + (1 - targs) * wt_neg
    )
    return W_dsmr

def pos_prevalence(cfg_loss, cfg_loss1, cfg_loss2, dataset, split, train_pt, batch_size):
    """
    Expected weighted positive prevalence p = sum(W * Y) / sum(W) of a BCE-family loss's B x B blended
    target matrix (diagonal included) under uniform batch sampling from the train partition -- the constant
    sigmoid probability minimizing the expected weighted BCE (for binary and soft targets alike), so
    logit(p) is the matched logit-bias init (logits.scalars.bce.bias.init: pos-prevalence). Computed once at the
    class level from the pair-probability matrix (_pair_prob_freqs, sums to B), each same-class cell
    split into the anchor's own slot (target 1 under every targ type) and its other same-class slots
    (target 0 under sp, 1 otherwise); the blend Y = sum_k w_k Y_k is taken over the live target specs
    (targ_specs) before the weights, which read it. W holds the loss's weights that are constant given
    the pair's classes -- class-imbalance (per-anchor / per-pair by the criterion's wting_dim), DSMR and
    targ-mass-neut with the expected (global / per-anchor-class) target masses in place of the batch's
    -- not focal (prediction-dependent). Under loss.blend.type loss the loss is a sum of per-spec terms
    (Criterion.loss_terms), each under its own target's weights W_k, and the minimizing constant is
    p = sum_k w_k sum(W_k * Y_k) / sum_k w_k sum(W_k) -- under the static term weights w_k (loss.unitless'
    coefficients follow the model's losses, unknown at init). Dataset-level constant, identical across
    DDP ranks.
    """
    B = batch_size
    split_obj = load_split(dataset, split)
    counts = torch.tensor(split_obj.class_counts[train_pt], dtype=torch.float64)
    encs = (~torch.isnan(counts)).nonzero(as_tuple=True)[0]  # classes present in the partition
    K = encs.numel()

    specs = targ_specs(cfg_loss["blend"]["lambda"], cfg_loss1, cfg_loss2)
    Y_rests = []  # per live spec, the other B-1 slots; under sp only the anchor's own slot is positive
    for _, cfg_targ in specs:
        if cfg_targ["targ"] == "sp":
            Y_rests.append(torch.zeros(K, K, dtype=torch.float64))
            continue
        cids = [split_obj.enc2cid[int(enc)] for enc in encs]
        rank_encs = compute_rank_encs(dataset, cids) if cfg_targ["targ"] == "tax" else [None] * K
        targ_data_cls = [{"cid": cid, "dataset": dataset, "rank_encs": re} for cid, re in zip(cids, rank_encs)]
        Y_rests.append(compute_targets(cfg_targ["targ"], K, encs, targ_data_cls, "cpu").double())  # [K, K]; unit diagonal (same-class slots positive)
    if cfg_loss["blend"]["type"] == "targ":
        terms = [(1.0, sum(w * Y_rest for (w, _), Y_rest in zip(specs, Y_rests)))]
    else:
        terms = [(w, Y_rest) for (w, _), Y_rest in zip(specs, Y_rests)]

    # [2, K, K]: (anchor's own slot -- diagonal, P(anchor class); the other B-1 slots) x class pair
    P_full = _pair_prob_freqs(counts, encs, B)
    P_self = torch.diag(counts[encs] / counts.nansum())
    P = torch.stack((P_self, P_full - P_self))

    wting_dim = {"bce": 2, "bif-bce": 1}[cfg_loss["crit"]]
    mass_WY = mass_W = 0.0
    for w_term, Y_rest in terms:
        Y = torch.stack((torch.ones(K, K, dtype=torch.float64), Y_rest))
        if wting_dim == 2:
            W = _compute_wts(cfg_loss["wting"]["cls-imb"], P_full)  # per-pair; [K, K]
            if cfg_loss["wting"]["bce"]["dsmr"]:
                mass_pos = B * (P * Y).sum()  # expected batch target mass: each of the B anchor slots contributes sum(P * Y)
                W = W * _dsmr_weight(Y, mass_pos, B**2 - mass_pos, B)
        else:
            W = _compute_wts(cfg_loss["wting"]["cls-imb"], counts[encs])[:, None]  # per-anchor (row); [K, 1]
            row_mass = (P * Y).sum(dim=(0, 2)) / P_self.diagonal()  # expected row target mass given the anchor's class; [K]
            if cfg_loss["wting"]["bce"]["dsmr"]:
                W = W * _dsmr_weight(Y, row_mass[:, None], B - row_mass[:, None], B)  # _dsmr_weight_rows' B vs B**2 scale: constant factor, cancels in the ratio
            if cfg_loss["bce"]["targ-mass-neut"]:
                W = W / row_mass[:, None]
        mass_WY += w_term * (W * P * Y).sum()
        mass_W += w_term * (W * P).sum()

    return (mass_WY / mass_W).item()

# ------------------------------------------------------------------------------------------------
# Tiled / chunked global-batch BCE-family loss (hardware.loss-chunk-size.bce)
#
# The full-batch contrastive loss materializes several BxB matrices (sim, logits, weights, loss) and
# their autograd graph -- O(B^2) VRAM, the wall that OOMs bs32k. The chunked path computes the exact
# same weighted-BCE loss and gradients while never holding the full BxB matrices, and no rank computes
# more than its share of them: the BxB rows are sharded across ranks into world_size equal row-bands of
# b = B/world_size (SigLIP-style decomposition -- the pairwise-independent BCE loss has no batch-global
# normalizer, so each rank sweeps only its own band instead of redundantly recomputing the full matrix),
# and each rank sums its band over b/C row-blocks of C x B (C = loss_chunk_size rows, b an exact multiple
# of C), backpropagating each block into the detached embedding leaves (GradCache-style representation
# gradients). Peak VRAM is O(C*B); per-rank loss compute is O(B^2/world_size). Cross-band couplings --
# the loss/raw totals, the batch stats, and the precomputed constants below -- are folded with small
# all-reduces so every rank returns identical full-batch values; the leaves' band-partial dL/dembs sum
# to the full gradient across ranks (completed by batch_step_chunked's grad all-reduce).
#
# Supports the full BCE-family config space (bce and bif-bce, incl. mp/sp/tax/phylo targets and their
# blend under either loss.blend.type, cls-imb.norm, loss.unitless) -- InfoNCE has its own tiled path
# (chunked_infonce_loss_backward). The target tiles are the loss terms' (loss_term_spec_fns): the criterion's blended
# targets under blend.type targ (blend_targ_block_fn: sum_k w_k Q_k over the live target specs, Y = Q for
# the BCE family), each spec's own Q_k under blend.type loss -- all on the block's one logits tile, or
# under separate logit scalars (loss.logits.scalars.shared false) each term on its own scalar pair's logits tile
# off the block's one sim tile, grad-proj* then projecting per pair (_crit_center_grad_mean). The
# reductions that couple across the whole BxB matrix -- the cls-imb.norm weight-mean normalizers (a 2D
# band sweep for bce; bif-bce's 1D per-anchor vector is O(B) and built outright), bce's global DSMR mass
# per term, and under loss.unitless the terms' loss magnitudes (_term_loss_values) -- are all DETACHED
# constants, so they are precomputed (cheap embedding-free closed forms + no_grad band sweeps,
# all-reduced to rank-identical values) before the single grad-carrying backward sweep applies them as
# constants. See _precompute_crit_consts.
#
# A bifurcated criterion (bif-bce) runs each block as TWO branch tiles in the branches' own anchor
# frames -- i2t = (img rows, detached txt), t2i = (txt rows, detached img); Y is symmetric, so one
# targ block serves both -- with half-live logit scalars (compute_logits), reproducing the full-batch
# opposite-tower detach routing directly on the leaves (~2x that criterion's per-block compute/memory,
# same O(C*B) asymptotics). Its row-local weightings (row-wise DSMR, targ-mass-neut) need complete
# rows, which every [C, B] tile has.
#
# Centering (logits.bce.center) is reproduced exactly, never per-tile: "sim" recovers the full-batch
# sim mean in-graph per block via the cos bilinearity mean(sim) = mean(img) . mean(txt) (geo sims have
# no closed form -- TrainConfig rejects center: sim + chunking + geo, and this module asserts it);
# grad-proj/grad-proj2 precompute the full-batch mean of the incoming gradient at the projection node
# (_crit_center_grad_mean: a band sweep with tile-local autograd, all-reduced) and every tile subtracts
# that constant (_ZeroSumGradConst via compute_logits's center_global) in place of the full path's
# g.mean() -- per branch for a bifurcated criterion (each branch's projection sees only its own
# incoming grad, and the two frames' grad means differ under per-anchor row weighting).
# ------------------------------------------------------------------------------------------------

def make_targ_block_fn(targ_type, class_encs_b, targ_data_b, B, device):
    """
    Build a closure (rs, re) -> [re-rs, B] target row-block (rows rs:re vs all B columns) matching the
    full-batch compute_targets for the given targ_type. Reusable per-tile inputs (tax rank vectors,
    phylo correlation lookups) are precomputed once here so the sweeps only slice per block.
    """
    if targ_type == "mp":
        return lambda rs, re: (class_encs_b[rs:re].unsqueeze(1) == class_encs_b.unsqueeze(0)).float()
    if targ_type == "sp":
        cols = torch.arange(B, device=device)
        return lambda rs, re: (torch.arange(rs, re, device=device).unsqueeze(1) == cols.unsqueeze(0)).float()
    if targ_type == "tax":
        tax_vecs = torch.tensor(tax_rank_encs(targ_data_b), device=device)  # [B, R]
        R = tax_vecs.size(1)
        kernel_fn = tax_kernel_fn(targ_data_b)
        def targ_block(rs, re):
            neq = (tax_vecs[rs:re].unsqueeze(1) != tax_vecs.unsqueeze(0)).int()  # [C, B, R]
            # first differing rank (deterministic, no argmax tie-break); all-equal -> R (rank_dist 0)
            div = R - (neq.cumsum(dim=2) >= 1).sum(dim=2)  # divergence level; [C, B]
            rank_dists = R - div
            return kernel_fn(rank_dists).float()
        return targ_block
    if targ_type == "phylo":
        return get_phylo_vcv(targ_data_b[0]["dataset"]).make_targ_block_fn(targ_data_b, device)

def make_targ_block_fns(crit, class_encs_b, targ_data_b, B, device):
    """
    Per live target spec of the criterion (targ_specs), its (w_k, targ_type, make_targ_block_fn closure)
    triple -- the pieces of the blended row-block Y[rs:re] = sum_k w_k Q_k[rs:re] (blend_targ_block_fn),
    kept apart for the reductions that read the specs individually (bce_dsmr_mass' closed forms).
    """
    return [(w, cfg_targ["targ"], make_targ_block_fn(cfg_targ["targ"], class_encs_b, targ_data_b, B, device))
            for w, cfg_targ in crit.targ_specs]

def blend_targ_block_fn(spec_fns):
    """(rs, re) -> the blended [re-rs, B] target row-block Y[rs:re] = sum_k w_k Q_k[rs:re] over `spec_fns`
    (make_targ_block_fns) -- the criterion's targ_memb / targ_dist tile for the BCE family (Y = Q)."""
    return lambda rs, re: sum(w * fn(rs, re) for w, _, fn in spec_fns)

def loss_term_spec_fns(crit, spec_fns):
    """
    The tiled analogue of Criterion.loss_terms: per loss term its (term weight, term spec_fns) pair, the
    term's target tile being blend_targ_block_fn over its spec_fns -- every live spec blended into one term
    under loss.blend.type targ, each spec alone (its unweighted Q_k) under loss.blend.type loss.
    """
    if crit.cfg["blend"]["type"] == "targ":
        return [(1.0, spec_fns)]
    return [(w, [(1.0, targ_type, fn)]) for w, targ_type, fn in spec_fns]

def bce_dsmr_mass(spec_fns, class_encs_b, B, chunk_size, lo, hi, world_size):
    """
    Global DSMR mass over the full BxB blended target matrix: mass_pos = sum(Y) = sum_k w_k sum(Q_k) (the
    blend is linear), mass_neg = B^2 - mass_pos (== sum(1 - Y) for targets in [0, 1]). `spec_fns` are the
    live specs' (w_k, targ_type, block closure) triples (make_targ_block_fns). A spec's sum(Q_k) is, for
    mp/sp (0/1 targets), the O(B) closed form sum_c count_c^2 (rank-identical, no collective); for soft
    tax/phylo targets it is summed over this rank's band [lo, hi) of target tiles (embedding-free) and
    all-reduced across bands. Matches torch.sum(Y) / torch.sum(1 - Y) in BCECriterion.__call__.
    """
    device = class_encs_b.device
    mass_pos = torch.zeros((), dtype=torch.float64, device=device)
    for w, targ_type, targ_block_fn in spec_fns:
        if targ_type == "mp":
            counts = torch.bincount(class_encs_b).to(torch.float64)
            mass_k = (counts * counts).sum()
        elif targ_type == "sp":
            mass_k = torch.tensor(float(B), dtype=torch.float64, device=device)
        else:  # tax, phylo -- soft targets: sum over this rank's band of tiles, fold across bands
            mass_k = torch.zeros((), dtype=torch.float64, device=device)
            for rs in range(lo, hi, chunk_size):
                mass_k += targ_block_fn(rs, rs + chunk_size).double().sum()
            if world_size > 1:
                dist.all_reduce(mass_k)
        mass_pos += w * mass_k
    mass_pos = mass_pos.to(dtype=torch.float32)
    mass_neg = torch.tensor(float(B) * float(B), dtype=torch.float32, device=device) - mass_pos
    return mass_pos, mass_neg


def hard_pair_similarity_margin(S, Q, kappa):
    """
    Hardness-weighted continuous-Q hard-pair similarity margin, per row.

        w^+_ij ∝ q_ij     exp(-kappa * s_ij)
        w^-_ij ∝ (1-q_ij) exp(+kappa * s_ij)

        Δs_i(kappa) = sum_j w^+_ij s_ij - sum_j w^-_ij s_ij

    kappa = 0 reduces exactly to the continuous-Q mean-separation margin (the q-weighted mean
    similarity of a row's positives minus the (1-q)-weighted mean of its negatives). Increasing
    kappa concentrates the positive side on lower-similarity ("hard") positives and the negative
    side on higher-similarity ("hard") negatives. Generalizes over sp / mp / continuous targets.

    - S ---- [R, B] similarities (a full BxB matrix, or a row-block of one)
    - Q ---- [R, B] target memberships in [0, 1]
    - kappa  hardness weight; reporting.learning-curves.hpsm.kappas lists the values curved

    Returns Δs_i(kappa) per row, [R]; the batch statistic is its mean over all B rows. Rows are the
    anchors: on S (image rows, text columns) that is the I2T margin, on S.T with Q.T the T2I one; the
    batch stats report both and their mean, mirroring the bidirectional loss.
    """
    assert S.shape == Q.shape
    assert S.ndim == 2
    # log-weights; log(0) = -inf keeps an exact-zero membership at exactly zero weight
    pos_logits = torch.log(Q) - kappa * S
    neg_logits = torch.log1p(-Q) + kappa * S
    w_pos = torch.softmax(pos_logits, dim=1)
    w_neg = torch.softmax(neg_logits, dim=1)
    return (w_pos * S).sum(dim=1) - (w_neg * S).sum(dim=1)


def _infonce_floor_eta(log_Y, alpha, n_iter=60):
    """
    infonce_p_opt's solve: each row's log floor eta = log(lam) of its reachable-set projection, by bisection over
    [-log(B) - 2 alpha, -log(B)] (the clamped row mass is <= 1 and >= 1 there, monotone between) -- `log_Y` the
    rows' logs, float64; `alpha` float64. Shared with infonce_active_set_resid, whose sets start from it.
    """
    hi = torch.full((log_Y.size(0), 1), -math.log(log_Y.size(1)), dtype=torch.float64, device=log_Y.device)  # row mass >= 1
    lo = hi - 2 * alpha  # row mass <= 1
    for _ in range(n_iter):
        eta = 0.5 * (lo + hi)
        under = log_Y.clamp(min=eta, max=eta + 2 * alpha).exp().sum(dim=1, keepdim=True) < 1.0
        lo = torch.where(under, eta, lo)
        hi = torch.where(under, hi, eta)
    return 0.5 * (lo + hi)

def infonce_p_opt(Y, alpha, n_iter=60):
    """
    Row-wise reachable-set projection of the InfoNCE target distribution Y: the closest distribution
    a row softmax can realize under bounded-cosine logits. With s in [-1, 1] and z = alpha * s, a
    row's logits span at most 2 * alpha, so its softmax p can only realize distributions with
    max(p) / min(p) <= exp(2 * alpha). The one closest to a target row y in the cross-entropy the
    loss minimizes (-sum y log p; the I-projection) is

        p* = clamp(y, lam, exp(2 * alpha) * lam),  sum(p*) = 1

    -- entries already inside the band are kept, the rest pinned to its edges (a target of exactly
    0, an sp / mp negative, lands on the floor lam), lam set by the sum. lam is solved per row by
    bisection on eta = log(lam) over [-log(B) - 2 * alpha, -log(B)], where the clamped row mass is
    <= 1 and >= 1 respectively (monotone in eta between). 60 halvings exhausts float64 at any alpha:
    the bracket is 2 * alpha wide and eta itself is of order 2 * alpha, so the ulp it has to resolve
    is ~2 * alpha * 2^-52 and the scale cancels -- ~52 halvings reach one ulp, 60 leave margin, and
    more are wasted. Fewer are not: the shortfall is 2 * alpha * 2^-(n+1), which at n = 40 corrupts
    the residual p* - y by 3% at alpha 14 and by three orders past alpha 20. One p* serves both anchor
    directions:
    InfoNCECriterion reads Y's rows as each anchor's targets in the I2T and the T2I direction alike.

    A row already inside the band is its own projection, EXACTLY, and is taken so rather than solved:
    the clamp is inactive for any lam in [max(y) / exp(2 alpha), min(y)], an interval that is non-empty
    iff the row's log range fits in 2 alpha -- iff scale_req = 0.5 * log(max y / min y) <= alpha, the
    same feasibility the scale panels' red lines plot -- and p* = y then sums to 1 by construction. Left
    to the solve, such a row comes back off y by the ~1e-16 the log/exp roundtrip leaves, which is
    nothing against y but is everything against a residual that is mathematically zero: the kl_ir /
    kl_ur and res / ures / ires strips would read that roundtrip (~1e-15) instead of 0. The branch is
    continuous at the boundary -- the true residual goes to zero with the excess range -- so it needs no
    tolerance. A row holding an exact zero (an sp / mp negative) has log range inf and is never feasible,
    which is the case infonce_hard_resid covers in closed form.

    - Y ------ [R, B] target distributions (rows summing to 1; Criterion.targ_dist under InfoNCE)
    - alpha -- the logit scale alpha = exp(logit_scale) the logits carry (post-clamp)

    Returns p* in Y's shape, float64 (the residual p* - y underflows float32 at moderate alpha).
    """
    Y = Y.detach().double()
    alpha = torch.as_tensor(alpha, dtype=torch.float64, device=Y.device).detach()
    log_Y = Y.log()  # log(0) = -inf: a zero target sits at the floor after the clamp
    feasible = (log_Y.amax(dim=1, keepdim=True) - log_Y.amin(dim=1, keepdim=True)) <= 2 * alpha
    eta = _infonce_floor_eta(log_Y, alpha, n_iter)
    return torch.where(feasible, Y, log_Y.clamp(min=eta, max=eta + 2 * alpha).exp())


def infonce_active_set_resid(Y, alpha, n_iter=10):
    """
    The residual p* - y of each row of Y at logit scale `alpha`, in closed form from the projection's ACTIVE
    SETS -- for the rows no simpler closed form covers (a graded row outside the band: tax / phylo under the
    linear tsm or a softmax one past the band; a target blend's rows). p* = clamp(y, r c, c) with r = exp(-2
    alpha): floor entries F (y_j under r c) lifted to r c, cap entries C (y_j over c) shaved to c, interior I
    kept, c set by mass balance |F| r c + m_I + |C| c = 1. With the sets in hand everything is algebra, with
    no cancellation where it would matter:

        c        = (m_F + m_C) / (|F| r + |C|)                        (the non-interior mass, relative precision)
        R_j (F)  = r c - y_j
        R_j (C)  = [m_F - y_j |F| r + sum_C (y_k - y_j)] / (|F| r + |C|),
                   sum_C (y_k - y_j) taken as sum_C (y_k - y_max) + |C| (y_max - y_j)

    -- the cap residual is not c - y_j, a difference of order-one numbers that is exp(-2 alpha)-small on a
    well-fitted row and would come back as their rounding (which is what the subtraction the diagnostics'
    strips still read does, marked unvalidated there): each of its terms is small when it is small (m_F the
    floor mass, y_j |F| r, and the cap entries' spread, which mass balance holds under |F| r c), so it comes
    out to relative precision. The two-level closed form (infonce_train_resid) is its special case. What the
    bisection (_infonce_floor_eta) cannot supply exactly is the SETS: its floor is known to ~2 alpha ulps,
    too coarse to place an entry near a boundary. So its sets are only the start; each refinement recomputes
    c from the current sets and reclassifies every entry against it (F: y_j <= r c, C: y_j >= c, ties kept
    where they are since either side gives the same c and residual), and a fixed point of that map IS the
    projection: the solution is unique, and a self-consistent assignment meets its optimality conditions. A
    row is RESOLVED only when, after the refinements, its sets pass those conditions EXACTLY on the c they
    imply -- F: y_j <= r c, C: y_j >= c, I: r c <= y_j <= c, F and C both non-empty (an infeasible row has an
    entry under the floor and one over the cap) -- AND its residual passes what those conditions cannot
    see: a self-consistent assignment of ROUNDED sets can still be the wrong one. Two entries one float
    apart at the top of a row have their true cap strictly between them, which float64 cannot hold; the cap
    rounds onto the lower one, taking it into C consistently, and its residual then reads the gap between
    the floats (~1e-17) in place of the true ~1e-49. No correct projection lifts a capped entry or shaves a
    floored one, so a capped entry's residual must be <= 0 and a floored one's >= 0, exactly; and no
    infeasible row's |R|_1 exceeds U = 2 (B - 1) r / (1 + (B - 1) r), the one-hot row's (infonce_block_resid
    derives it), taken with a relative slack of 1e-9 for the rounding of a row that attains it. That example
    fails both. What slips past both is a misassigned near-tie at a scale where U is above a float gap
    (alpha under ~23 at B 2048), an error of about one ulp of the entry on a row whose residuals are then far
    larger.

    What RESOLVED means, then: sets that pass their optimality conditions, legal signs, a magnitude within the
    bound, a finite value, a scale within ALPHA_SUPPORTED_MAX -- a residual numerically checked, not one
    certified to an error bound. The accuracy
    behind them is the algebra's: relative precision where the row is well past the band, its residual small
    because the floor mass is (the regime the subtraction failed in, and the one that matters), and about an
    ulp of the entries where the row is barely past it -- there the residual is itself ulp-sized, set by the
    rounding of the stored floats and of r (a row one float outside the band reads -+7.4e-17 for a true
    -+7.9e-17), which no float64 arithmetic on those floats improves and which the float32 cast of the
    correction (infonce_block_resid) erases beside any ordinary gradient. Mass conservation is not checked:
    computing the floor residuals from it would make the check a tautology, and without that it would skip
    exactly those ulp-sized rows, to no effect. Past ALPHA_SUPPORTED_MAX -- a conservative cutoff, not the
    underflow point (its comment) -- no row is resolved, as a policy. A row that fails
    any of it (sets cycling around an entry within rounding of a boundary; a reclassification the refinements
    did not settle; a residual of the wrong sign or size; a non-finite one; the scale) is not resolved, and
    the caller skips it. Runs over every row of Y; the caller reads the rows it needs.

    - Y ------ [R, B] target distributions, float64, rows summing to 1
    - alpha -- the logit scale alpha = exp(logit_scale) the logits carry (post-clamp)

    Returns (R, resolved): R float64 in Y's shape, exactly zero on every unresolved row; resolved per row.
    """
    Y = Y.detach().double()
    alpha = torch.as_tensor(alpha, dtype=torch.float64, device=Y.device)
    r = torch.exp(-2 * alpha)
    eta = _infonce_floor_eta(Y.log(), alpha)  # [R, 1]
    y_max, y_min = Y.amax(dim=1, keepdim=True), Y.amin(dim=1, keepdim=True)
    # the bisection's floor and cap are known to ~2 alpha ulps, so rounding can put a threshold just past the entry
    # it should catch; an infeasible row's largest entry is always capped and its smallest always floored, so the
    # start takes them in whichever side the thresholds fell -- a start within rounding of the sets, not one
    # missing the cap outright, which the refinements would take many steps to grow back
    floor = Y <= torch.maximum(eta.exp(), y_min)
    cap = Y >= torch.minimum((eta + 2 * alpha).exp(), y_max)

    def cap_value(floor, cap):
        n_f, n_c = floor.sum(dim=1, keepdim=True).double(), cap.sum(dim=1, keepdim=True).double()
        return (Y * (floor | cap)).sum(dim=1, keepdim=True) / (n_f * r + n_c), n_f, n_c

    for _ in range(n_iter):
        c, _, _ = cap_value(floor, cap)
        floor, cap = Y <= r * c, Y >= c
    c, n_f, n_c = cap_value(floor, cap)
    interior = ~(floor | cap)
    floor_lvl = r * c
    consistent = ((~floor | (Y <= floor_lvl)) & (~cap | (Y >= c)) & (~interior | ((Y >= floor_lvl) & (Y <= c)))).all(dim=1)
    resolved = consistent & (n_f.squeeze(1) > 0) & (n_c.squeeze(1) > 0)
    m_f = (Y * floor).sum(dim=1, keepdim=True)
    spread = ((Y - y_max) * cap).sum(dim=1, keepdim=True)  # sum over C of (y_k - y_max), <= 0
    R_cap = (m_f - Y * n_f * r + spread + n_c * (y_max - Y)) / (n_f * r + n_c)
    R = torch.where(cap, R_cap, torch.where(floor, floor_lvl - Y, torch.zeros_like(Y)))
    # what no correct projection produces, and a consistent assignment of rounded sets can (docstring): a capped
    # entry lifted or a floored one shaved, and a row's |R|_1 over the one-hot bound U
    signs = ((~cap | (R <= 0)) & (~floor | (R >= 0))).all(dim=1)
    n_minus = Y.size(1) - 1
    U = 2 * n_minus * r / (1 + n_minus * r)
    resolved = (resolved & signs & (R.abs().sum(dim=1) <= U * (1 + 1e-9)) & torch.isfinite(R).all(dim=1)
                & (alpha <= ALPHA_SUPPORTED_MAX))
    R = torch.where(resolved[:, None], R, torch.zeros_like(R))
    return R, resolved

def infonce_resid(Y, alpha):
    """
    The residual p* - y of each row of the InfoNCE target distribution Y at logit scale `alpha`, with the
    reachable optimum p* it is taken against -- per ROW by what that row's own target is, read off Y and
    never off the memberships Q: Q is the blend's attribution matrix (the pos / neg masks), and under
    separate logit scalars it is the BLENDED memberships while Y is the primary term's alone, so a hard
    Y = I can sit beside a fractional Q. The diagnostics' residual (infonce_batch_stats' strips): the training
    correction takes its own, reliability-gated one from infonce_train_resid, which applies the same closed
    form on the same hard rows and nothing on the rows this one reads off the subtraction.

    A row is hard binary iff every entry is EXACTLY zero or exactly the row's max (the linear tsm's Q / K
    puts its positives on one float), taken exactly on purpose: a zero target and a nearly-zero one are
    different regimes, not neighbours -- softmax(19 Q) bottoms out at 5.6e-9 > 0, is feasible from alpha
    9.5 and so has a residual of exactly zero, where the hard form would report one of order
    exp(-2 alpha). A tolerance there converts full support into boundary support, which is the
    distinction this whole decomposition turns on. Hard rows read the closed forms off their support
    (infonce_hard_resid, and p* = y + that residual: 1 / (K + M r) and r / (K + M r), so the structural
    terms difference p against an exact p* rather than the solve's, ~|log lam| ulps off, which near
    p = p* is all that (p - p*) and D_KL(p* || p) would be reading). A feasible row is exactly its own
    projection (infonce_p_opt), so the subtraction is an exact zero there; an infeasible graded row is
    the one case left on it, and past the alpha where its residual falls under a float64 ulp of Y the
    subtraction reads the solve's own noise (infonce_batch_stats' docstring). Which of the three
    computed each row is returned with it, so a reader -- and the curve shading (resid_paths) -- can
    tell an exact zero, a small but exactly computed value and an unvalidated difference apart instead
    of guessing from the magnitude.

    - Y ------ [R, B] target distributions, float64 with rows summing to 1 (Criterion.targ_dists under
               InfoNCE; a float32 row's ~1e-8 deficit would be made up by lifting the floor lam and read
               as residual -- infonce_batch_stats renormalizes for that)
    - alpha -- the logit scale alpha = exp(logit_scale) the logits carry (post-clamp)

    Returns (R, P_opt, hard, feasible): the residual and p*, float64 in Y's shape, and the per-row masks
    of the closed-form and the exact-zero paths (a row on neither is the subtracted one).
    """
    Y = Y.detach().double()
    P_opt = infonce_p_opt(Y, alpha)
    feasible = (P_opt == Y).all(dim=1)  # infonce_p_opt hands a feasible row back as Y itself; pt[R]
    hard = ((Y == 0) | (Y == Y.amax(dim=1, keepdim=True))).all(dim=1) & ~feasible  # (a uniform row is both)
    R_hard = infonce_hard_resid(Y > 0, alpha)
    P_opt = torch.where(hard[:, None], Y + R_hard, P_opt)
    R = torch.where(hard[:, None], R_hard, P_opt - Y)
    return R, P_opt, hard, feasible

def infonce_s_opt(P_opt, alpha):
    """
    The row geometry that realizes the reachable optimum p* = infonce_p_opt(Y, alpha) at that alpha:
    invert the row softmax (p* is full-support -- its floor lam > 0 -- so its log is finite) and
    recenter each row on its own midrange,

        s* = (log(p*) - (max_j log(p*_j) + min_j log(p*_j)) / 2) / alpha

    The softmax is shift-invariant per row, so the recentering leaves p* untouched and is the one
    choice symmetric about zero; p*'s log range is at most 2 * alpha by construction, so the
    recentered logits sit in [-alpha, alpha] and s* in [-1, 1] -- a bounded-cosine geometry. It is a
    row-wise construct, not a Gram matrix: nothing makes it symmetric or realizable by actual
    embeddings, it is just the similarity row that would put the model exactly at p*.

    - P_opt -- [R, B] infonce_p_opt(Y, alpha)
    - alpha -- the logit scale the logits carry (post-clamp), as passed to infonce_p_opt

    Returns s* in P_opt's shape, float64.
    """
    log_P_opt = P_opt.log()
    return (log_P_opt - 0.5 * (log_P_opt.amax(1, keepdim=True) + log_P_opt.amin(1, keepdim=True))) / alpha


def infonce_scale_grad_sums(S, Q, Y, P, P_opt, S_opt, R):
    """
    One anchor direction's per-pair InfoNCE logit-scale gradient terms, decomposed and aggregated:

        dL/dscale_ij = (p_ij - y_ij) s_ij                                    (full)
                     = (p_ij - p*_ij) s_ij  +  (p*_ij - y_ij) s_ij            (struct + res)

    with p the row softmax of the logits and p* = infonce_p_opt(Y, alpha). 'struct' is the part the
    model could still remove at this alpha (its p is not the reachable optimum p*), 'res' the part
    no similarity geometry can (the target lies outside the reachable set: sp / mp zeros, or graded
    targets steeper than exp(2 * alpha) allows). The residual splits again along s* =
    infonce_s_opt(P_opt, alpha), the geometry that realizes p*:

        (p*_ij - y_ij) s_ij = (p*_ij - y_ij)(s_ij - s*_ij) + (p*_ij - y_ij) s*_ij    (ures + ires)

    -- 'ures' the part carried by the model's geometry standing off the optimal one (it vanishes as
    s approaches s*, however unreachable the target is), 'ires' what the optimal geometry itself
    still pushes on alpha, the pressure that survives at p = p*. Each term is also attributed to the
    positive and negative target mass by the soft masks q_ij and 1 - q_ij (generalizing the binary
    split over graded targets).

    - S, Q, Y, P, P_opt, S_opt -- [R, B]: sims, target memberships, target distributions, the
      predicted row distributions, the reachable optimum and its geometry, rows = anchors (image
      anchors on the batch's S / Q / Y / softmax(logits); text anchors on S.T / Q.T / Y /
      softmax(logits.T), Y -- and with it p* and s* -- serving both directions as in
      InfoNCECriterion)
    - R ------------------------ [R, B] the residual p* - y, passed in rather than differenced here:
      on a hard binary target it has a closed form (infonce_hard_resid) the subtraction cannot
      reproduce at scale, and it is the caller that knows which case this is (infonce_batch_stats)

    Returns [3, 5, 3]: (sum, sum of |.|, sum of |row sum|) x (full, struct, res, ures, ires) x (all,
    positive, negative mass), each a per-anchor row sum averaged over the anchors -- so the full / all
    sum is exactly this direction's d(loss_raw)/d(alpha) (the per-anchor mean CE the loss carries).
    The third, sum_i |sum_j .|, takes the magnitude per ANCHOR rather than per pair: each row is one
    anchor's own CE term, its row sum that term's scale gradient, so it sits between the other two
    (|sum| <= sum of |row sum| <= sum of |.|) -- what is left of the pair magnitudes once each
    anchor's pairs have cancelled among themselves, before the anchors cancel against each other.
    All three reduce over the rows first and the anchors second, so the ordering holds in floating
    point too, rounding being monotone along a shared reduction tree: taken off a flat GM.sum()
    instead, a batch whose anchors all pull one way (|sum| = sum of |row sum| exactly) read a ratio
    of 1 + 2e-16.
    """
    terms = ((P - Y) * S, (P - P_opt) * S, R * S, R * (S - S_opt), R * S_opt)
    masks = (None, Q, 1.0 - Q)
    sums = []
    for G in terms:
        for M in masks:
            GM = G if M is None else G * M
            rows = GM.sum(dim=1)
            sums.append(torch.stack([rows.sum(), GM.abs().sum(dim=1).sum(), rows.abs().sum()]))
    return torch.stack(sums).view(5, 3, 3).permute(2, 0, 1) / S.size(0)


def _norm_entropy(A, dim):
    """The Shannon entropy of |A| normalized to unit mass along `dim` (0 log 0 = 0), over log(n) for that dim's
    size, so it reads in [0, 1]: 1 where the magnitude is spread uniformly over the entries, 0 where it sits on
    one. NaN where the mass is zero -- no gradient, no concentration to report (the coherence ratios' convention
    under no pressure, infonce_batch_stats)."""
    A = A.abs()
    G = A / A.sum(dim=dim, keepdim=True)
    return -torch.xlogy(G, G).sum(dim=dim) / math.log(A.size(dim))


def _anchor_entropy(M):
    """One anchor set's entropy and active fraction, [2]: _norm_entropy over the rows of `M` that carry any
    gradient mass, averaged (NaN with none), and the fraction of rows that do."""
    active = M.abs().sum(dim=1) > 0
    return torch.stack([_norm_entropy(M[active], 1).mean(), active.double().mean()])


def _anchor_entropies(M_a, M_b):
    """Two anchor sets' _anchor_entropy combined, [2]: the entropies averaged over the sets with an active anchor
    at all -- both, equally, as a rule; the one that has any when the other has none, whose mean is no reading
    (NaN) rather than a value to average in; NaN with neither -- and the active fractions averaged over both
    regardless, a set with none active counting as such."""
    return _fold_anchor_sets(torch.stack([_anchor_entropy(M_a), _anchor_entropy(M_b)]))


def _fold_anchor_sets(sets):
    """_anchor_entropies' combination of its two anchor sets' (entropy, active fraction) readings, [2, (H, f)] ->
    [2]; apart so the tiled path can fold sets whose readings it streamed over the loss tiles."""
    has_active = sets[:, 1] > 0
    return torch.stack([sets[has_active, 0].mean(), sets[:, 1].mean()])


def _entropy_from_sums(mass, mass_log, n):
    """_norm_entropy of a magnitude set from its streamed sums: `mass` = sum |a|, `mass_log` = sum |a| log |a|
    (0 log 0 = 0), over `n` entries -- H = log(mass) - mass_log / mass, over log(n); NaN where the mass is zero,
    as _norm_entropy reads it. The sums add across tiles and ranks, which the normalized form does not."""
    return (mass.log() - mass_log / mass) / math.log(n)


def infonce_sim_grad_entropies(Y, P_i2t, P_t2i, P_opt, R):
    """
    Where the InfoNCE similarity-level gradient's magnitude sits across the batch: the normalized Shannon entropy
    (_norm_entropy) of |dL/dS| per pair -- over the whole B x B matrix, against log B^2 -- and per anchor -- each
    row over its B candidates, against log B, averaged over the anchors -- for the gradient and the two parts of
    its decomposition through p* = infonce_p_opt (the dscale family's, infonce_scale_grad_sums):

        dL/ds_ij = alpha (p_ij - y_ij) / B = alpha (p_ij - p*_ij) / B + alpha (p*_ij - y_ij) / B    (full = struct + res)

    Complementary to the scale gradient's coherence ratios: those read the directional cancellation of the pressure
    on alpha, these how concentrated the representation-learning signal is -- 1 where the magnitude is spread
    uniformly over the pairs (a row's candidates), 0 where it sits on few. The pair entropy confounds the
    concentration within each anchor's row with that of the rows' total magnitudes between anchors; the anchor
    entropy reads the first alone. The residual goes no further here: its split along s* = infonce_s_opt is the
    SCALE gradient's, (p* - y) s = (p* - y)(s - s*) + (p* - y) s*, and the similarity-level residual carries no s
    factor to split on -- alpha (p* - y) / B does not depend on the geometry at all.

    Directions: the pair entropy is of the gradient the towers receive, dL/dS itself -- the two anchor directions'
    per-pair terms folded, (i2t + t2i.T) / 2 (the common factor alpha / B drops out under the normalization) --
    while the anchor entropy takes each direction over its own anchors' rows (image anchors on softmax(logits),
    text anchors on softmax(logits.T), Y -- with it p* and R -- serving both as in InfoNCECriterion) and averages
    the two: never over a per-pair blend of the two directions, whose rows would mix one direction's anchors with
    the other's candidates (infonce_batch_stats' row_abs convention).

    An anchor whose row carries no gradient mass at all has no entropy: its normalization is 0 / 0 -- a different
    thing from a row concentrated on one pair, which reads 0 -- so the anchor entropy is the mean over the ACTIVE
    anchors, those with mass (a residual's feasible rows sit at exactly zero and drop out; one such row must not
    turn the other B - 1 readings into NaN), NaN only with none active, and the active fraction |A| / B is
    reported beside it: an entropy of 0.8 over every anchor and one over the 5% of anchors that carry any
    residual are different readings, and only the fraction tells them apart. Taken per direction like the
    entropy, over that direction's own anchors, and averaged -- the entropy over the directions with an active
    anchor at all (a direction with none has no reading to average in, so one side going quiet leaves the other's
    reading rather than NaN; NaN with neither), the fraction over both (_anchor_entropies).

    - Y, P_opt, R --- [B, B] as infonce_scale_grad_sums takes them: target distributions, the reachable optimum
      and the residual p* - y (closed-form on hard rows)
    - P_i2t, P_t2i -- [B, B] the image anchors' and the text anchors' predicted row distributions
      (softmax(logits) and softmax(logits.T))

    Returns [3, 3]: (pair, anchor, active) x (full, struct, res), float64 -- active the fraction of anchors the
    anchor entropy is the mean over.
    """
    i2t, t2i = (P_i2t - Y, P_i2t - P_opt, R), (P_t2i - Y, P_t2i - P_opt, R)  # per direction, rows = its anchors
    pair = torch.stack([_norm_entropy(0.5 * (M_i2t + M_t2i.T).flatten(), 0) for M_i2t, M_t2i in zip(i2t, t2i)])
    anchors = torch.stack([_anchor_entropies(M_i2t, M_t2i) for M_i2t, M_t2i in zip(i2t, t2i)])  # [3, (H, f)]
    return torch.stack([pair, anchors[:, 0], anchors[:, 1]])


def sim_grad_entropies_actual(grad_sim):
    """
    infonce_sim_grad_entropies' pair / anchor / active trio off the similarity gradient the towers ACTUALLY
    received: the retained sims' .grad after the backward (batch-diagnostics.sim-grad-sums; bf16 under mixed
    precision, read as it is), which carries every weight the loss does -- class-imbalance, focal, the blend
    coefficients, loss.unitless, block-res' correction -- where the analytic family reads the unweighted
    loss_raw gradient off the blended target distribution. The measurement beside the decomposition, as the scale
    figures' (actual) panel is beside their dscale ones.

    The pair entropy is the same construction as the analytic one, over the folded dL/dS. The anchor entropy
    is not quite: the analytic reads each anchor's own CE term's gradient row, per direction, before the two
    fold, and after the backward only the fold exists -- so here an anchor's row is what its similarity row
    (an image anchor) or column (a text anchor) received, the other direction's pushes on its candidates
    included. The active set and fraction are taken over those rows and columns alike.

    Returns {sim_grad_entropy_{pair,anchor,active}_actual: scalar}, one .cpu() sync.
    """
    G = grad_sim.detach().double()
    anchor = _anchor_entropies(G, G.T)  # rows and columns are active together or not at all: G is zero or it is not
    vals = torch.stack([_norm_entropy(G.flatten(), 0), anchor[0], anchor[1]]).cpu().tolist()
    return dict(zip(("sim_grad_entropy_pair_actual", "sim_grad_entropy_anchor_actual", "sim_grad_entropy_active_actual"), vals))


def infonce_kl_terms(Y, log_P, P_opt, R, E_ir):
    """
    One anchor direction's InfoNCE target-to-prediction divergence, decomposed through the reachable
    optimum p* = infonce_p_opt(Y, alpha):

        D_KL(y || p) = D_KL(y || p*) + D_KL(p* || p) + <y - p*, log(p* / p)>
                     =     E_ir      +      E_u      +        E_ur

    per anchor row, each averaged over the anchors. D_KL(y || p) is the direction's raw loss (the
    per-anchor CE) less the targets' entropy -- the part of the loss training can drive down. E_ir
    is the part no similarity geometry can remove at this alpha (the target lies outside the
    reachable set), E_u the part the model still could (its p is not p*), E_ur the cross term. All
    four are >= 0: the divergences by definition, E_ur because p is itself reachable -- with A the
    target mass the cap clips off, E_ur = A * (2 alpha - the mean log-ratio of p between the capped
    and the floored entries), and no two entries of p differ by more than 2 alpha in logit; it is
    zero iff p keeps every capped entry the full 2 alpha above every floored one, as p* does.

    - Y ------ [R, B] target distributions (rows = anchors; Y serves both directions, as in
               InfoNCECriterion)
    - log_P -- [R, B] the anchors' predicted log distributions (the row log-softmax of the
               direction's logits)
    - P_opt -- infonce_p_opt(Y, alpha)
    - R ------ [R, B] the residual p* - y, and
    - E_ir --- [R] D_KL(y || p*) per anchor: both passed in rather than built here, since on a hard
               binary target they have closed forms (infonce_hard_resid, infonce_hard_kl_ir) that
               their subtractions cannot reproduce at scale -- E_ir differences -H(y) against a
               cross-entropy equal to it to within exp(-2 alpha), and E_ur reads R. Only E_u and the
               total D_KL(y || p) difference quantities that stay apart, so they are taken here

    Returns [4]: the batch means of (D_KL(y || p), E_u, E_ir, E_ur).
    """
    log_P_opt = P_opt.log()
    neg_H = torch.xlogy(Y, Y).sum(dim=1)  # -H(y); 0 log 0 = 0
    kl = neg_H - (Y * log_P).sum(dim=1)
    E_u = (P_opt * (log_P_opt - log_P)).sum(dim=1)
    E_ur = -(R * (log_P_opt - log_P)).sum(dim=1)
    return torch.stack([kl.mean(), E_u.mean(), E_ir.mean(), E_ur.mean()])


def infonce_batch_stats(sim, targs, y, logits, logit_scale, clamp):
    """
    The InfoNCE loss's per-batch reachable-optimum (p* = infonce_p_opt) diagnostics, each taken over
    both anchor directions and averaged -- the loss is the mean of the two directions' CE:

    - the logit-scale gradient decomposition (the dscale_* and dlogscale_* learning-curve strips): infonce_scale_grad_sums, so the averaged full / all sum is d(loss_raw)/d(alpha), with
      the coherence ratio = |sum| / sum|.| taken on the averaged sums (the bidirectional gradient's own
      cancellation ratio, so ratio = |sum| / sum_abs holds across the reported series). The ratio is
      divided exactly, with sum_abs = 0 reading NaN rather than 0: a term whose every pair is zero has
      no cancellation to report, and the two must not be conflated -- sum_abs > 0 with sum = 0 is total
      cancellation, sum_abs = 0 is no pressure at all. An additive floor in the denominator would do
      worse than blur that case: the residual terms decay like exp(-2 alpha), so sum_abs reaches 1e-42
      by alpha 50 on targets whose rows sum to exactly 1, and any floor above it drags a perfectly
      coherent ratio = 1 down towards zero -- reading as total cancellation where there is none. Beside
      sum_abs (A, the magnitude per pair) sits row_abs (C = sum_i |sum_j .|, the magnitude per anchor:
      infonce_scale_grad_sums' third aggregate) with its own ratio_row = |sum| / row_abs, divided
      the same way. Bidirectionally the anchors are the image rows of the I2T terms AND the text rows
      of the T2I ones, 2B CE terms in all, each with its own row sum: C is taken within each
      direction over that direction's anchors and the two averaged, as the sums and A are -- never
      over a per-pair blend of the two directions, whose rows would mix one direction's anchors with
      the other's candidates -- so |sum| <= row_abs <= sum_abs, and with it ratio <= ratio_row, holds across
      the reported series. ratio reads all cancellation, ratio_row only that BETWEEN anchors; row_abs = 0
      under a sum_abs > 0 (every anchor's own pairs cancelling exactly) leaves nothing between them
      to report, hence NaN there too. alpha is the
      scale the logits carry, post-clamp, so the dscale family is the loss's pressure on that
      effective scale whether or not the parameter can follow it. The dlogscale family is the
      gradient of the log-scale parameter the model actually learns (logits.scalars.scale: the param is
      log(alpha_raw), and z = exp(min(log alpha_raw, ln 100)) * s under logits.scalars.scale.clamp, exp(log
      alpha_raw) * s without): d/d(log alpha_raw) = alpha * d/dscale per pair while the clamp is off
      or slack, so its sums are alpha times the dscale ones and its ratio / ratio_row, alpha cancelling in the
      ratio, equal the dscale ones; once the clamp holds (the raw parameter above ln 100, where clamp's
      backward blocks the gradient) the parameter's gradient is exactly zero however hard the loss
      pushes on the effective scale, so its sums all read zero and its ratios read NaN -- the parameter
      is under no pressure to cancel -- while dscale keeps reporting the pressure. The factor
      d(alpha)/d(log alpha_raw) is taken by autograd through the same clamp-then-exp path
      compute_logits applies, so exactly at the cap it goes whichever way the running torch's clamp
      backward breaks the tie (the gradient passes in 2.5 / 2.7, is blocked in 2.14).

      Under loss.xnce.block-res the loss carries a term cancelling the residual, which
      changes what the optimizer sees, not the decomposition reported here. On a LONE target the
      parameter then follows the struct entry exactly. On a loss blend of two it does NOT: this whole
      family is built from the blended distribution Y, while the loss blocks each term's own residual
      under its own coefficient, and p* is not linear in the target, so p*(sum_k w_k Y_k) is not
      sum_k w_k p*(Y_k) -- struct came out 0.69% off the parameter's gradient on an sp + mp blend at
      alpha 1. (The full entry stays exact there, the loss being affine in the target; under
      loss.unitless neither is, the coefficients then not summing to 1 while Y is renormalized -- a
      scale this family has never carried, block-res or not.) The exact reading of the
      intervention is dlogscale_correction, logged separately: the delta the parameter's gradient
      actually received (grad_after = grad_before + dlogscale_correction; zero under a held clamp or a
      frozen scale, as the parameter's own gradient is).

      The residual family (res, ures, ires, and the kl_ir / kl_ur strips below) is exp(-2 alpha)-small
      against quantities of order one, so how it is computed decides whether it survives at scale.
      The case is decided per row, off the row's own distribution Y (not the memberships, which are
      the blend's attribution masks and need not describe Y), and exactly -- a zero target and a
      nearly-zero one are different regimes. Three of the four are exact at any alpha: a hard binary
      row reads the closed forms (infonce_hard_resid, infonce_hard_kl_ir), and a graded row inside
      the reachable band has a residual of exactly zero, which infonce_p_opt's feasibility branch
      returns as exactly zero rather than as the solve's roundtrip. The fourth -- a graded row OUTSIDE the band, i.e. tax /
      phylo under the linear tsm, whose zeros put it there -- is still the plain p* - y, and above the
      alpha where its residual falls under a float64 ulp of Y that difference is the solve's own noise:
      it floors at ~1e-15 instead of decaying, with a sign that is not meaningful. There is no patch
      for it here, the information being gone from lam (known only to ulp(log lam) ~ 2 alpha * 2^-52)
      before any subtraction. (Not for want of a stable form: with the floor / interior / cap sets
      F / I / C in hand, a cap entry's residual is [m_F - y_j |F| r + sum_{k in C} (y_k - y_j)] /
      (|F| r + |C|), m_F the floor entries' target mass and r = exp(-2 alpha) -- it reduces to
      infonce_hard_resid on a hard row -- and E_ir is -sum_j y_j log1p(R_j / y_j). What the solve
      cannot supply is the SETS: its lam is too coarse to say which near-equal entries the cap holds,
      so the form needs an active-set iteration with a KKT check behind it, which this is not.) Such
      a row can read as a noise floor, as an exact zero, or as a perfectly plausible number, so the
      value is never evidence of its own reliability. Which path computed each row is therefore
      reported alongside -- resid_paths, the batch's row fractions [hard closed form, feasible exact
      zero, subtracted / numerically unvalidated] -- and the curves mark EVERY batch with a non-zero
      third fraction as unvalidated, whatever it reads (utils.report._RESID_UNVALIDATED). No magnitude test
      can stand in for that: the natural one, the term against the full gradient's magnitude, scales
      with a quantity that shrinks as the model fits while the subtraction's error (set by the
      order-one entries of p* and y) does not, so it passes exactly the batches it should catch. An
      exact zero, a tiny but exactly computed residual and an unvalidated difference are three
      different things, and only provenance tells them apart.
    - the KL decomposition (the kl* strips): infonce_kl_terms, D_KL(y || p) = E_ir + E_u + E_ur
      per anchor, batch-meaned.
    - the similarity-level gradient's concentration (the sim_grad_entropy strips): infonce_sim_grad_entropies, the
      normalized Shannon entropy of |dL/dS| over the batch's pairs and per anchor row (each direction over its own
      anchors that carry any gradient mass, the two averaged, with the fraction of anchors that did beside it), for
      the full gradient and its structural / residual parts. Its residual entries read the same R as the residual
      family above, so they carry the same provenance (resid_paths).
    - the row-wise target-implied scale bounds (the scale panels' red lines): for row i, the smallest
      alpha whose logit range alpha * S over S in [-1, 1] spans Y_i as optimal logits log(Y_i) (up to
      a constant), 0.5 * log(max_j Y_ij / min_j Y_ij), reported as its min / mean / max over rows.
      Softmax feasibility is row-wise, so the batch's requirement is the max (a global max(Y) / min(Y)
      would pair extremes from different rows and overstate it); a row holding a zero sits at
      infinity. One statistic for both directions, which train against Y's rows alike. The
      log_scale_req_* trio is that same trio in the units the logscale panel plots: the log of each,
      not the reductions retaken over log(scale_req). The two figures show one quantity under a
      monotone change of variable, so a line either figure draws must be the other's under the same
      map, or the same batch crosses its bound in one panel and not the other -- min and max commute
      with log and would agree either way, but the mean does not: mean(log(scale_req)) is the log of
      the rows' geometric mean, which Jensen puts strictly below log(mean(scale_req)) wherever the
      rows differ, so alpha sitting between the two means would read as clearing the requirement on
      the logscale panel while the scale panel still showed it short.

    Y's rows are renormalized before any of it, the reachable-set solve needing sum(p*) = 1 to be the
    constraint it says it is. InfoNCECriterion._tsm already hands this path a float64 Y whose rows sum to
    1 to ~1e-16, so the correction is nil there; it is the guard for a float32 Y, whose rows sum to 1 only
    to ~1e-8. Left un-renormalized, that deficit is made up by lifting the floor lam, and the lift reports
    as residual -- sum|p* - y| comes out at the row-sum deficit itself, some 7 orders above the true
    residual at large alpha, where it decays like exp(-2 alpha). The correction sits below a float32 ulp,
    so it is inert for the loss itself, whose CE needs no normalized target.

    - sim, targs, y, logits -- the batch's BxB S, Q (the blended target matrix), Y (the blended target
      distribution) and logits (first branch), as passed to sim_targ_batch_stats
    - logit_scale ---------- the log logit-scale parameter, raw (pre-clamp) and detached
    - clamp ---------------- logits.scalars.scale.clamp: whether compute_logits caps the parameter at ln(100)

    Returns {{dscale,dlogscale}_{sum,sum_abs,ratio,row_abs,ratio_row}_{full,struct,res,ures,ires}: [all, pos, neg]} plus
    {kl, kl_u, kl_ir, kl_ur: scalar}, {{scale_req,log_scale_req}_{min,mean,max}: scalar} and
    {resid_paths: [hard, feasible, subtracted]} (row fractions, summing to 1) and
    {sim_grad_entropy_{pair,anchor,active}_{full,struct,res}: scalar}; the reductions are stacked
    so the device->host transfer is a single .cpu() sync.
    """
    with torch.no_grad():
        S, Q, Y, Z = (t.detach().double() for t in (sim, targs, y, logits))
        Y = Y / Y.sum(dim=1, keepdim=True)  # rows to 1 in float64; see the renormalization note above
        alpha, dscale_dlog = _scale_and_jac(logit_scale, clamp, S.device)
        # the residual and the irreducible divergence per ROW by what that row's own target is
        # (infonce_resid: a hard binary row's closed forms, a feasible row's exact zero, the subtraction
        # for the rest), and which of the three computed each row, reported (resid_paths) so a reader --
        # and the curve shading -- can tell an exact zero, a small but exactly computed value and an
        # unvalidated difference apart instead of guessing from the magnitude
        R, P_opt, hard, feasible = infonce_resid(Y, alpha)
        S_opt = infonce_s_opt(P_opt, alpha)  # one geometry for both directions, as p* is
        E_ir = torch.where(hard, infonce_hard_kl_ir(Y > 0, alpha),
                           torch.xlogy(Y, Y).sum(dim=1) - (Y * P_opt.log()).sum(dim=1))
        paths = torch.stack([hard, feasible, ~(hard | feasible)]).double().mean(dim=1)  # row fractions
        log_P_i2t, log_P_t2i = torch.log_softmax(Z, dim=1), torch.log_softmax(Z.T, dim=1)
        P_i2t, P_t2i = log_P_i2t.exp(), log_P_t2i.exp()
        sums = 0.5 * (infonce_scale_grad_sums(S, Q, Y, P_i2t, P_opt, S_opt, R)
                      + infonce_scale_grad_sums(S.T, Q.T, Y, P_t2i, P_opt, S_opt, R))
        kl = 0.5 * (infonce_kl_terms(Y, log_P_i2t, P_opt, R, E_ir)
                    + infonce_kl_terms(Y, log_P_t2i, P_opt, R, E_ir))
        entropies = infonce_sim_grad_entropies(Y, P_i2t, P_t2i, P_opt, R)  # [3, 3]
        scale_req = 0.5 * torch.log(Y.amax(1) / Y.amin(1))  # per row
        reqs = torch.stack([scale_req.min(), scale_req.mean(), scale_req.max()])
        return _infonce_stats_dict(sums, dscale_dlog, kl, reqs, paths, entropies)


def _scale_and_jac(logit_scale, clamp, device):
    """
    The scale the logits carry and its derivative in the raw parameter, d(alpha)/d(log alpha_raw), both
    detached float64 -- by autograd through the clamp-then-exp path compute_logits takes: alpha while the clamp
    is slack, zero once it holds (its backward blocks the gradient above the cap). `logit_scale` the raw
    log-scale parameter; callable under no_grad.
    """
    with torch.enable_grad():
        log_alpha = torch.as_tensor(logit_scale, device=device).detach().requires_grad_(True)
        alpha = (log_alpha.clamp(max=math.log(100)) if clamp else log_alpha).exp()
        (dscale_dlog,) = torch.autograd.grad(alpha, log_alpha)
    return alpha.detach().double(), dscale_dlog.double()


def _infonce_stats_dict(sums, dscale_dlog, kl, reqs, paths, entropies):
    """
    infonce_batch_stats' returned dict from the batch's aggregates -- apart so the tiled path
    (_InfoNCEStatsAccum) can build it from the same aggregates streamed over the loss tiles: `sums` [3, 5, 3] the
    two directions' averaged infonce_scale_grad_sums, `dscale_dlog` d(alpha)/d(log alpha_raw), `kl` [4] the
    directions' averaged infonce_kl_terms, `reqs` [3] the rows' scale_req (min, mean, max), `paths` [3] the
    resid_paths row fractions, `entropies` [3, 3] infonce_sim_grad_entropies'. The ratios are taken here, off
    the aggregates, and the reductions stacked so the device->host transfer is a single .cpu() sync.
    """
    with torch.no_grad():
        bounds = torch.cat([reqs, reqs.log()])  # the logscale panel's lines are the scale ones' logs
        families = []
        for G, A, C in (sums, dscale_dlog * sums):  # d/dscale, then d/d(log alpha_raw)
            ratio, ratio_row = (torch.where(D > 0, G.abs() / D, torch.nan) for D in (A, C))  # NaN: no pressure, no ratio
            families.append(torch.stack([G, A, ratio, C, ratio_row]))
        grad = torch.stack(families)  # [2, 5, 5, 3]
        packed = torch.cat([grad.flatten(), kl, bounds, paths, entropies.flatten()]).cpu()
        grad_vals, kl_vals, bound_vals, path_vals, entropy_vals = packed.split(
            [grad.numel(), kl.numel(), bounds.numel(), paths.numel(), entropies.numel()])
        vals = grad_vals.view_as(grad).tolist()
        kl_vals, bound_vals, path_vals = kl_vals.tolist(), bound_vals.tolist(), path_vals.tolist()
        entropy_vals = entropy_vals.view_as(entropies).tolist()
    return {
        **{
            f"{prefix}_{agg}_{comp}": vals[f][a][c]
            for f, prefix in enumerate(("dscale", "dlogscale"))
            for a, agg in enumerate(("sum", "sum_abs", "ratio", "row_abs", "ratio_row"))
            for c, comp in enumerate(("full", "struct", "res", "ures", "ires"))
        },
        **dict(zip(("kl", "kl_u", "kl_ir", "kl_ur"), kl_vals)),
        **dict(zip(("scale_req_min", "scale_req_mean", "scale_req_max",
                    "log_scale_req_min", "log_scale_req_mean", "log_scale_req_max"), bound_vals)),
        "resid_paths": path_vals,
        **{
            f"sim_grad_entropy_{level}_{comp}": entropy_vals[l][c]
            for l, level in enumerate(("pair", "anchor", "active"))
            for c, comp in enumerate(("full", "struct", "res"))
        },
    }


class _SimTargStatsAccum:
    """
    Streams the batch's sim/target/probability distribution stats over the loss tiles so the chunked
    path can report the same batch_stats keys as sim_targ_batch_stats without holding
    the full BxB matrices. sim/targ min/max/mean are exact. Similarities, targets and probabilities
    are also summarized as histograms of `hist_bins_spq` bins (reporting.learning-curves.hist-bins.spq), which stream
    exactly -- counts just add across tiles and ranks. The mean hard-pair similarity margins (sim_margin*, one entry per hpsm_kappas
    value) are exact too: a margin is a softmax-weighted mean along its anchor's whole row, so each
    direction is read off the tile that holds its anchors as rows -- I2T off the image-anchor tile, T2I off
    the text-anchor one (the t2i frame: text rows x all images, against the same target rows, Q being
    symmetric) -- and the per-row margins just sum across tiles and ranks, at any kappa. (A text anchor's
    weights are NOT streamed per column of the image-anchor tiles: across tiles that needs a shift fixed
    in advance, and under one that cannot overflow, exp(-kappa (s + 1)), they underflow float64 from
    kappa ~ 300 -- the margin then reads 0 / 0.) p_hist is reported for a BCE-family loss alone (`p_hist`;
    sim_targ_batch_stats on why), whose tiles pass their logits.
    """
    _FIELDS = ("sim", "targ")
    _HIST_FIELDS = {"sim": (-1.0, 1.0), "targ": (0.0, 1.0), "p": (0.0, 1.0)}  # field -> the range its bins span

    def __init__(self, device, hpsm_kappas, hist_bins_spq, B, p_hist=True):
        self.hist_fields = {f: span for f, span in self._HIST_FIELDS.items() if p_hist or f != "p"}
        self.mins = {f: torch.tensor(float("inf"), device=device) for f in self._FIELDS}
        self.maxs = {f: torch.tensor(float("-inf"), device=device) for f in self._FIELDS}
        self.sums = {f: torch.zeros((), dtype=torch.float64, device=device) for f in self._FIELDS}
        self.hists = {f: torch.zeros(hist_bins_spq, dtype=torch.float64, device=device) for f in self.hist_fields}
        self.hist_bins_spq = hist_bins_spq
        self.count = 0
        self.kappas = hpsm_kappas
        self.B = B
        self.margin_sums = torch.zeros(2, len(hpsm_kappas), dtype=torch.float64, device=device)  # (I2T, T2I) per-row margins, summed

    def update(self, sim_tile, sim_tile_t2i, targs_tile, logits_tile=None):
        """One block of anchors: `sim_tile` their image-anchor tile (img rows x all txt), which the sim point
        stats and histogram read, `sim_tile_t2i` their text-anchor one (txt rows x all img), read by the T2I
        margins alone, `targs_tile` the rows' blended memberships (serving both), `logits_tile` the
        image-anchor tile's logits (p_hist)."""
        tiles = {
            "sim": sim_tile.reshape(-1).float(),
            "targ": targs_tile.reshape(-1).float(),
        }
        if "p" in self.hist_fields:
            tiles["p"] = logits_tile.reshape(-1).float().sigmoid()
        for field in self._FIELDS:
            vals = tiles[field]
            self.mins[field] = torch.minimum(self.mins[field], vals.min())
            self.maxs[field] = torch.maximum(self.maxs[field], vals.max())
            self.sums[field] += vals.double().sum()
        for field, (lo, hi) in self.hist_fields.items():
            # clamped: histc drops what falls outside its range, and a cosine can round an ulp past +-1
            self.hists[field] += torch.histc(tiles[field].clamp(lo, hi), bins=self.hist_bins_spq, min=lo, max=hi).double()
        self.count += tiles["sim"].numel()
        # each direction's anchors are the rows of its own tile, both against the rows' targets (Q is symmetric,
        # so the text anchors' Q.T rows are Q's)
        Q = targs_tile.float()
        self.margin_sums += torch.stack([
            torch.stack([hard_pair_similarity_margin(S, Q, kappa).double().sum() for kappa in self.kappas])
            for S in (sim_tile.float(), sim_tile_t2i.float())
        ])

    def finalize(self, world_size):
        mins = dict(self.mins)
        maxs = dict(self.maxs)
        sums = dict(self.sums)
        hists = dict(self.hists)
        count = self.count
        margin_sums = self.margin_sums
        if world_size > 1:  # fold per-band partials; the bands partition the BxB rows exactly
            ext = torch.stack([*(-mins[f] for f in self._FIELDS), *(maxs[f] for f in self._FIELDS)])
            dist.all_reduce(ext, op=dist.ReduceOp.MAX)
            mins = {f: -ext[i] for i, f in enumerate(self._FIELDS)}
            maxs = {f: ext[len(self._FIELDS) + i] for i, f in enumerate(self._FIELDS)}
            # the scalar sums and margin accumulators ride along with every histogram's bins in one collective
            parts = [torch.stack([sums[f] for f in self._FIELDS]), margin_sums.flatten(),
                     *(hists[f] for f in self.hist_fields)]
            packed = torch.cat(parts)
            dist.all_reduce(packed)
            sums_v, margin_flat, *hists_v = torch.split(packed, [p.numel() for p in parts])
            sums = {f: sums_v[i] for i, f in enumerate(self._FIELDS)}
            margin_sums = margin_flat.view_as(margin_sums)
            hists = dict(zip(self.hist_fields, hists_v))
            count *= world_size  # equal bands -> equal per-rank counts
        stats = {}
        for field in self._FIELDS:
            stats[f"{field}_min"] = mins[field].item()
            stats[f"{field}_max"] = maxs[field].item()
            stats[f"{field}_mean"] = (sums[field] / count).item()
        for field in self.hist_fields:
            stats[f"{field}_hist"] = (hists[field] / hists[field].sum()).tolist()
        i2t, t2i = margin_sums / self.B
        stats["sim_margin_i2t"] = i2t.tolist()
        stats["sim_margin_t2i"] = t2i.tolist()
        stats["sim_margin"] = (0.5 * (i2t + t2i)).tolist()
        return stats


def _crit_block_weight_bce(crit, logits_f, targs, class_encs_rows, class_encs_cols, B, consts):
    """
    For one criterion and one [C, B] row-block: the aggregated per-pair weight W (differentiable via the
    focal factor) and the raw BCE matrix. `consts` carries the precomputed detached global scalars
    (cls_imb_mean, dsmr_mass); a None entry means that normalizer is off. Mirrors the
    train-mode weighting of BCECriterion.__call__ tile-by-tile via the shared _dsmr_weight.
    """
    cfg_wting = crit.cfg["wting"]

    W_ci = compute_cls_imb_wts(
        cfg_wting["cls-imb"], 
        crit.counts, 
        class_encs_rows, 
        crit.wting_dim,
        crit.wt_mean, 
        crit.batch_size, 
        class_encs_cols=class_encs_cols
    )
    if consts["cls_imb_mean"] is not None:
        W_ci = W_ci / consts["cls_imb_mean"]

    W_foc = crit._focal_2d(logits_f, targs)

    W = W_ci * W_foc
    if cfg_wting["bce"]["dsmr"]:
        W = W * _dsmr_weight(targs, *consts["dsmr_mass"], B)

    bce = F.binary_cross_entropy_with_logits(logits_f, targs, reduction="none")

    return W, bce

def _bif_branches(img, txt):
    """
    The two bifurcated branches as (rows_live, cols) frames: i2t = (img rows, detached txt), t2i =
    (txt rows, detached img). Each branch's tile grads flow into its live rows only -- the tiled
    analogue of the full-batch opposite-tower detaches (_loss_full_batch).
    """
    return ((img, txt.detach()), (txt, img.detach()))

def _bif_block_invariants(crit, targs, B):
    """
    Branch-invariant per-block weighting factors (Y symmetric, so both branch frames share them,
    as the full-batch path computes them once): the row-wise DSMR weights and the targ-mass-neut
    row masses; None when the corresponding toggle is off.
    """
    W_dsmr = _dsmr_weight_rows(targs, B) if crit.cfg["wting"]["bce"]["dsmr"] else None
    neut_mass = targs.sum(dim=1) if crit.cfg["bce"]["targ-mass-neut"] else None
    return W_dsmr, neut_mass

def _bif_block_num_raw(crit, logits_f, targs, w_rows, W_dsmr, neut_mass):
    """
    For one bifurcated-branch [C, B] row-block (rows = the branch's anchors): the branch's weighted
    per-anchor loss sum `num` and the raw BCE matrix. Mirrors the train-mode weighting of
    BifurcatedBCECriterion.__call__ tile-by-tile: 1D per-anchor row weights `w_rows` (the consts'
    precomputed normalized w_ci, sliced to this block), focal, and the precomputed block invariants
    (_bif_block_invariants).
    """
    W = w_rows[:, None] * crit._focal_2d(logits_f, targs)
    if W_dsmr is not None:
        W = W * W_dsmr
    bce = F.binary_cross_entropy_with_logits(logits_f, targs, reduction="none")
    num_rows = (W * bce).sum(dim=1)
    if neut_mass is not None:
        num_rows = num_rows / neut_mass
    return num_rows.sum(), bce

def n_scalar_pairs(crit):
    """The logit-scalar pairs the criterion's logits are built on: one per loss term under separate logit
    scalars (Criterion.sep_scalars; pair g is compute_logits' secondary=bool(g)), else the one shared."""
    return len(crit.targ_specs) if crit.sep_scalars else 1

def _crit_block_logits_f(crit, rows, cols, compute_logits, center, center_globals, half_live=False):
    """
    [C, B] similarity tile and its float32 logits tiles for the criterion (its sim_type + logit
    scale/bias) -- one logits tile per logit-scalar pair (n_scalar_pairs): the one shared pair's, or
    under separate logit scalars each loss term's own (compute_logits' secondary), all on the one sim
    tile. `rows`/`cols` are the tile's anchor rows and full column embeddings -- (img rows, txt)
    non-bifurcated; a bifurcated branch passes its own (rows_live, cols) frame (_bif_branches) with
    half_live=True so the un-halved branch sum carries 1x logit scale/bias grads.

    `center`/`center_globals` (one per scalar pair) are passed through to compute_logits: the chunked
    sweeps supply the full-batch quantity (in-graph global sim mean for "sim"; detached full-batch
    incoming-grad mean for grad-proj/grad-proj2) so tiles reproduce full-batch centering exactly, never
    the per-tile mean.
    """
    sim_block = compute_sim(rows, cols, crit.cfg["sim"])
    clamp = crit.cfg["logits"]["scalars"]["scale"]["clamp"]
    logits_blocks = [
        compute_logits(sim_block, clamp, center, center_global=center_global, half_live=half_live, secondary=bool(g)).float()
        for g, center_global in enumerate(center_globals)
    ]
    return sim_block, logits_blocks

def _precompute_crit_consts(crit, terms, class_encs_b, B, chunk_size, device, lo, hi, world_size):
    """
    Detached global constants for the criterion (see module header), one consts dict per loss term. For
    bce, cls_imb_mean (mean of W_ci, shared by the terms) and the term's dsmr_mass are embedding-free;
    for bif-bce the consts are just the full normalized 1D per-anchor weight vector (O(B), built outright
    -- its cls-imb.norm mean is over B values, and row-wise DSMR needs no global mass), so the consts
    dicts are structurally distinct and a bif crit can never reach the 2D _crit_block_weight_bce. The
    sweeps cover only this rank's row-band [lo, hi); the partial sums are all-reduced so every rank
    derives identical constants.
    `terms` are the loss terms' (weight, spec_fns) pairs (loss_term_spec_fns), a term's spec_fns read by
    its DSMR mass.
    Returns the terms' consts dicts for _crit_block_weight_bce / _bif_block_num_raw.
    """
    cfg_w = crit.cfg["wting"]

    if crit.bifurcated:
        # full [B] per-anchor weight vector, incl. the cls-imb.norm batch-mean division -- exactly
        # as BifurcatedBCECriterion.__call__ computes it (rank-identical, no collective)
        w_ci = compute_cls_imb_wts(cfg_w["cls-imb"], crit.counts, class_encs_b, crit.wting_dim, crit.wt_mean, crit.batch_size)
        if cfg_w["cls-imb"]["norm"]:
            w_ci = w_ci / w_ci.mean()
        return [{"w_ci": w_ci} for _ in terms]

    cls_imb_mean = None
    if cfg_w["cls-imb"]["norm"]:  # mean of W_ci over BxB -- embedding-free, tiled to stay O(C*B)
        s = torch.zeros((), dtype=torch.float64, device=device)
        for rs in range(lo, hi, chunk_size):
            W_ci = compute_cls_imb_wts(cfg_w["cls-imb"], crit.counts, class_encs_b[rs:rs + chunk_size],
                                       crit.wting_dim, crit.wt_mean, crit.batch_size, class_encs_cols=class_encs_b)
            s += W_ci.double().sum()
        if world_size > 1:
            dist.all_reduce(s)
        cls_imb_mean = (s / (B * B)).float()

    return [
        {"cls_imb_mean": cls_imb_mean,
         "dsmr_mass": bce_dsmr_mass(term_spec_fns, class_encs_b, B, chunk_size, lo, hi, world_size) if cfg_w["bce"]["dsmr"] else None}
        for _, term_spec_fns in terms
    ]

def _block_term_nums(crit, logits_fs, term_blocks, term_invs, consts_list, rs, re, class_encs_b, B):
    """
    For one block's [C, B] logits tiles over rows rs:re (_crit_block_logits_f; a bifurcated branch's tiles
    in its own anchor frame): each loss term's weighted loss numerator and detached raw BCE sum against
    the term's target tile -- on the term's own logits tile under separate logit scalars, else the one
    shared -- under the term's consts and -- bifurcated -- its block invariants (_bif_block_invariants).
    """
    nums, raws = [], []
    logits_terms = logits_fs if crit.sep_scalars else logits_fs * len(term_blocks)
    for logits_f, targs, invs, consts in zip(logits_terms, term_blocks, term_invs, consts_list):
        if crit.bifurcated:
            num, bce = _bif_block_num_raw(crit, logits_f, targs, consts["w_ci"][rs:re], *invs)
        else:
            W, bce = _crit_block_weight_bce(crit, logits_f, targs, class_encs_b[rs:re], class_encs_b, B, consts)
            num = (W * bce).sum()
        nums.append(num)
        raws.append(bce.sum().detach().double())
    return nums, raws

def _term_loss_values(crit, img, txt, term_fns, consts_list, class_encs_b, B, compute_logits, chunk_size,
                      autocast_ctx, lo, hi, world_size, device):
    """
    loss.unitless: each loss term's full weighted loss L_k, detached -- the magnitudes term_coeffs
    normalizes by, which the grad sweep needs before its first tile. A no_grad band sweep of the forward
    (one logits tile per block / branch serves every term sharing its scalars), all-reduced across bands. "sim" centering is
    reproduced through the full-batch sim mean (the cos mean factorization -- the same value in every
    branch frame); grad-proj* leave the forward untouched.
    """
    center = crit.cfg["logits"]["bce"]["center"]
    branches = _bif_branches(img, txt) if crit.bifurcated else ((img, txt),)
    sums = torch.zeros(len(term_fns), dtype=torch.float64, device=device)
    with torch.no_grad():
        cgs = [torch.dot(img.mean(0), txt.mean(0)) if center == "sim" else None] * n_scalar_pairs(crit)
        for rs in range(lo, hi, chunk_size):
            re = rs + chunk_size
            with autocast_ctx():
                term_blocks = [term_fn(rs, re) for term_fn in term_fns]
                term_invs = [_bif_block_invariants(crit, targs, B) if crit.bifurcated else None for targs in term_blocks]
                for rows_live, cols in branches:
                    _, logits_fs = _crit_block_logits_f(crit, rows_live[rs:re], cols, compute_logits, center, cgs, half_live=crit.bifurcated)
                    nums, _ = _block_term_nums(crit, logits_fs, term_blocks, term_invs, consts_list, rs, re, class_encs_b, B)
                    sums += torch.stack(nums).double()
    if world_size > 1:
        dist.all_reduce(sums)
    return list((sums / B).float())

def _crit_center_grad_mean(crit, img, txt, term_fns, coeffs, class_encs_b, B, consts_list,
                           compute_logits, chunk_size, autocast_ctx, lo, hi, world_size, device):
    """
    grad-proj/grad-proj2: the detached full-batch mean of the incoming gradient at the criterion's
    projection node, so every tile of the grad sweep subtracts the same constant the full-batch
    _ZeroSumGrad projection would (a per-tile mean would be wrong). Sweeps this rank's band with
    tile-local autograd (the sim tile as leaf, embeddings detached: graphs stay O(C*B), no param
    .grad touched) over the blended loss -- the terms' numerators under their blend coefficients
    `coeffs` (Criterion.term_coeffs) -- which captures the focal-weight gradient terms exactly; band
    partials are all-reduced. Returns the constant at the node the mode projects: the sim node for grad-proj
    (e^t folded in by autograd), the scaled-sim node for grad-proj2 (the post-clamp e^t divided
    back out, recovered as a probe gradient through compute_logits -- half_live changes no values
    and no dL/dsim, so the plain probe holds for bifurcated branches too).

    One constant per logit-scalar pair (n_scalar_pairs), returned as a list: every compute_logits call
    projects at its own node, which under separate logit scalars sees only its own term's incoming grad
    (under grad-proj2 at its own e^t). A bifurcated criterion gets a per-branch (i2t, t2i) tuple instead
    of a scalar: each branch's projection node sees only its own incoming grad (the branches join only
    at the scalar loss), and the two frames' grad means differ under per-anchor row weighting, so a
    shared constant would be silently wrong.
    """
    clamp = crit.cfg["logits"]["scalars"]["scale"]["clamp"]
    branches = _bif_branches(img, txt) if crit.bifurcated else ((img, txt),)
    n_pairs = n_scalar_pairs(crit)
    g_sums = torch.zeros(n_pairs, len(branches), dtype=torch.float64, device=device)
    for rs in range(lo, hi, chunk_size):
        re = rs + chunk_size
        tile_losses, sim_leaves = [], []
        with autocast_ctx():
            term_blocks = [term_fn(rs, re) for term_fn in term_fns]
            term_invs = [_bif_block_invariants(crit, targs, B) if crit.bifurcated else None for targs in term_blocks]
            for rows_live, cols in branches:
                # float32 leaf: the projection node sits AFTER compute_logits' own float32 cast of the sims, so a
                # bf16 leaf (what compute_sim returns under autocast) would hand back that node's gradient
                # rounded to bf16 through the cast's backward -- the mean of the rounded grads, not the node's
                sim_leaf = compute_sim(rows_live[rs:re].detach(), cols.detach(), crit.cfg["sim"]).float().requires_grad_(True)
                logits_fs = [compute_logits(sim_leaf, clamp, None, secondary=bool(g)).float() for g in range(n_pairs)]
                nums, _ = _block_term_nums(crit, logits_fs, term_blocks, term_invs, consts_list, rs, re, class_encs_b, B)
                wnums = [c * num / B for c, num in zip(coeffs, nums)]
                tile_losses.append(wnums if crit.sep_scalars else [sum(wnums)])  # the loss through each pair's logits
                sim_leaves.append(sim_leaf)
        for j, (pair_losses, sim_leaf) in enumerate(zip(tile_losses, sim_leaves)):
            for g, pair_loss in enumerate(pair_losses):
                g_sums[g, j] += torch.autograd.grad(pair_loss, sim_leaf)[0].double().sum()
    if world_size > 1:
        dist.all_reduce(g_sums)
    cs = (g_sums / (B * B)).float()  # mean incoming grad at the sim node(s)
    if crit.cfg["logits"]["bce"]["center"] == "grad-proj2":
        # the scaled-sim node's grad = (sim node's grad) / e^t; recover each pair's post-clamp e^t as a probe gradient
        for g in range(n_pairs):
            probe = torch.zeros(1, 1, device=device, requires_grad=True)
            e_det = torch.autograd.grad(compute_logits(probe, clamp, None, secondary=bool(g)).sum(), probe)[0].reshape(()).detach()
            cs[g] = cs[g] / e_det
    cs = cs.detach()
    return [tuple(cs_g) if crit.bifurcated else cs_g[0] for cs_g in cs]

def _gsum_hook(acc):
    """Tensor backward hook accumulating the incoming grad's sum into `acc`. Returns None so the
    gradient itself passes through untouched (a non-None return would replace it)."""
    def hook(g):
        acc.add_(g.double().sum())
    return hook

def _row_band(B, chunk_size, rank, world_size):
    """
    This rank's row-band [lo, hi) of the BxB loss matrix under the tiled loss's sharding: the rows split into
    world_size equal bands of whole chunk_size-row blocks -- checked, since ragged bands would silently
    double-count rows across ranks (wrong gradients, no error).
    """
    b = B // world_size
    if b * world_size != B or b % chunk_size != 0:
        raise ValueError(
            f"global batch ({B}) must split into world_size ({world_size}) equal row-bands, each an exact "
            f"multiple of hardware.loss-chunk-size ({chunk_size}); got band size {b}"
        )
    return rank * b, (rank + 1) * b

def chunked_bce_loss_backward(img, txt, class_encs_b, targ_data_b, crit, compute_logits, chunk_size, mixed_prec,
                              device, rank, world_size, sim_grad_sums=True, sim_targ_stats=True, hpsm_kappas=(0.0,),
                              *, hist_bins_spq):
    """
    Tiled + row-band-sharded global-batch BCE-family loss + backward (GradCache-style representation
    gradients). Computes the exact same weighted loss and gradients as the full-batch path
    (BCECriterion.__call__ / BifurcatedBCECriterion.__call__ via _global_batch_loss) over the full BxB
    matrix, but never materializes it and shares the work across ranks: the BxB rows split into
    world_size equal bands (SigLIP-style decomposition), this rank sums only its band [rank*b, (rank+1)*b)
    over row-blocks of C x B (b an exact multiple of C = chunk_size), and each block's gradient is
    backpropagated into the embedding leaves as computed, so peak VRAM is O(C*B) and per-rank compute is
    O(B^2/world_size). The loss/raw totals and batch stats are all-reduced, so every rank returns
    identical full-batch values; the leaves' .grad hold this band's PARTIAL dL/dembs, which sum to the
    full gradient across ranks (the caller completes them -- see batch_step_chunked). Exact up to
    floating-point summation order.

    The loss is the criterion's blend of loss terms (loss_term_spec_fns, the tiled Criterion.loss_terms):
    under loss.blend.type targ the one loss against the blended target tiles (blend_targ_block_fn: sum_k
    w_k Q_k over the live target specs, as the full-batch targ_memb / targ_dist), under loss.blend.type
    loss each spec's own loss weighted w_k -- every term on the block's one logits tile, or each on its
    own scalar pair's tile under separate logit scalars (Criterion.sep_scalars). All
    cross-tile-coupled normalizers are precomputed detached constants (_precompute_crit_consts, and under
    loss.unitless the terms' loss magnitudes -- _term_loss_values), so the backward is single-pass.

    - img, txt --------- detached [B, D] embedding leaves (requires_grad); receive band-partial dL/dembs
                         in their .grad. A bifurcated criterion sweeps two branch tiles per block
                         (module header), routing each branch's grads into one leaf.
    - crit ------------- the BCECriterion / BifurcatedBCECriterion.
    - compute_logits --- VLMWrapper.compute_logits(sim, clamp, center, center_global, half_live, secondary)
                         -> logits tile; center_global carries the precomputed full-batch centering
                         quantity (module header) so tiled centering is exact, secondary selects the
                         second logit-scalar pair (separate logit scalars: one logits tile per loss term).
    - rank, world_size - this rank's band index / number of bands (1 -> unsharded full sweep).
    - sim_grad_sums ----- False skips the sim-grad-sum hooks and returns grad_sum_sim None.
    - sim_targ_stats ---- False skips the per-tile stats accumulation -- for a non-bifurcated criterion the
                         text-anchor sim tile (txt rows x all img, no grad) it builds per block for the T2I
                         hard-pair margins included -- and returns batch_stats None.
    - hpsm_kappas ------- kappa values the sim_margin* stats are reported at (one entry each).
    - hist_bins_spq ----- bins of the *_hist stats (reporting.learning-curves.hist-bins.spq).

    Returns (loss, loss_raw, batch_stats, grad_sum_sim), all detached; gradients left in the leaves' /
    params' .grad. grad_sum_sim = sum(dL/dsim), the full-batch sum accumulated tile-by-tile via backward
    hooks (all-reduced across bands) -- the same value the full-batch path reads off the retained sim
    grads.
    """
    B = img.size(0)
    lo, hi = _row_band(B, chunk_size, rank, world_size)

    def autocast_ctx():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16) if mixed_prec else nullcontext()

    center = crit.cfg["logits"]["bce"]["center"]
    # config rejects this combo too (TrainConfig); guard direct callers against a silently-wrong tile mean
    assert not (center == "sim" and crit.cfg["sim"] != "cos"), "center: sim under chunking requires cos sim"

    terms = loss_term_spec_fns(crit, make_targ_block_fns(crit, class_encs_b, targ_data_b, B, device))
    term_ws = [w for w, _ in terms]
    term_fns = [blend_targ_block_fn(term_spec_fns) for _, term_spec_fns in terms]
    consts_list = _precompute_crit_consts(crit, terms, class_encs_b, B, chunk_size, device, lo, hi, world_size)
    L_values = (
        _term_loss_values(crit, img, txt, term_fns, consts_list, class_encs_b, B, compute_logits, chunk_size,
                          autocast_ctx, lo, hi, world_size, device)
        if crit.cfg["unitless"] else None
    )
    coeffs = crit.term_coeffs(term_ws, L_values)

    # grad-proj*: the detached full-batch incoming-grad mean -- the constant every tile of the grad sweep
    # subtracts in place of the full path's g.mean() (_ZeroSumGradConst)
    center_const = (
        _crit_center_grad_mean(crit, img, txt, term_fns, coeffs, class_encs_b, B, consts_list, compute_logits,
                               chunk_size, autocast_ctx, lo, hi, world_size, device)
        if center in ("grad-proj", "grad-proj2") else None
    )

    # sim-grad-sum metric (learning-curve strip): accumulated tile-by-tile via backward hooks. Under
    # "sim" centering part of the full-path dL/dsim routes through the global mean, which here lives
    # on the leaves and bypasses the tiles -- a hook on the in-graph mean captures it (dm/dsim sums
    # to exactly 1), so the folded total matches the full-batch sim.grad.sum().
    grad_sum = torch.zeros((), dtype=torch.float64, device=device)

    wbce_tot = torch.zeros((), dtype=torch.float64, device=device)
    raw_tot = torch.zeros((), dtype=torch.float64, device=device)
    stats = _SimTargStatsAccum(device, hpsm_kappas, hist_bins_spq, B)
    n_pairs = n_scalar_pairs(crit)

    for rs in range(lo, hi, chunk_size):
        re = rs + chunk_size  # the band is an exact multiple of chunk_size (checked above)
        with autocast_ctx():
            term_blocks = [term_fn(rs, re) for term_fn in term_fns]
            term_invs = [_bif_block_invariants(crit, targs, B) if crit.bifurcated else None for targs in term_blocks]
            if crit.bifurcated:
                num = 0.0
                for j, (rows_live, cols) in enumerate(_bif_branches(img, txt)):
                    cgs = [cs_g[j] for cs_g in center_const] if center_const is not None else [None] * n_pairs
                    if center == "sim":
                        # per-branch in-graph mean: the centering's backward routes into the
                        # branch's live tower only, mirroring the branch's detach pattern
                        cg = torch.dot(rows_live.mean(0), cols.mean(0))
                        if sim_grad_sums and cg.requires_grad:
                            cg.register_hook(_gsum_hook(grad_sum))
                        cgs = [cg] * n_pairs
                    sim_block, logits_fs = _crit_block_logits_f(crit, rows_live[rs:re], cols, compute_logits, center, cgs, half_live=True)
                    if sim_grad_sums and sim_block.requires_grad:
                        sim_block.register_hook(_gsum_hook(grad_sum))
                    nums, raws = _block_term_nums(crit, logits_fs, term_blocks, term_invs, consts_list, rs, re, class_encs_b, B)
                    num = num + sum(c * b_num for c, b_num in zip(coeffs, nums))  # branches summed un-halved (full-batch: mean1 + mean2 = (sum1 + sum2)/B)
                    raw_tot += sum(w * raw for w, raw in zip(term_ws, raws))
                    if j == 0:
                        sim_block_stat = sim_block.detach()  # i2t frame -- values match the non-bif sim
                        logits_block_stat = logits_fs[0].detach()  # the primary pair's, as the full-batch stats read
                    else:
                        sim_block_stat_t2i = sim_block.detach()  # t2i frame -- the text anchors' rows, for their margins
            else:
                cgs = center_const if center_const is not None else [None] * n_pairs
                if center == "sim":
                    # in-graph per block: the centering's backward routes through the mean embeddings
                    # into every leaf row, completing the exact full-batch projection across blocks
                    cg = torch.dot(img.mean(0), txt.mean(0))
                    if sim_grad_sums and cg.requires_grad:
                        cg.register_hook(_gsum_hook(grad_sum))
                    cgs = [cg] * n_pairs
                sim_block, logits_fs = _crit_block_logits_f(crit, img[rs:re], txt, compute_logits, center, cgs)
                if sim_grad_sums and sim_block.requires_grad:
                    sim_block.register_hook(_gsum_hook(grad_sum))
                nums, raws = _block_term_nums(crit, logits_fs, term_blocks, term_invs, consts_list, rs, re, class_encs_b, B)
                num = sum(c * b_num for c, b_num in zip(coeffs, nums))
                raw_tot += sum(w * raw for w, raw in zip(term_ws, raws))
                sim_block_stat = sim_block.detach()
                logits_block_stat = logits_fs[0].detach()  # the primary pair's, as the full-batch stats read
            block_loss = num / B
            wbce_tot += num.detach().double()
        block_loss.backward()
        if sim_targ_stats:
            if not crit.bifurcated:
                # the text anchors' tile (the t2i frame: txt rows x all img), which this criterion's loss never
                # forms: built for the stats alone, whose T2I hard-pair margins are read off it
                with torch.no_grad(), autocast_ctx():
                    sim_block_stat_t2i = compute_sim(txt[rs:re], img, crit.cfg["sim"])
            # the blended target tile (targ_memb): the terms' tiles under their weights, either blend type
            stats.update(sim_block_stat, sim_block_stat_t2i, sum(w * targs for w, targs in zip(term_ws, term_blocks)),
                         logits_block_stat)

    if world_size > 1:  # fold the band-partial loss totals; the leaves' .grad stay band-partial
        packed = torch.stack([wbce_tot, raw_tot, grad_sum])
        dist.all_reduce(packed)
        wbce_tot, raw_tot, grad_sum = packed.unbind()

    loss = (wbce_tot / B).float()
    loss_raw = (raw_tot / B).float()
    grad_sum_sim = grad_sum.item() if sim_grad_sums else None
    batch_stats = stats.finalize(world_size) if sim_targ_stats else None
    if batch_stats is not None and crit.lambda_eff is not None:  # rank-identical: the term magnitudes are all-reduced
        batch_stats["lambda_eff"] = crit.lambda_eff.item()
    return loss, loss_raw, batch_stats, grad_sum_sim

# ------------------------------------------------------------------------------------------------
# Tiled / chunked global-batch InfoNCE loss (hardware.loss-chunk-size.xnce)
#
# InfoNCE's softmax couples every pair of an anchor's row, and its two anchor directions normalize along
# different axes of the one BxB logit matrix -- image anchors along its rows, text anchors along its columns --
# so no row-block of that matrix completes a text anchor's softmax. The loss is nonetheless a sum over the
# anchors of each direction (InfoNCECriterion scores BOTH directions against Y's rows), each anchor's term
# reading only its own complete row in its own direction's frame. So each C-row block is swept as TWO tiles,
# one per frame -- i2t = (img rows, all txt), t2i = (txt rows, all img), the second the matrix's column band,
# transposed -- and in its own frame every tile holds whole anchors: the softmax, the 2D focal weights and the
# per-anchor class-imbalance weights are tile-local, plain autograd per tile is the exact partial gradient,
# and the tiles' backwards sum to the full one (both towers are live in both frames and the logit scale takes
# each frame's share, so nothing is half-live as under bif-bce). The band sharding, the GradCache-style
# embedding leaves and the all-reduced readings are the BCE path's above; ~2x its per-block compute at the
# same O(C*B) memory (the frames backpropagate one after the other).
#
# What couples across tiles is precomputed, or folded after the sweep, as there: the cls-imb.norm normalizer is
# the mean of the O(B) per-anchor weight vector (built outright), loss.unitless' term magnitudes take a no_grad
# pre-sweep, and loss.xnce.block-res -- row-wise in the target, contracted against the anchor's sims
# in both frames -- is applied per tile on the sims (full) and once after the sweep on the scale, its
# contraction summed over the tiles in float64 (infonce_block_resid).
#
# The batch stats stream over the same tiles (_SimTargStatsAccum, _InfoNCEStatsAccum): every reading taken per
# anchor direction is a sum over that direction's anchors, whole in its frame's tile. Two are not, and cost a
# third sweep (the fold pass, run only with the diagnostics on): the PAIR-level entropies of the
# similarity-level gradient -- infonce_sim_grad_entropies' analytic ones, and sim_grad_entropies_actual's
# measured trio -- read dL/dS per cell, where the two directions FOLD: cell (i, j) carries image anchor i's
# term and text anchor j's, which the main sweep sees in different tiles. The fold pass sweeps the i2t frame
# alone and rebuilds text anchor j's half on its cells from what the main sweep left per anchor, O(B) each:
# - its softmax normalizer, the logits' column logsumexp, so p_ji = exp(z_ij - lse_j);
# - its target row's parameters -- each spec's tsm normalizer, and the few numbers its reachable optimum and
#   residual are elementwise functions of (_infonce_resid_params, _train_resid_params) -- so y_ji, p*_ji and
#   r_ji come off q_ji = q_ij (every target matrix is symmetric) without the row;
# - for the measured gradient, the adjoint of its normalizer -- dL/d(lse_j), read off the main sweep's
#   backward by a hook -- which carries everything the anchor's other pairs contribute to this pair's gradient
#   (the softmax coupling, the focal weights' share of it included): the pair's own partial plus adj_j p_ji is
#   its exact gradient, taken by autograd off a tile-local surrogate.
# ------------------------------------------------------------------------------------------------

def _infonce_num_raw(crit, log_p, Y, w):
    """
    One anchor direction's weighted loss sum and detached raw CE sum over a tile of pairs: `log_p` each pair's
    log-probability under its anchor's softmax, `Y` its target, `w` the anchors' class-imbalance weights,
    broadcast against the tile -- [C, 1] where the tile's rows are the anchors (a frame's own tile, log_p its
    row log-softmax), [1, B] where its columns are (the fold pass's rebuilt half, log_p off the anchors'
    precomputed normalizers). Mirrors the train-mode weighting of InfoNCECriterion.__call__ (2D focal x 1D
    class-imbalance) pair by pair, the focal weights off the same log_p -- so the softmax normalizer is the
    one node every pair of an anchor reads it through.
    """
    ce = -Y * log_p
    W = w
    if "focal-gamma" in crit.cfg["wting"]:
        W = W * torch.abs(Y - log_p.exp()).clamp_min(1e-12).pow(crit.cfg["wting"]["focal-gamma"])
    return (W * ce).sum(), ce.sum().detach().double()

def _store_hook(buf):
    """Tensor backward hook copying the incoming grad into `buf` (a view of a per-anchor buffer). Returns None,
    so the gradient itself passes through untouched."""
    def hook(g):
        buf.copy_(g.reshape(-1))
    return hook

def _all_reduce_sum(parts):
    """The float64 tensors `parts` summed across ranks in ONE collective, returned in order. Band partials
    fold this way, and so do per-anchor buffers a rank filled over its own band alone (zeros elsewhere), which
    the sum reassembles."""
    packed = torch.cat([p.flatten() for p in parts])
    dist.all_reduce(packed)
    return [v.view_as(p) for v, p in zip(torch.split(packed, [p.numel() for p in parts]), parts)]

def _tsm_norm(Q, cfg_tsm, s):
    """Each row's normalizer under one spec's target simplex mapping (InfoNCECriterion._tsm), from a tile of
    its memberships: the row mass under the linear tsm, the logsumexp of the scaled row under the softmax one
    (`s` the mapping's scale, tsm_target_scale); float64 [C]."""
    Q = Q.double()
    return Q.sum(dim=1) if cfg_tsm["type"] == "linear" else torch.logsumexp(s * Q, dim=1)

def _tsm_cols(Q, cfg_tsm, s, norm):
    """
    One spec's target distribution of the COLUMN anchors over a tile of its memberships: entry [i, j] is
    Y[j, i], anchor j's target on candidate i -- its membership q_ji = q_ij (the target matrices are symmetric)
    mapped under anchor j's own normalizer `norm` [B] (_tsm_norm, over every anchor's row). The fold pass's
    stand-in for the column block of Y, which no row tile holds; float64.
    """
    Q = Q.double()
    return Q / norm if cfg_tsm["type"] == "linear" else torch.exp(s * Q - norm)

def _infonce_resid_params(Y, R, P_opt, hard, feasible):
    """
    Per row of a target tile, the parameters infonce_resid's (R, P_opt) are elementwise functions of
    (_infonce_resid_from_params), [C, 6]: whether the row is feasible / hard, the midpoint between a hard row's
    two levels with the residual at each, and the log cap of a subtracted row's projection (its largest p*: an
    infeasible row always caps an entry -- read off the cap, an order-1/B number, rather than the floor
    exp(-2 alpha) under it, which underflows from alpha ~ 370). `Y` the renormalized target rows, the rest
    infonce_resid's returns for them.
    """
    R_top = R.gather(1, Y.argmax(dim=1, keepdim=True)).squeeze(1)
    R_bot = R.gather(1, Y.argmin(dim=1, keepdim=True)).squeeze(1)
    return torch.stack([feasible.double(), hard.double(), 0.5 * Y.amax(dim=1), R_top, R_bot, P_opt.amax(dim=1).log()], dim=1)

def _infonce_resid_from_params(Y, alpha, feasible, hard, mid, R_top, R_bot, eta_cap):
    """
    infonce_resid's (R, P_opt) on target entries `Y` from their anchors' row parameters (_infonce_resid_params),
    broadcast against Y -- [C, 1] for a row tile, [1, B] for the fold pass's column-anchor block: a feasible
    row is its own projection, a hard row reads its two closed-form levels (told apart by the midpoint, which
    an ulp on a rebuilt entry cannot cross), any other the clamp of its log to the projection's band.
    """
    R_hard = torch.where(Y > mid, R_top, R_bot)
    P_sub = Y.log().clamp(min=eta_cap - 2 * alpha, max=eta_cap).exp()
    feasible, hard = feasible > 0, hard > 0
    R = torch.where(feasible, torch.zeros_like(Y), torch.where(hard, R_hard, P_sub - Y))
    P_opt = torch.where(feasible, Y, torch.where(hard, Y + R_hard, P_sub))
    return R, P_opt

def _train_resid_params(Y, R, applied):
    """
    Per row of a term's target tile, the parameters infonce_train_resid's residual is an elementwise function
    of (_train_resid_from_params), [C, 9], read off the residual itself: whether the row is applied, whether it
    is two-level (its residual then one value per level, a closed form's or the active sets'), the levels'
    midpoint, the residual at the row's largest and smallest entry, and for an active-set row the cap and
    floor thresholds, the row's max and the floor level. Its cap residual is affine in the entry with slope -1
    (infonce_active_set_resid's R_j (C)), so R_top + (y_max - y_j) reproduces it -- small terms only, as there
    -- and its floor residual is floor - y_j; the sets are an upper and a lower set of the row, so one
    threshold each places every entry (one whose residual is exactly zero reads zero either way) -- taken
    midway between the set's edge entry and its neighbour outside, where an ulp on a rebuilt entry cannot
    cross it (a graded target's rows hold many entries tied at one level).
    """
    y_max, y_min = Y.amax(dim=1), Y.amin(dim=1)
    two_level = ((Y == y_max[:, None]) | (Y == y_min[:, None])).all(dim=1)
    R_top = R.gather(1, Y.argmax(dim=1, keepdim=True)).squeeze(1)
    R_bot = R.gather(1, Y.argmin(dim=1, keepdim=True)).squeeze(1)
    inf = torch.full_like(Y, math.inf)
    cap, floor = R < 0, R > 0  # an empty set's threshold lands at +inf / -inf: no entry passes it
    thr_cap = 0.5 * (torch.where(cap, Y, inf).amin(dim=1) + torch.where(cap, -inf, Y).amax(dim=1))
    thr_floor = 0.5 * (torch.where(floor, Y, -inf).amax(dim=1) + torch.where(floor, inf, Y).amin(dim=1))
    return torch.stack([applied.double(), two_level.double(), 0.5 * (y_max + y_min), R_top, R_bot,
                        thr_cap, thr_floor, y_max, y_min + R_bot], dim=1)

def _train_resid_from_params(Y, applied, two_level, mid, R_top, R_bot, thr_cap, thr_floor, y_max, floor_lvl):
    """infonce_train_resid's residual on target entries `Y` from their anchors' row parameters
    (_train_resid_params), broadcast against Y as _infonce_resid_from_params takes them; exactly zero on every
    row not applied (selected by torch.where)."""
    zero = torch.zeros_like(Y)
    R_two = torch.where(Y > mid, R_top, R_bot)
    R_set = torch.where(Y >= thr_cap, R_top + (y_max - Y), torch.where(Y <= thr_floor, floor_lvl - Y, zero))
    return torch.where(applied > 0, torch.where(two_level > 0, R_two, R_set), zero)


class _InfoNCEStatsAccum:
    """
    Streams infonce_batch_stats over the tiled InfoNCE loss, so the chunked path reports its keys without the
    BxB matrices. Per C-row block (update) the target tile gives the rows' residual / reachable optimum once,
    and each frame's tile -- image anchors on the i2t sims / logits, text anchors on the t2i ones, both scored
    against that one target tile (Q is symmetric, so the t2i direction's attribution masks Q.T are the same
    rows) -- adds its direction's per-anchor sums: infonce_scale_grad_sums and infonce_kl_terms un-averaged,
    the active anchors' entropies and their count, the resid_paths counts, scale_req's sum and extrema. All
    are sums over anchors (the extrema a max), so they add across tiles and all-reduce across ranks; the
    ratios, means and fractions are taken after the fold (finalize).

    The pair entropies are not per-anchor: they read the two directions folded per cell. update leaves what
    the fold needs per anchor -- `rows`, each target row's sum and _infonce_resid_params, and `lse`, each text
    anchor's softmax normalizer -- the caller all-reduces both across ranks (each rank fills its own band, zeros
    elsewhere), and the fold pass (fold) then rebuilds the text anchors' half on each i2t tile's cells
    (module header).
    """

    def __init__(self, device, B, logit_scale, clamp):
        self.B = B
        self.alpha, self.dscale_dlog = _scale_and_jac(logit_scale, clamp, device)

        def zeros(*shape):
            return torch.zeros(*shape, dtype=torch.float64, device=device)

        self.sums, self.kl, self.paths = zeros(3, 5, 3), zeros(4), zeros(3)
        self.anchors = zeros(2, 2, 3)  # (active anchors' entropies summed, their count) x direction x (full, struct, res)
        self.req_sum = zeros(())
        self.req_ext = torch.full((2,), -math.inf, dtype=torch.float64, device=device)  # running max of (-min, max)
        self.pair = zeros(3, 2)  # the fold pass's (mass, mass_log) per component
        self.rows = zeros(B, 7)  # per anchor row: the stat target's row sum, then its _infonce_resid_params
        self.lse = zeros(B)  # per text anchor: its softmax normalizer (the primary logits' column logsumexp)

    def update(self, rs, re, Y, Q, frames):
        """Rows rs:re: `Y` their stat target distribution (as InfoNCECriterion.__call__ returns it), `Q` their
        blended memberships, `frames` the (sim tile, primary logits tile) of the i2t and the t2i frame."""
        with torch.no_grad():
            Y, Q = Y.detach().double(), Q.detach().double()
            mass = Y.sum(dim=1)
            Y = Y / mass[:, None]  # rows to 1 in float64; see infonce_batch_stats' renormalization note
            R, P_opt, hard, feasible = infonce_resid(Y, self.alpha)
            self.rows[rs:re] = torch.cat([mass[:, None], _infonce_resid_params(Y, R, P_opt, hard, feasible)], dim=1)
            S_opt = infonce_s_opt(P_opt, self.alpha)
            E_ir = torch.where(hard, infonce_hard_kl_ir(Y > 0, self.alpha),
                               torch.xlogy(Y, Y).sum(dim=1) - (Y * P_opt.log()).sum(dim=1))
            self.paths += torch.stack([hard, feasible, ~(hard | feasible)]).double().sum(dim=1)
            n = Y.size(0)
            for d, (S, Z) in enumerate(frames):
                S, Z = S.double(), Z.double()
                log_P = torch.log_softmax(Z, dim=1)
                P = log_P.exp()
                self.sums += n * infonce_scale_grad_sums(S, Q, Y, P, P_opt, S_opt, R)
                self.kl += n * infonce_kl_terms(Y, log_P, P_opt, R, E_ir)
                for c, M in enumerate((P - Y, P - P_opt, R)):
                    active = M.abs().sum(dim=1) > 0
                    self.anchors[0, d, c] += _norm_entropy(M[active], 1).sum()
                    self.anchors[1, d, c] += active.sum()
            self.lse[rs:re] = torch.logsumexp(frames[1][1].double(), dim=1)
            scale_req = 0.5 * torch.log(Y.amax(1) / Y.amin(1))  # per row
            self.req_sum += scale_req.sum()
            self.req_ext = torch.maximum(self.req_ext, torch.stack([-scale_req.min(), scale_req.max()]))

    def fold(self, rs, re, Y, Y_cols, Z):
        """The pair entropies' sums over the cells of rows rs:re: `Y` the rows' stat target tile (image anchors),
        `Y_cols` the column anchors' on the same cells (entry [i, j] text anchor j's target on image i), `Z`
        the i2t frame's primary logits tile. Each half's gradient components are rebuilt from its anchors' row
        parameters and the two folded per cell, as infonce_sim_grad_entropies folds M_i2t + M_t2i.T."""
        with torch.no_grad():
            Z = Z.detach().double()
            halves = []
            for Y_h, prm, P in ((Y, self.rows[rs:re].T.unsqueeze(2), torch.softmax(Z, dim=1)),
                                (Y_cols, self.rows.T.unsqueeze(1), torch.exp(Z - self.lse))):
                Y_h = Y_h.detach().double() / prm[0]
                R, P_opt = _infonce_resid_from_params(Y_h, self.alpha, *prm[1:])
                halves.append((P - Y_h, P - P_opt, R))
            for c, (M_rows, M_cols) in enumerate(zip(*halves)):
                A = (0.5 * (M_rows + M_cols)).abs()
                self.pair[c] += torch.stack([A.sum(), torch.xlogy(A, A).sum()])

    def finalize(self, world_size):
        sums, kl, paths, anchors, req_sum, pair, req_ext = (
            self.sums, self.kl, self.paths, self.anchors, self.req_sum, self.pair, self.req_ext)
        if world_size > 1:
            req_ext = req_ext.clone()
            dist.all_reduce(req_ext, op=dist.ReduceOp.MAX)
            sums, kl, paths, anchors, req_sum, pair = _all_reduce_sum([sums, kl, paths, anchors, req_sum, pair])
        B = self.B
        ent_sum, n_active = anchors  # [direction, component] each
        sets = torch.stack([ent_sum / n_active, n_active / B], dim=-1)  # NaN entropy where a direction has no active anchor
        anchor = torch.stack([_fold_anchor_sets(sets[:, c]) for c in range(3)])  # [3, (H, f)]
        entropies = torch.stack([_entropy_from_sums(pair[:, 0], pair[:, 1], B * B), anchor[:, 0], anchor[:, 1]])
        reqs = torch.stack([-req_ext[0], req_sum / B, req_ext[1]])
        return _infonce_stats_dict(0.5 * sums / B, self.dscale_dlog, 0.5 * kl / B, reqs, paths / B, entropies)


class _SimGradEntropyAccum:
    """
    Streams sim_grad_entropies_actual over the fold pass's tiles of the measured dL/dS (rows = image anchors,
    whole in every tile): the pair entropy from the batch's (mass, mass_log) sums, the image anchors' entropies
    row by row, and the text anchors' -- the columns, which span every tile and rank -- from per-column
    (mass, mass_log) sums, the entropy taken after the fold (_entropy_from_sums).
    """

    def __init__(self, device, B):
        self.B = B
        self.pair = torch.zeros(2, dtype=torch.float64, device=device)
        self.rows = torch.zeros(2, dtype=torch.float64, device=device)  # active rows' entropies summed, their count
        self.cols = torch.zeros(2, B, dtype=torch.float64, device=device)

    def update(self, G):
        A = G.detach().double().abs()
        A_log = torch.xlogy(A, A)
        self.pair += torch.stack([A.sum(), A_log.sum()])
        active = A.sum(dim=1) > 0
        self.rows += torch.stack([_norm_entropy(A[active], 1).sum(), active.sum()])
        self.cols += torch.stack([A.sum(dim=0), A_log.sum(dim=0)])

    def finalize(self, world_size):
        pair, rows, cols = self.pair, self.rows, self.cols
        if world_size > 1:
            pair, rows, cols = _all_reduce_sum([pair, rows, cols])
        B = self.B
        active = cols[0] > 0
        sets = torch.stack([
            torch.stack([rows[0] / rows[1], rows[1] / B]),
            torch.stack([_entropy_from_sums(cols[0][active], cols[1][active], B).mean(), active.double().mean()]),
        ])
        anchor = _fold_anchor_sets(sets)
        vals = torch.stack([_entropy_from_sums(pair[0], pair[1], B * B), anchor[0], anchor[1]]).cpu().tolist()
        return dict(zip(("sim_grad_entropy_pair_actual", "sim_grad_entropy_anchor_actual", "sim_grad_entropy_active_actual"), vals))


def chunked_infonce_loss_backward(img, txt, class_encs_b, targ_data_b, crit, compute_logits, logit_scale, chunk_size,
                                  mixed_prec, device, rank, world_size, sim_grad_sums=True, sim_targ_stats=True,
                                  hpsm_kappas=(0.0,), *, hist_bins_spq):
    """
    Tiled + row-band-sharded global-batch InfoNCE loss + backward (GradCache-style representation gradients).
    Computes the exact same weighted loss and gradients as the full-batch path (InfoNCECriterion.__call__ via
    _global_batch_loss) over the full BxB matrix, but never materializes it and shares the work across ranks:
    the anchors split into world_size equal bands, this rank sweeps its band [rank*b, (rank+1)*b) in blocks of
    C = chunk_size anchors, and each block as two C x B tiles, one per anchor direction in the direction's own
    frame (module header), each backpropagated into the embedding leaves as computed -- peak VRAM O(C*B),
    per-rank compute O(B^2/world_size). The loss/raw totals, batch stats and block-res record are
    all-reduced, so every rank returns identical full-batch values; the leaves' .grad hold this band's PARTIAL
    dL/dembs, which sum to the full gradient across ranks (the caller completes them -- see
    batch_step_chunked). Exact up to floating-point summation order.

    Covers InfoNCECriterion's whole config space: every target and tsm, the blend under either
    loss.blend.type, loss.unitless (a no_grad pre-sweep of the terms' magnitudes), separate logit scalars
    (each term on its own pair's logits tile), class-imbalance + focal weighting, and
    loss.xnce.block-res, whose record lands on the criterion as the full-batch call leaves it
    (crit.block_stats / dlogscale_correction, lambda_eff).

    - img, txt --------- detached [B, D] embedding leaves (requires_grad); receive band-partial dL/dembs
                         in their .grad.
    - crit ------------- the InfoNCECriterion.
    - compute_logits --- VLMWrapper.compute_logits(sim, clamp, center, center_global, half_live, secondary)
                         -> logits tile (center None here: loss.logits.bce is inert under InfoNCE).
    - logit_scale ------ the raw log logit-scale parameter(s) the criterion takes: model.logit_scale, or under
                         separate logit scalars the (logit_scale, logit_scale2) pair.
    - rank, world_size - this rank's band index / number of bands (1 -> unsharded full sweep).
    - sim_grad_sums ----- False skips the sim-grad-sum hooks and returns grad_sum_sim None.
    - sim_targ_stats ---- False skips the stats accumulation and the fold pass, and returns batch_stats None.
    - hpsm_kappas ------- kappa values the sim_margin* stats are reported at (one entry each).
    - hist_bins_spq ----- bins of the *_hist stats (reporting.learning-curves.hist-bins.spq).

    Returns (loss, loss_raw, batch_stats, grad_sum_sim), all detached; gradients left in the leaves' /
    params' .grad. batch_stats carries the full-batch path's keys -- sim_targ_batch_stats' (streamed as on
    the BCE path, each direction's margins off its own frame's tiles; no p_hist under InfoNCE),
    infonce_batch_stats' and, with sim-grad-sums on, sim_grad_entropies_actual's, which the full-batch
    path's caller adds off the retained sims (TrainPipeline._step_train). The measured gradient is rebuilt
    in float32, where the full-batch path reads a bf16 one under mixed precision. grad_sum_sim =
    sum(dL/dsim), accumulated tile-by-tile over both frames via backward hooks (all-reduced across bands).
    """
    B = img.size(0)
    lo, hi = _row_band(B, chunk_size, rank, world_size)

    def autocast_ctx():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16) if mixed_prec else nullcontext()

    cfg = crit.cfg
    clamp = cfg["logits"]["scalars"]["scale"]["clamp"]
    block = cfg["xnce"]["block-res"]
    type_block, type_res = block.split("-") if block is not None else (None, None)  # {alpha, full}-{res, ires, ures}
    block_sims = type_block == "full" and type_res != "ires"  # the irreducible part has no similarity gradient (infonce_block_resid)
    n_pairs = n_scalar_pairs(crit)
    frames = ((img, txt), (txt, img))  # (anchors, candidates) per direction: i2t, t2i
    spec_fns = make_targ_block_fns(crit, class_encs_b, targ_data_b, B, device)
    term_ws = [w for w, _ in loss_term_spec_fns(crit, spec_fns)]
    n_terms = len(term_ws)
    spec_scales = crit._per_term(lambda t: t, logit_scale, len(spec_fns))  # each live spec's log scale (its tsm's under pinned)
    term_scales = crit._per_term(lambda t: t, logit_scale, n_terms)

    # per-anchor class-imbalance weights, incl. the cls-imb.norm batch-mean division -- exactly as
    # InfoNCECriterion.__call__ computes them (rank-identical, no collective)
    w_ci = crit._cls_imb_wts(class_encs_b)
    if cfg["wting"]["cls-imb"]["norm"]:
        w_ci = w_ci / w_ci.mean()

    def targ_tiles(rs, re):
        """Rows rs:re of the live specs' memberships, the loss terms' (weight, float64 target distribution)
        pairs and the blended distribution -- InfoNCECriterion.__call__'s, per tile (the tsm is row-wise)."""
        Qs = [fn(rs, re) for _, _, fn in spec_fns]
        Ys64 = crit.targ_dists(Qs, spec_scales)
        Y64 = crit.targ_memb(Ys64)
        return Qs, crit.loss_terms(Ys64, Y64), Y64

    def stat_y(terms64, Y64):
        """The distribution the batch stats read, as a training InfoNCECriterion.__call__ returns it: the
        primary term's under separate logit scalars, the terms' under their normalized blend coefficients
        under loss.unitless, else the blend."""
        if crit.sep_scalars:
            return terms64[0][1]
        if cfg["unitless"]:
            return sum(c * Y_k for c, (_, Y_k) in zip(coeffs, terms64)) / sum(coeffs)
        return Y64

    def frame_logits(rows, cols, rs, re):
        """One frame's tile for anchors rs:re: its [C, B] sims and, per logit-scalar pair, the logits tile and
        the anchors' softmax normalizers [C, 1]."""
        sim_tile, logits_fs = _crit_block_logits_f(crit, rows[rs:re], cols, compute_logits, None, [None] * n_pairs)
        return sim_tile, logits_fs, [torch.logsumexp(Z, dim=1, keepdim=True) for Z in logits_fs]

    def term_nums(log_ps, Ys, w):
        """Each loss term's (weighted loss sum, raw CE sum) over a tile (_infonce_num_raw), on its own scalar
        pair's log-probs under separate logit scalars, else the one shared."""
        log_p_terms = log_ps if crit.sep_scalars else log_ps * len(Ys)
        return zip(*(_infonce_num_raw(crit, log_p, Y, w) for log_p, Y in zip(log_p_terms, Ys)))

    # loss.unitless: each term's full weighted loss L_k, detached -- the magnitudes term_coeffs normalizes by,
    # which the grad sweep needs before its first tile. A no_grad band sweep of the forward, all-reduced
    L_values = None
    if cfg["unitless"]:
        sums = torch.zeros(n_terms, dtype=torch.float64, device=device)
        with torch.no_grad():
            for rs in range(lo, hi, chunk_size):
                re = rs + chunk_size
                with autocast_ctx():
                    _, terms64, _ = targ_tiles(rs, re)
                    Ys = [Y_k.float() for _, Y_k in terms64]
                    for rows, cols in frames:
                        _, logits_fs, lses = frame_logits(rows, cols, rs, re)
                        nums, _ = term_nums([Z - lse for Z, lse in zip(logits_fs, lses)], Ys, w_ci[rs:re, None])
                        sums += torch.stack(nums).double()
        if world_size > 1:
            dist.all_reduce(sums)
        L_values = list((0.5 * sums / B).float())
    coeffs = crit.term_coeffs(term_ws, L_values)

    crit.dlogscale_correction = None  # per forward, as InfoNCECriterion.__call__ resets them
    crit.block_stats = None
    if block is not None:
        # per term, as infonce_block_resid takes them: its post-clamp scale (live, for the scale's part of the
        # term), coefficient and spec; its contraction and coverage are summed over the tiles
        alphas = [(t.clamp(max=math.log(100)) if clamp else t).exp() for t in term_scales]
        alphas64 = [alpha.detach().double() for alpha in alphas]
        coeffs64 = [torch.as_tensor(c, dtype=torch.float64, device=device).detach() for c in coeffs]
        term_specs = [cfg_targ for _, cfg_targ in crit.targ_specs] if n_terms == len(crit.targ_specs) else [None]
        resid_sums = torch.zeros(n_terms, dtype=torch.float64, device=device)
        cov_sums = torch.zeros(n_terms, 3, dtype=torch.float64, device=device)

    grad_sum = torch.zeros((), dtype=torch.float64, device=device)
    loss_tot = torch.zeros((), dtype=torch.float64, device=device)
    raw_tot = torch.zeros((), dtype=torch.float64, device=device)
    fold_actual = sim_targ_stats and sim_grad_sums  # the measured-gradient entropies ride the fold pass
    if sim_targ_stats:
        stats = _SimTargStatsAccum(device, hpsm_kappas, hist_bins_spq, B, p_hist=False)
        nce_stats = _InfoNCEStatsAccum(device, B, term_scales[0].detach(), clamp)  # the primary pair's scale, as the full-batch stats read
        # each live spec's tsm, its scale (at the spec's own post-clamp alpha) and every anchor's normalizer
        tsm_cfgs = [cfg_targ["xnce"]["tsm"] for _, cfg_targ in crit.targ_specs]
        tsm_scales = [tsm_target_scale(cfg_tsm, (t.detach().clamp(max=math.log(100)) if clamp else t.detach()).exp().double())
                      for cfg_tsm, t in zip(tsm_cfgs, spec_scales)]
        tsm_norms = torch.zeros(len(spec_fns), B, dtype=torch.float64, device=device)
    if fold_actual:
        grad_stats = _SimGradEntropyAccum(device, B)
        # per scalar pair, every text anchor's softmax normalizer and its adjoint dL/d(lse) (module header)
        lse_vals = torch.zeros(n_pairs, B, dtype=torch.float64, device=device)
        lse_adjs = torch.zeros(n_pairs, B, dtype=torch.float64, device=device)
        if block_sims:
            resid_prms = torch.zeros(n_terms, B, 9, dtype=torch.float64, device=device)

    for rs in range(lo, hi, chunk_size):
        re = rs + chunk_size  # the band is an exact multiple of chunk_size (_row_band)
        with autocast_ctx():
            Qs, terms64, Y64 = targ_tiles(rs, re)
            Ys = [Y_k.float() for _, Y_k in terms64]
            if block is not None:
                Rs, S_opts = [], []
                for k, ((_, Y_k), alpha64, spec) in enumerate(zip(terms64, alphas64, term_specs)):
                    R, applied, feasible, skipped = _block_resid_rows(Y_k, alpha64, spec)
                    cov_sums[k] += torch.stack([applied, feasible, skipped]).double().sum(dim=1)
                    Rs.append(R)
                    S_opts.append(_block_resid_s_opt(Y_k, R, applied, alpha64) if type_res != "res" else None)
                    if fold_actual and block_sims:
                        resid_prms[k, rs:re] = _train_resid_params(Y_k, R, applied)
        tiles_stat = []
        for f, (rows, cols) in enumerate(frames):
            with autocast_ctx():
                sim_tile, logits_fs, lses = frame_logits(rows, cols, rs, re)
                if sim_grad_sums and sim_tile.requires_grad:
                    sim_tile.register_hook(_gsum_hook(grad_sum))
                if fold_actual and f == 1:
                    for g, lse in enumerate(lses):
                        lse_vals[g, rs:re] = lse.detach().squeeze(1)
                        if lse.requires_grad:
                            lse.register_hook(_store_hook(lse_adjs[g, rs:re]))
                nums, raws = term_nums([Z - lse for Z, lse in zip(logits_fs, lses)], Ys, w_ci[rs:re, None])
                # per-anchor loss sums over the frame's anchors, the two directions halved: the full batch's
                # 0.5 * (mean_i2t + mean_t2i) is their sum over B
                frame_loss = 0.5 * sum(c * num for c, num in zip(coeffs, nums)) / B
                loss_tot += frame_loss.detach().double()
                raw_tot += 0.5 * sum(w * raw for w, raw in zip(term_ws, raws))
                if block is not None:
                    # the anchors' residual rows against their sims in this frame -- R_i. against sim_i. (i2t) and
                    # sim_.i (t2i), the two halves of infonce_block_resid's contraction with sim + sim.T -- or
                    # against s* / the sims standing off it (type_res; _resid_contract)
                    S = sim_tile.detach().double()
                    resid_sums += torch.stack([(R * _resid_contract(S, S_opt, type_res)).sum() for R, S_opt in zip(Rs, S_opts)])
                    if block_sims:
                        # ... and of its dL/dsim part, R + R.T against the live sim
                        G = sum(c64 * 0.5 * alpha64 * R for c64, alpha64, R in zip(coeffs64, alphas64, Rs)) / B
                        frame_loss = frame_loss - ((sim_tile - sim_tile.detach()) * G).sum().to(frame_loss.dtype)
            frame_loss.backward()
            tiles_stat.append((sim_tile.detach(), logits_fs[0].detach()))  # the primary pair's logits, as the full-batch stats read
        if sim_targ_stats:
            with torch.no_grad():
                Q = crit.targ_memb(Qs)  # the blended memberships
                stats.update(tiles_stat[0][0], tiles_stat[1][0], Q)
                for k, (cfg_tsm, s) in enumerate(zip(tsm_cfgs, tsm_scales)):
                    tsm_norms[k, rs:re] = _tsm_norm(Qs[k], cfg_tsm, s)
                nce_stats.update(rs, re, stat_y(terms64, Y64), Q, tiles_stat)

    if block is not None:
        # the scale's part of the correction, once per rank on its band's contraction: a zero-valued term whose
        # gradient the caller's all-reduce sums to the full batch's (infonce_block_resid's -(alpha - alpha.detach()) * resid)
        term = sum(-(alpha - alpha.detach()) * (c64 * 0.5 * resid_sum / B).to(alpha.dtype)
                   for alpha, c64, resid_sum in zip(alphas, coeffs64, resid_sums))
        if term.requires_grad:
            term.backward()

    if world_size > 1:  # fold the band-partial totals; the leaves' .grad stay band-partial
        parts = [torch.stack([loss_tot, raw_tot, grad_sum])] + ([resid_sums, cov_sums] if block is not None else [])
        totals, *block_parts = _all_reduce_sum(parts)
        loss_tot, raw_tot, grad_sum = totals.unbind()
        if block is not None:
            resid_sums, cov_sums = block_parts

    if block is not None:
        records = [_block_resid_record(t, clamp, alpha, (c64 * 0.5 * resid_sum / B).to(alpha.dtype), c64, B, type_res)
                   for t, alpha, c64, resid_sum in zip(term_scales, alphas, coeffs64, resid_sums)]
        crit._set_block_stats([correction for correction, _ in records], list(cov_sums / B), [bound for _, bound in records])

    batch_stats = None
    if sim_targ_stats:
        # the fold pass (module header): the per-anchor buffers reassembled across bands, then one sweep of
        # the i2t frame with the text anchors' half rebuilt on every tile's cells
        if world_size > 1:
            bufs = [tsm_norms, nce_stats.rows, nce_stats.lse] + ([lse_vals, lse_adjs] if fold_actual else []) \
                + ([resid_prms] if fold_actual and block_sims else [])
            tsm_norms, nce_stats.rows, nce_stats.lse, *bufs = _all_reduce_sum(bufs)
            if fold_actual:
                lse_vals, lse_adjs, *bufs = bufs
                if block_sims:
                    (resid_prms,) = bufs
        for rs in range(lo, hi, chunk_size):
            re = rs + chunk_size
            with autocast_ctx(), torch.set_grad_enabled(fold_actual):
                Qs, terms64, Y64 = targ_tiles(rs, re)
                Ys64_cols = [_tsm_cols(Q, cfg_tsm, s, norm) for Q, cfg_tsm, s, norm in zip(Qs, tsm_cfgs, tsm_scales, tsm_norms)]
                Y64_cols = crit.targ_memb(Ys64_cols)
                terms64_cols = crit.loss_terms(Ys64_cols, Y64_cols)
                # float32 leaf: the measured gradient is taken at the node the head scales (compute_logits' own
                # float32 cast of the sims), as _crit_center_grad_mean probes it
                sim_leaf = compute_sim(img[rs:re].detach(), txt.detach(), cfg["sim"]).float().requires_grad_(fold_actual)
                logits_fs = [compute_logits(sim_leaf, clamp, None, secondary=bool(g)).float() for g in range(n_pairs)]
                nce_stats.fold(rs, re, stat_y(terms64, Y64), stat_y(terms64_cols, Y64_cols), logits_fs[0])
                if fold_actual:
                    # the loss over this tile's cells as BOTH directions read them: the image anchors' rows
                    # whole, and each text anchor's pairs here -- off its precomputed normalizer, plus the
                    # surrogate adj_j * p_ji whose gradient is what the anchor's normalizer passes to this pair
                    nums_rows, _ = term_nums([Z - torch.logsumexp(Z, dim=1, keepdim=True) for Z in logits_fs],
                                             [Y_k.float() for _, Y_k in terms64], w_ci[rs:re, None])
                    log_ps_cols = [Z - lse_vals[g].to(Z.dtype) for g, Z in enumerate(logits_fs)]
                    nums_cols, _ = term_nums(log_ps_cols, [Y_k.float() for _, Y_k in terms64_cols], w_ci[None, :])
                    tile_loss = 0.5 * sum(c * (num_rows + num_cols) for c, num_rows, num_cols in zip(coeffs, nums_rows, nums_cols)) / B
                    tile_loss = tile_loss + sum((lse_adjs[g].to(log_p.dtype) * log_p.exp()).sum() for g, log_p in enumerate(log_ps_cols))
            if fold_actual:
                (G,) = torch.autograd.grad(tile_loss, sim_leaf)
                if block_sims:
                    # block-res' own dL/dsim, -coeff * 0.5 * alpha * (R + R.T) / B per term, both halves
                    # off the anchors' row parameters
                    G_block = sum(
                        c64 * 0.5 * alpha64 * (_train_resid_from_params(Y_k, *prm[rs:re].T.unsqueeze(2))
                                               + _train_resid_from_params(Y_k_cols, *prm.T.unsqueeze(1)))
                        for c64, alpha64, (_, Y_k), (_, Y_k_cols), prm in zip(coeffs64, alphas64, terms64, terms64_cols, resid_prms)
                    ) / B
                    G = G - G_block.to(G.dtype)
                grad_stats.update(G)
        batch_stats = {**stats.finalize(world_size), **nce_stats.finalize(world_size)}
        if fold_actual:
            batch_stats.update(grad_stats.finalize(world_size))
        if crit.lambda_eff is not None:  # rank-identical: the term magnitudes are all-reduced
            batch_stats["lambda_eff"] = crit.lambda_eff.item()

    loss = loss_tot.float()
    loss_raw = (raw_tot / B).float()
    grad_sum_sim = grad_sum.item() if sim_grad_sums else None
    return loss, loss_raw, batch_stats, grad_sum_sim
