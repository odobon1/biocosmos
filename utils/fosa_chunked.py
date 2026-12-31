"""Square tiling for the pair-dependent FOSA masks."""
import torch

from utils.loss import (
    _SimTargStatsAccum,
    _all_reduce_sum,
    _gsum_hook,
    _row_band,
    fosa_block,
    make_targ_block_fns,
)


@torch.enable_grad()
def chunked_fosa_loss_backward(img, txt, class_encs_b, targ_data_b, crit, compute_logits, chunk_size,
                               device, rank, world_size, sim_grad_sums=True,
                               sim_targ_stats=True, hpsm_kappas=(0.0,), *, hist_bins_spq, eval_only=False):
    """Score the same global pool as fosa_full_batch with [U, U, D] masks for U = chunk_size.

    The square tile must fit exactly into each rank's row band and the full pool of columns.
    For dense FOSA the caller uses fosa_full_batch directly.
    Training follows batch_step_chunked's contract: return the global loss and stats, leave this
    rank's band-partial gradients on the embedding leaves and logit scalars. Eval may run on rank
    zero alone. It sweeps the entire pool locally and differentiates only to the component scores.
    """
    B = img.size(0)
    if type(chunk_size) is not int or not 0 < chunk_size < B:
        raise ValueError(
            f"FOSA tile size must be a positive integer smaller than the global batch "
            f"size ({B}), got {chunk_size!r}"
        )
    if eval_only:
        rank, world_size = 0, 1
    lo, hi = _row_band(B, chunk_size, rank, world_size)
    ((_, _, target_rows),) = make_targ_block_fns(crit, class_encs_b, targ_data_b, B, device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    grad_sum = torch.zeros_like(total)
    if sim_targ_stats:
        stats = _SimTargStatsAccum(device, hpsm_kappas, hist_bins_spq, B, p_hist=False)

    # Tile-local leaves avoid allocating a full [B, D] slice gradient on every backward. As in
    # compute_fosa_sims, accumulate in at least fp32, rounding to the encoder dtype only once.
    dtype = torch.float64 if torch.float64 in (img.dtype, txt.dtype) else torch.float32
    images, texts = img.detach().to(dtype), txt.detach().to(dtype)
    if not eval_only:
        d_img, d_txt = torch.zeros_like(images), torch.zeros_like(texts)

    for rs in range(lo, hi, chunk_size):
        re = rs + chunk_size
        Q = target_rows(rs, re)
        for cs in range(0, B, chunk_size):
            ce = cs + chunk_size
            rows = images[rs:re].requires_grad_(not eval_only)
            cols = texts[cs:ce].requires_grad_(not eval_only)
            pairs, _, sims = fosa_block(
                rows, cols, Q[:, cs:ce], crit, compute_logits, scores_only=eval_only)
            block_loss = pairs.sum() / B
            total += pairs.detach().sum(dtype=torch.float64)
            if sim_grad_sums:
                for sim in sims:
                    sim.register_hook(_gsum_hook(grad_sum))
            if eval_only:
                if sim_grad_sums:
                    torch.autograd.grad(block_loss, sims)
            else:
                block_loss.backward()
                d_img[rs:re] += rows.grad
                d_txt[cs:ce] += cols.grad

        if sim_targ_stats:
            # The diagnostic is the full unmasked cosine even with orth disabled.
            # Only these rows are needed for the two directions' margins. Q is symmetric.
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                stats.update(images[rs:re] @ texts.T, texts[rs:re] @ images.T, Q)

    if not eval_only:
        img.grad = d_img.to(img.dtype)
        txt.grad = d_txt.to(txt.dtype)
    if world_size > 1:
        total, grad_sum = _all_reduce_sum([total, grad_sum])
    loss = (total / B).float()
    batch_stats = stats.finalize(world_size) if sim_targ_stats else None
    return loss, loss, batch_stats, grad_sum.item() if sim_grad_sums else None
