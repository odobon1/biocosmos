import sys
import random
from contextlib import contextmanager, nullcontext
import time
import numpy as np
import torch
from torch.amp import autocast
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
)
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import math

from utils.utils import seed_libs, model_grad_l2_norm, save_npz
from utils.log import PrintLog
from utils.timing import RunningMean, Timer, TimeTracker
from utils.text import get_text_template
from models import VLMWrapper
from utils.config import eval_regimes, get_config_stats, load_learning_curves_config_dict
from utils.data import spawn_dataloader, spawn_partition_data
from utils.loss import configure_htargs, Criterion, sep_logit_scalars, sim_grad_entropies_actual
from utils.eval import EvaluationPipeline
from utils.manifold_viz import compute_projections
from utils.train import TrialData, ArtifactManager, dpath_eval_seq, dpath_viz_cache, report_lock
from utils.report import (
    plot_metrics,
    update_metric_stats,
    update_chkpt_selection,
    seed_sweep_complete,
    update_arm_metrics,
    update_dataset_metrics,
    update_phase_metrics,
)
from utils.hardware import apply_backend_flags, read_cgroup_ram, start_ram_peak_tracker
from utils.ddp import setup_ddp, cleanup_ddp, rank0
from utils.stop import TrialStopped, stop_enabled, stop_requested

import pdb


torch.set_printoptions(
    precision=4,
    sci_mode =False,
    threshold=1000,  # total elements before summarizing
    edgeitems=3,  # num items to show at the start/end of each dim
    linewidth=120
)


def _timed_next(loader, wait_acc):
    """Yield batches from loader, accumulating into wait_acc[0] the seconds spent blocked in next() -- the
    time the train loop sat waiting on the DataLoader (prefetch queue empty => GPU starved by data)."""
    it = iter(loader)
    while True:
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            return
        wait_acc[0] += time.perf_counter() - t0
        yield batch

def pass_epoch_span(cfg, idx_pass):
    """(first epoch, last epoch), 1-based inclusive, that dataloader pass `idx_pass` (1-based) draws
    from -- the epochs its window of the example stream touches, where a pass consumes examps_per_pass
    examples and the last one stops at example_volume. Under chain-shuffle a pass's partial-batch
    permutation tail carries into the next pass (ChainShuffleDistributedSampler), so passes do NOT
    tile epochs: consecutive passes share the epoch straddling their boundary. Without chaining an
    epoch IS a pass, so both ends land on idx_pass."""
    examps_start = (idx_pass - 1) * cfg.examps_per_pass
    examps_end = min(idx_pass * cfg.examps_per_pass, cfg.example_volume)
    return examps_start // cfg.examps_per_epoch + 1, math.ceil(examps_end / cfg.examps_per_epoch)

def snapshot_memory(device):
    # COLLECTIVE -- every rank contributes its GPU's reading and the trial VRAM value is the max
    # across GPUs. Peak reserved catches transient highs between snapshots (eval sim matrices,
    # t-SNE buffers); total - free (device-wide, right now) additionally counts the CUDA context.
    free, total = torch.cuda.mem_get_info(device)
    used = max(torch.cuda.max_memory_reserved(device), total - free)
    vram = torch.tensor([used, total], device=device, dtype=torch.int64)
    dist.all_reduce(vram, op=dist.ReduceOp.MAX)
    return {"ram": read_cgroup_ram(), "vram": tuple(vram.tolist())}

def examps_stop(cfg):
    """The example count training runs to: example_volume, or -- under cfg.chkpt_stop (the trainval phase) -- that
    checkpoint index's threshold, chkpt_stop * chkpt_interval. The last index runs to example_volume itself, which
    covers the skipped last mid-train threshold the way the final eval does. The LR schedule is untouched (built
    over example_volume), so a stopped run sees the same LR at every checkpoint as a full one. chkpt_stop 0 (the
    base eval won selection) never reaches here -- run_training delivers the base weights and returns before the
    pipeline is built."""
    if cfg.chkpt_stop is None or cfg.chkpt_stop == cfg.general["n-chkpts"]:
        return cfg.example_volume
    return cfg.chkpt_stop * cfg.chkpt_interval

def kill_chkpt(cfg):
    """The train-time eval index the kill check runs at (kill-thresh, a fraction of the run, rounded up to
    the nearest checkpoint: ceil(kill-thresh * n_chkpts)), or None with the check off. An index of n_chkpts
    lands on the final eval, where there is nothing left to cut short, so it never kills."""
    kill_thresh = cfg.operational["kill-thresh"]
    if kill_thresh is None:
        return None
    # rounded first so float noise (0.7 * 10 = 7.000000000000001) can't push the ceiling one eval late
    return math.ceil(round(kill_thresh * cfg.general["n-chkpts"], 6))


@contextmanager
def _rng_untouched():
    """Run an eval so that it leaves no trace on the random number generators: their states -- the four a checkpoint
    saves (ArtifactManager.save_rng_states) -- are put back on the way out. What an eval draws varies with things
    the training run must not depend on: a base eval computed here draws where one loaded from base_eval_cache/
    does not, and so do a viz trial's projections and an eval loader's first iterator. With every eval run this
    way the training stream is the seed's alone -- the same trial trains the same whether its base eval ran or
    was cached."""
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), np.random.get_state(), random.getstate())
    yield
    torch.set_rng_state(rng[0])
    torch.cuda.set_rng_state_all(rng[1])
    np.random.set_state(rng[2])
    random.setstate(rng[3])

class TrainPipeline:
    """DDP rank discipline: every undecorated method is entered by ALL ranks and may run
    collectives (all_reduce / all_gather / sharded t-SNE), so no caller may rank-gate one.
    Every @rank0 method holds rank-0-only side effects (artifact writes, logging, TrialData
    access -- self.data is None off rank 0) and must never run a collective. @rank0 is the
    single gate: no inline dist.get_rank() gating in this class (display-only flags like
    tqdm's disable are fine -- every rank still executes the same work)."""

    def __init__(
        self,
        modelw,
        config,
        resume_state=None,
        trial_state=None,
        local_rank=0,
    ):

        self.modelw = modelw
        self.cfg = config
        self._resume_state = resume_state
        self._local_rank = local_rank

        index_data, _, enc2cid = spawn_partition_data(config=self.cfg, partition=self.cfg.split["train-pt"])
        text_template_train = get_text_template(self.cfg.general["text-template"]["train"], dataset=self.cfg.dataset)
        self.dataloader = spawn_dataloader(
            index_data=index_data,
            enc2cid=enc2cid,
            text_template=text_template_train,
            config=self.cfg,
            shuffle=True,
            drop_last=True,
            img_pp=self.modelw.img_pp_train,
            persistent_workers=self.cfg.hw.persistent_workers["train"],
        )

        self.eval_enabled = self.cfg.split["train-pt"] != "trainval"
        # manifold viz runs for a window of each arm/coord/dataset group's seed sweep: the manifold-viz.n-seeds
        # seeds starting at manifold-viz.n-seeds-offset. A window the sweep hasn't reached selects nothing (no
        # error, no warning) -- raising the study's seed count later pulls those trials into it.
        # Viz is derived from eval embeddings, so the no-eval trainval phase never runs it.
        seed_off = self.cfg.manifold_viz["n-seeds-offset"]
        self._manifold_viz = self.eval_enabled and seed_off <= self.cfg.idx_seed < seed_off + self.cfg.manifold_viz["n-seeds"]
        if self.eval_enabled:
            text_template_eval = get_text_template(self.cfg.general["text-template"]["eval"], dataset=self.cfg.dataset)
            self.eval_pipe = EvaluationPipeline(self.cfg, text_template_eval, self.modelw.img_pp_inf)
        else:
            self.eval_pipe = None

        self.lr_warmup = round(self.cfg.lr["warmup"] * self.cfg.example_volume)  # warmup fraction -> examples
        self.init_opt_and_lr_sched()
        self.n_batches_seen = 0
        self._block_tally = {"batches": 0, "batches_skipped": 0, "coverage": {}}  # block-res coverage since the last checkpoint (_print_block_coverage)
        self.chkpt_thresh = self.cfg.chkpt_interval
        self.examps_stop = examps_stop(self.cfg)
        self._chkpt_gen = ArtifactManager.resume_gen  # the last checkpoint's generation (utils.chkpt); every rank counts alike
        self._n_batches_chkpt = None  # n_batches_seen at the last checkpoint this run wrote
        self._kill_chkpt = kill_chkpt(self.cfg)
        self._killed = False  # whether the trial was killed at its kill checkpoint (kill-thresh)
        self.lr_init_nom = self.cfg.lr["init"]

        self.n_examps_seen = 0
        self.idx_epoch = 0
        self.timer_train = Timer()
        self.time_tracker = TimeTracker()

        self.data = self._init_trial_data(trial_state)  # TrialData on rank 0; None elsewhere
        self._logit_scalars_tracked = self._tracked_logit_scalars()
        self._batch_diag = self.cfg.reporting["batch-diagnostics"]
        self._params_prev = None  # pre-step parameter snapshot, allocated on the first step

        if resume_state is not None:
            self.n_examps_seen = resume_state["n_examps_seen"]
            self.n_batches_seen = resume_state["n_batches_seen"]
            self._killed = resume_state["killed"]
            self.idx_epoch = max(0, resume_state["idx_epoch"] - 1)
            self.chkpt_thresh = resume_state["chkpt_thresh"]
            self.time_tracker.load_state_dict(resume_state["times"])
            self.opt.load_state_dict(resume_state["optimizer"])
            for state in self.opt.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.cfg.device)
            self.lr_sched.load_state_dict(resume_state["lr_sched"])

    def init_opt_and_lr_sched(self):

        # logit scalars (scale/bias) train at lr * loss.logits.scalars.lr-factor, decay-decoupled
        scalar_factor = self.cfg.loss["logits"]["scalars"]["lr-factor"]

        # embeddings kept out of weight decay, by name suffix (all but the CLS token are >= 2-D, so the 1-D rule below misses them)
        embed_suffixes = (
            "positional_embedding",  # open_clip towers: CLIP vision & text, SigLIP text
            "pos_embed",             # timm trunk: SigLIP vision
            "class_embedding",       # open_clip tower: CLIP vision's CLS token
        )
        wd_excl = self.cfg.opt["wd-excl"]
        if wd_excl["text-vocab"]:
            embed_suffixes += ("token_embedding.weight",)  # text vocabulary table
        if wd_excl["siglip"]["pooling-query"]:
            embed_suffixes += ("attn_pool.latent",)  # timm trunk: SigLIP's attention-pool probe

        params_decay, params_no_decay, params_scalar = [], [], []
        for name, param in self.modelw.model.named_parameters():
            if not param.requires_grad:
                continue
            leaf = name.split(".")[-1]  # DDP prefixes names with "module."
            if leaf in ("logit_scale", "logit_bias", "logit_scale2", "logit_bias2"):
                params_scalar.append(param)
            # decoupled weight decay ~ decoupling biases & affine params, and the embeddings
            elif name.endswith(".bias") or param.ndim == 1 or "norm" in name.lower() or name.endswith(embed_suffixes):
                params_no_decay.append(param)
            else:
                params_decay.append(param)

        lr_init_nom = self.cfg.lr["init"]
        param_groups = [
            {"params": params_decay,    "weight_decay": self.cfg.opt["wd"], "lr": lr_init_nom},
            {"params": params_no_decay, "weight_decay": 0.0,                "lr": lr_init_nom},
        ]
        if params_scalar:
            param_groups.append({"params": params_scalar, "weight_decay": 0.0, "lr": lr_init_nom * scalar_factor})

        self.opt = torch.optim.AdamW(
            param_groups, 
            lr=lr_init_nom,
            betas=(self.cfg.opt["beta1"], self.cfg.opt["beta2"]),
            eps=self.cfg.opt["eps"],
        )

        lr_init = self.opt.param_groups[0]["lr"]
        decay_factor = self.cfg.lr["decay-factor"]
        eta_min = 0.0 if decay_factor is None else lr_init * float(decay_factor)
        total_steps = max(1, math.ceil(self.cfg.example_volume / self.cfg.general["batch-size"]) - math.ceil(self.lr_warmup / self.cfg.general["batch-size"]))
        self.lr_sched = CosineAnnealingLR(self.opt, T_max=total_steps, eta_min=eta_min)

    def _update_lr_warmup(self) -> float:
        # warmup holds until the cosine's first step, so the batch that reaches lr_warmup is set to the full
        # base LRs (frac capped at 1): CosineAnnealingLR's recursive form scales its whole curve by the LR it
        # starts from, so leaving that batch at the previous batch's fraction would lower the peak for the run
        if self.lr_warmup == 0 or self.lr_sched.last_epoch > 0:
            lr = self.opt.param_groups[0]["lr"]
        else:
            frac = min(self.n_examps_seen / self.lr_warmup, 1.0)
            lr = self.lr_init_nom * frac
            # per-group bases so the logit scalars keep their lr-factor through warmup
            for pg, lr_base in zip(self.opt.param_groups, self.lr_sched.base_lrs):
                pg["lr"] = lr_base * frac
        return lr

    @rank0
    def _init_trial_data(self, trial_state):
        if self._resume_state is not None and trial_state is not None:
            return TrialData.resume(ArtifactManager.dpath_trial, trial_state)
        return TrialData(ArtifactManager.dpath_trial)

    @rank0
    def _record_eval(self, eval_metrics, time_eval):
        self.data.eval_metrics = eval_metrics
        self.data.time_eval = time_eval

    def _restore_rng(self):
        """Put this rank's RNG states back where the resume checkpoint has them (ArtifactManager.save_rng_states).
        The checkpoint may be from a run on another number of GPUs (a campaign resumed under allow-mixed-gpus):
        a rank it holds no state for keeps the state it has, and of the GPU generators it holds -- one per GPU of
        the run that wrote it -- those this run has are restored."""
        rng = ArtifactManager.load_rng_state(self._local_rank)
        if rng is None:
            return
        torch.set_rng_state(rng["rng_cpu"])
        torch.cuda.set_rng_state_all(rng["rng_cuda"][:torch.cuda.device_count()])
        np.random.set_state(rng["rng_numpy"])
        random.setstate(rng["rng_random"])

    def _stop_requested(self):
        """Whether a stop has been requested (utils.stop; always False with the mechanism off), as one answer for
        every rank. Each rank polls the stop file for itself, and a request can land between two ranks' polls of the
        same batch -- so what the ranks saw is reduced (COLLECTIVE), and they stop at the same batch or train on
        together."""
        if not stop_enabled():
            return False
        seen = torch.tensor(stop_requested(), device=self.cfg.device, dtype=torch.int32)
        dist.all_reduce(seen, op=dist.ReduceOp.MAX)
        return bool(seen.item())

    @rank0
    def _print_stop(self, idx_batch):
        print(f"\nStop requested: checkpointed at {self.n_examps_seen:,} examples (batch {idx_batch + 1} of this "
              f"pass); exiting unfinished -- the next launch resumes here.", flush=True)

    def _kill_verdict(self, eval_metrics):
        """Whether the trial is killed at this train-time eval (kill-thresh): no eval so far, this one
        included, has beaten the base eval's Native Global mAP. Rank 0 decides from its TrialData eval
        history (the base eval first, then every recorded train-time eval; restored across resumes) and the
        verdict is broadcast so every rank leaves the loop together."""
        verdict = [None]
        if dist.get_rank() == 0:
            history = self.data.data["eval"]["scores"]["native"]["comp"]["map"]["global"]
            verdict[0] = max([*history[1:], eval_metrics["scores"]["native"]["comp"]["map"]["global"]]) <= history[0]
        dist.broadcast_object_list(verdict, src=0)
        return verdict[0]

    @rank0
    def _tracked_logit_scalars(self):
        """{TrialData series -> model attribute} for the logit scalars that get a learning-curve panel:
        the scale always, frozen or not -- two series off the one parameter, scale (the alpha the
        logits carry) and logit_scale (the parameter itself, log alpha); a frozen one is a flat line,
        but it is the alpha the batch's target-implied bounds and gradient decomposition read against,
        so its figures keep the panel -- the bias only when the loss
        is BCE-family (inert under InfoNCE) and learnable: a frozen bias (or a non-parameter buffer)
        is left out -- a flat line says nothing there. Under separate logit scalars
        (utils.loss.sep_logit_scalars) loss2's term's pair is tracked alike, as scale2 / logit_scale2 /
        bias2. A learnable scale gets a third series, logit_scale_grad: the parameter's own signed .grad
        (_logit_scalar_values) -- a frozen one has none, which is also how the figures tell it is frozen
        (utils.report.plot_scale_curves), drawing its (actual) gradient panels flat zero."""
        model = self.modelw._unwrapped_model
        tracked = {}
        for suffix in ("", "2") if sep_logit_scalars(self.cfg.loss) else ("",):
            tracked[f"scale{suffix}"] = f"logit_scale{suffix}"
            tracked[f"logit_scale{suffix}"] = f"logit_scale{suffix}"
            if getattr(model, f"logit_scale{suffix}").requires_grad:
                tracked[f"logit_scale{suffix}_grad"] = f"logit_scale{suffix}"
            if self.cfg.loss["crit"] in ("bce", "bif-bce") and getattr(model, f"logit_bias{suffix}").requires_grad:
                tracked[f"bias{suffix}"] = f"logit_bias{suffix}"
        return tracked

    @rank0
    def _logit_scalar_values(self):
        # the scale series carries the alpha the logits carry: exp(logit_scale) (the quantity scale.init specifies),
        # capped at 100 under loss.logits.scalars.scale.clamp as compute_logits applies it -- so a held clamp reads as
        # the series pinned at the cap (the raw parameter above it, its gradient zero); the logit_scale series
        # is that raw parameter as the model holds it (log alpha: no exp, no clamp) and the bias series the raw
        # bias. Read by the train loop BEFORE the batch's optimizer step, so a point carries the value the
        # batch's logits -- and its batch_stats (dscale*, kl*, scale_req*) -- were computed under, not the
        # post-update one.
        # The *_grad series is the parameter's own signed .grad at that same point: after the batch's backward
        # (DDP-synced on either loss path; the chunked one backpropagates and syncs inside batch_step_chunked),
        # before the optimizer step, and this batch's alone (zero_grad(set_to_none) opens every iteration) --
        # with no grad scaler (bf16), accumulation or clipping between, exactly what the optimizer consumes.
        # It is the measurement; the dscale / dlogscale strips are an analytical decomposition built from the
        # blended target distribution, which carries neither a term's blend coefficient (the primary term's
        # 1 - lambda under separate scalars) nor loss.unitless' 1 / L, and so cannot stand in for it
        model = self.modelw._unwrapped_model
        values = {}
        for key, attr in self._logit_scalars_tracked.items():
            if key.endswith("_grad"):
                values[key] = getattr(model, attr).grad.item()
                continue
            value = getattr(model, attr).detach()
            if key.startswith("scale"):
                if self.cfg.loss["logits"]["scalars"]["scale"]["clamp"]:
                    value = value.clamp(max=math.log(100))
                value = value.exp()
            values[key] = value.item()
        return values

    @rank0
    def _record_train_batch(self, lr, loss, loss_raw, grad_norm_model, delta_norm_model, batch_stats,
                            grad_sum_sim, logit_scalars):
        # the batch logs still get every stat (incl. the targ point stats sim_targ.log prints); of the
        # targ stats the curve series keep only the histogram -- for every target, a lone sp / mp one's
        # 0/1 indicator included
        if batch_stats is not None:
            batch_stats = {
                key: val for key, val in batch_stats.items()
                if not key.startswith("targ") or key == "targ_hist"
            }
        # loss.xnce.block-res' record of the batch (utils.loss.InfoNCECriterion.block_stats: the
        # correction(s) applied and each term's [applied, feasible, skipped] anchor-row coverage), recorded
        # whether or not the sim-targ-stats diagnostics are on, and tallied for the checkpoint summary
        block_stats = self.modelw.crit.block_stats
        if block_stats is not None:
            batch_stats = {**(batch_stats or {}), **block_stats}
            self._block_tally["batches"] += 1
            self._block_tally["batches_skipped"] += any(cov[2] > 0.0 for cov in block_stats["block_coverage"])
            for k, cov in enumerate(block_stats["block_coverage"]):
                tally = self._block_tally["coverage"].setdefault(k, [0.0, 0.0, 0.0])
                for i in range(3):
                    tally[i] += cov[i]
        # the variance penalty the batch's loss carried, unweighted, as its [image, text] values
        # (VLMWrapper.var_penalty): None while loss.vicreg.var is off; and its decorrelation penalty, unweighted too,
        # as [image, text, isotropic reference] (VLMWrapper.decorr_penalty): None while loss.vicreg.decorr is off
        var_penalty = self.modelw.var_penalty
        decorr_penalty = self.modelw.decorr_penalty
        self.data.update_train_batch(
            self.n_examps_seen,
            lr=lr,
            loss_train=loss,
            loss_raw_train=loss_raw,
            var_penalty=None if var_penalty is None else var_penalty.tolist(),
            decorr_penalty=None if decorr_penalty is None else decorr_penalty.tolist(),
            grad_norm_model=grad_norm_model,
            delta_norm_model=delta_norm_model,
            batch_stats=batch_stats,
            grad_sum_sim=grad_sum_sim,
            logit_scalars=logit_scalars,
        )

    @rank0
    def _save_eval_data(self, dpath):
        ArtifactManager.save_eval_data(dpath, self.data.eval_metrics)

    @rank0
    def _write_base_eval(self, entry, eval_metrics):
        # materialize the base-eval cache entry into eval/all/0/ so base is a uniform member of the
        # eval sequence the render pass sweeps. The per-regime metrics files always (every trial records
        # its base eval, written from eval_metrics as eval 0 so base carries the shared fields too);
        # projections + embs only for viz trials -- a non-viz trial computes none of its own projections,
        # so it mustn't inherit the cache's base projections either, and its cache hit is gated on the
        # entry carrying them (require_projections/require_embs). On a fresh base eval the npz files were
        # computed straight into base's viz/cache/ (already on disk, skipped here); only a cache hit writes them.
        dst = dpath_eval_seq(ArtifactManager.dpath_trial) / "0"
        ArtifactManager.save_eval_data(dst, eval_metrics)
        dpath_cache = dpath_viz_cache(dst)
        if self._manifold_viz:
            dpath_cache.mkdir(parents=True, exist_ok=True)
        if self._manifold_viz and not (dpath_cache / "projections.npz").exists():
            save_npz(dpath_cache / "projections.npz", **entry["projections"])
        if self._manifold_viz and not (dpath_cache / "embs.npz").exists():
            save_npz(dpath_cache / "embs.npz", **entry["embs"])

    def _compute_projections_timed(self, eval_bundles, dpath_cache):
        # COLLECTIVE (sharded t-SNE) -- every rank enters; elapsed folds into the viz_compute mean.
        # All ranks spend ~the same wall time here; only rank-0's tracker is persisted.
        # Return the training step's reserved-but-unallocated allocator pool to CUDA before the t-SNE's
        # transient kNN/repulsion chunk buffers allocate. empty_cache is a local allocator op (no
        # collective) so it can't desync.
        torch.cuda.empty_cache()
        with self.time_tracker.measure("viz_compute"):
            compute_projections(eval_bundles["id"], eval_bundles["ood"], dpath_cache, self.cfg.manifold_viz,
                                1 << self.cfg.hw.eval["tsne-chunk-log2"])

    def _viz_eval(self, eval_bundles, idx_eval):
        """Compute + cache this eval's manifold projections (COLLECTIVE -- every rank must enter) under
        eval/all/<idx_eval>/viz/cache/. Rendering from the cache is done off-process post-trial by the study render
        worker (tools/regen_manifold_viz.py), so no rank blocks in a collective while rank 0 renders."""
        self._compute_projections_timed(eval_bundles, dpath_viz_cache(dpath_eval_seq(ArtifactManager.dpath_trial) / str(idx_eval)))

    def _save_mid_eval(self, threshold_hit, eval_bundles):
        # _viz_eval -> compute_projections runs the sharded t-SNE collectively, so every rank must
        # enter here; the metrics write (_save_eval_data) is @rank0.
        idx_eval = threshold_hit // self.cfg.chkpt_interval
        self._save_eval_data(dpath_eval_seq(ArtifactManager.dpath_trial) / str(idx_eval))
        if self._manifold_viz:
            self._viz_eval(eval_bundles, idx_eval)

    @rank0
    def _print_log_eval(self, header):
        sys.stdout.write('\r')
        sys.stdout.flush()
        PrintLog.eval(
            self.data.eval_metrics,
            self.eval_pipe,
            eval_regimes(self.cfg.reporting),
            header=header,
            banner_suffix=f"[{self.cfg.idx_trial}/{self.cfg.n_trials_total}] ({self.cfg.campaign}/{self.cfg.study}/{self.cfg.phase}/{self.cfg.dataset}/{self.cfg.arm}/{self.cfg.coord}/{self.cfg.idx_seed + 1})",
            n_examps_seen=self.n_examps_seen,
            time_eval=self.data.time_eval,
            time_eval_avg=self.time_tracker.mean("eval"),
        )

    def _checkpoint(self, header, idx_batch, final=False, stop=False):
        """One checkpoint = one generation (utils.chkpt): rank 0's state (_checkpoint_writes), then every rank's
        own RNG state, go into a new generation dir beside the last committed one, and only once all of it is on
        disk -- the barrier -- does rank 0 publish it as the resume point (_checkpoint_commit). A kill, or a failed
        write on any rank, anywhere before that leaves the last committed checkpoint as it was.
        `stop`: a requested stop's checkpoint (utils.stop) -- the resume state alone, with no eval behind it."""
        # the memory snapshot all-reduces across ranks, so every rank must enter; the writes are @rank0
        mem = snapshot_memory(self.cfg.device)
        self._chkpt_gen += 1
        self._checkpoint_writes(header, idx_batch, final, stop)
        ArtifactManager.save_rng_states(self._local_rank, self._chkpt_gen)
        dist.barrier()  # every rank's part of the generation is on disk
        self._checkpoint_commit(mem)
        dist.barrier()  # the checkpoint is committed before any rank moves on
        self._n_batches_chkpt = self.n_batches_seen

    @rank0
    def _checkpoint_writes(self, header, idx_batch, final, stop):
        if not stop:  # a stop's checkpoint follows no eval: nothing to record, log or plot
            if self.eval_enabled:
                self.data.update_eval(self.n_examps_seen)
                self._print_log_eval(header)
                self._save_eval_data(ArtifactManager.dpath_gen(self._chkpt_gen))
            self._print_block_coverage(header)

        self.data.save()
        ArtifactManager.save_train_state(self, idx_batch, self._chkpt_gen)
        ArtifactManager.save_trial_state(self.data, self._chkpt_gen)
        if not stop and (final or self.cfg.reporting["plot-every"] == "chkpt"):
            plot_metrics(self.data, ArtifactManager.dpath_trial, self.eval_pipe.nshot_bucket_names if self.eval_enabled else [], self.cfg.examps_per_epoch,
                         self.cfg.reporting["learning-curves"]["hpsm"], eval_regimes(self.cfg.reporting),
                         load_learning_curves_config_dict()["dpi"])

    @rank0
    def _checkpoint_commit(self, mem):
        ArtifactManager.commit_checkpoint(self._chkpt_gen, dist.get_world_size(), self.n_examps_seen)
        # the trial's and the study's metadata follow the commit: the progress trial_metadata.json records is
        # then always a committed checkpoint's, which ArtifactManager.set_paths holds a checkpoint-less trial dir to
        ArtifactManager.save_metadata_trial(self.data, self.idx_epoch, self.time_tracker, self.n_examps_seen // self.cfg.examps_per_epoch, self.cfg.general["n-epochs"], self.cfg.general["n-chkpts"], self.n_examps_seen, mem, self._killed)
        ArtifactManager.update_campaign_time()
        ArtifactManager.update_campaign_memory(mem)

    def _print_block_coverage(self, header):
        """One line per checkpoint (rank 0, from _checkpoint_writes) on loss.xnce.block-res' coverage since
        the last: per loss term, the mean anchor-row fractions the correction was applied to / found feasible /
        SKIPPED (utils.loss.infonce_train_resid), and how many batches had a skipped row. A run that skips is a
        PARTIALLY blocked ablation, and this is where that shows -- without a line per batch."""
        tally = self._block_tally
        if tally["batches"] == 0:
            return
        per_term = "; ".join(
            f"term {k}: applied {cov[0] / tally['batches']:.1%}, feasible {cov[1] / tally['batches']:.1%}, "
            f"skipped {cov[2] / tally['batches']:.1%}"
            for k, cov in sorted(tally["coverage"].items())
        )
        print(f"[{header}] block-res coverage over {tally['batches']} batches, {tally['batches_skipped']} with "
              f"skipped rows -- {per_term}", flush=True)
        self._block_tally = {"batches": 0, "batches_skipped": 0, "coverage": {}}

    def _step_train(self, imgs_sb, texts_sb, class_encs_sb, targ_data_sb):
        if self.cfg.loss_chunk_size is not None:
            # tiled path: encoder forward, loss, AND backward happen inside (representation gradients),
            # so no loss.backward() here. Autocast + DDP grad sync are handled internally. The sims slot
            # already carries the grad_sum_sim float, accumulated tile-by-tile (and, under InfoNCE,
            # batch_stats the measured sim-grad entropies the full-batch branch below adds).
            loss, loss_raw, embs_img_b, embs_txt_b, logits, _, batch_stats, grad_sum_sim = self.modelw.batch_step_chunked(
                imgs_sb, texts_sb, class_encs_sb, targ_data_sb
            )
            return loss, loss_raw, embs_img_b, embs_txt_b, logits, batch_stats, grad_sum_sim
        if self.cfg.hw.mixed_prec:
            with autocast(device_type=self.cfg.device.type, dtype=torch.bfloat16):
                loss, loss_raw, embs_img_b, embs_txt_b, logits, _, batch_stats, sims = self.modelw.batch_step(
                    imgs_sb, texts_sb, class_encs_sb, targ_data_sb
                )
        else:
            loss, loss_raw, embs_img_b, embs_txt_b, logits, _, batch_stats, sims = self.modelw.batch_step(
                imgs_sb, texts_sb, class_encs_sb, targ_data_sb
            )
        loss.backward()
        if not self._batch_diag["sim-grad-sums"]:  # no grads were retained on the sims
            return loss, loss_raw, embs_img_b, embs_txt_b, logits, batch_stats, None
        with torch.no_grad():
            # .float(): the retained grads are bf16 under mixed_prec, and casting the SUM result back
            # to bf16 quantizes it (~3 significant digits)
            # aggregate over the branch tuple: one branch non-bifurcated; for bif-bce the two
            # un-halved branches each carry the full incoming grad, so the aggregate reads 2x the
            # non-bifurcated sum(dL/dsim) -- consistent with the 2x loss reading. A branch with no
            # retained grad (e.g. the t2i branch under a frozen text tower) contributes nothing.
            grad_sum_sim = sum(s.grad.float().sum().item() for s in sims if s.grad is not None)
            # the entropies of that gradient beside the batch stats' analytic ones (the sim_grad_entropy figure's
            # (actual) panels): an InfoNCE loss only, whose one branch carries it, where the stats are on and the
            # sims took a gradient at all (both towers frozen: none)
            if batch_stats is not None and self.cfg.loss["crit"] == "xnce" and sims[0].grad is not None:
                batch_stats.update(sim_grad_entropies_actual(sims[0].grad))
        return loss, loss_raw, embs_img_b, embs_txt_b, logits, batch_stats, grad_sum_sim

    def _step_optimizer(self):
        """Take the optimizer step and return ||delta theta||, the L2 norm of the resulting parameter
        update. Distinct from ||grad theta||: Adam rescales per parameter, so the step length is set
        by the LR and the moment ratio rather than by the raw gradient magnitude -- the two can move
        in opposite directions. Measured against a pre-step snapshot, which is optimizer-agnostic
        (no reliance on AdamW's internals) at the cost of one extra copy of the trainable params;
        the buffers are allocated once and reused, so there's no per-step allocation churn.
        With reporting.batch-diagnostics.delta-norm-model off the snapshot/delta is skipped entirely (returns None)."""
        if not self._batch_diag["delta-norm-model"]:
            self.opt.step()
            return None
        params = [p for p in self.modelw.model.parameters() if p.requires_grad]
        if self._params_prev is None:
            self._params_prev = [torch.empty_like(p) for p in params]
        with torch.no_grad():
            for buf, p in zip(self._params_prev, params):
                buf.copy_(p.detach())
        self.opt.step()
        with torch.no_grad():
            total = torch.zeros((), device=params[0].device)
            for buf, p in zip(self._params_prev, params):
                total += (p.detach() - buf).pow(2).sum()  # accumulate on-device; single host sync at the end
        return total.sqrt().item()

    def train(self):
        try:

            if self._resume_state is None:
                mem = snapshot_memory(self.cfg.device)  # COLLECTIVE -- every rank must enter
                ArtifactManager.save_metadata_trial(self.data, self.idx_epoch, self.time_tracker, self.n_examps_seen // self.cfg.examps_per_epoch, self.cfg.general["n-epochs"], self.cfg.general["n-chkpts"], self.n_examps_seen, mem, self._killed, init_flag=True)
                if self.eval_enabled:
                    PrintLog.texts_eval(self.eval_pipe)

            # BASE EVAL

            if self._resume_state is None and self.eval_enabled:
                with _rng_untouched():  # computed or cached, the base eval leaves the training stream where it was
                    cached = ArtifactManager.load_base_eval_cache(self.cfg, require_projections=self._manifold_viz, require_embs=self._manifold_viz)  # @rank0; None elsewhere
                    # single-source the hit/miss decision: a concurrent study's cache write landing between
                    # independent per-rank reads would split the branch, and the miss branch enters collective
                    # ops (evaluate / sharded t-SNE) that every rank must join. On a hit rank 0 also runs the
                    # loss-side pass over the entry's cached base embeddings (collective-free) -- the base eval's
                    # loss_raw / sim_targ under THIS trial's loss config and its emb stats over this trial's bins, which
                    # the entry cannot carry (its combo key excludes the loss and the reporting config) -- and the
                    # small eval_metrics dict is broadcast; the bulky
                    # projections/embs stay on rank 0, the only rank that writes base/.
                    sync = [None]
                    if cached is not None:
                        loss_inputs = {
                            partition: {k: v.to(self.modelw.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                            for partition, inputs in cached["loss_inputs"].items()
                        }
                        sync[0] = {"scores": cached["metrics"]["scores"],
                                   **self.eval_pipe.loss_metrics(self.modelw, loss_inputs)}
                    dist.broadcast_object_list(sync, src=0)
                    hit = sync[0] is not None
                    if hit:
                        eval_metrics = sync[0]
                        time_eval = None  # cached base eval was not run; don't pollute eval-time mean
                        entry = cached
                    else:
                        eval_metrics, time_eval, eval_bundles, loss_inputs = self.eval_pipe.evaluate(
                            self.modelw,
                            collect_eval_bundles=self._manifold_viz,
                            collect_loss_inputs=True,
                        )
                        if self._manifold_viz:
                            self._viz_eval(eval_bundles, 0)  # projections + embs straight into the base eval dir
                        entry = ArtifactManager.save_base_eval_cache(self.cfg, eval_metrics, loss_inputs)  # rank0 gets the entry back; None elsewhere
                    self._write_base_eval(entry, eval_metrics)  # base -> eval/all/0 (uniform member of the eval sequence)
                if time_eval is not None:
                    self.time_tracker.add("eval", time_eval)
                self._record_eval(eval_metrics, time_eval)
                header = f"0/{self.cfg.general['n-chkpts']}" + (" - Cached" if hit else "")
                self._checkpoint(header=header, idx_batch=-1)
            elif self._resume_state is not None:
                # Resuming from base-eval checkpoint (no training done yet): restore RNG before epoch loop
                if self._resume_state["idx_epoch"] == 0 and self._resume_state["idx_batch"] == -1:
                    self._restore_rng()
                    self._resume_state = None

            for _ in range(self.cfg.n_passes - self.idx_epoch):
                # a resume can land past examps_stop (crash between the last checkpoint and process exit);
                # the in-loop stop checks sit after a batch trains, so guard here or the resumed trial
                # trains one extra batch past its stop and re-saves the drifted state every attempt.
                # Likewise a resume of a killed trial (crash after its kill checkpoint) must not train on.
                if self._killed or self.n_examps_seen >= self.examps_stop:
                    break
                self.timer_train.start()
                self.idx_epoch += 1

                epoch_first, epoch_last = pass_epoch_span(self.cfg, self.idx_epoch)
                PrintLog.batch_logs_epoch_header(epoch_first, epoch_last, self.cfg.general["n-epochs"])
                epoch_label = f"{epoch_last}" if epoch_first == epoch_last else f"{epoch_first}-{epoch_last}"

                # Let samplers know current epoch (crucial for shuffling)
                sampler = getattr(self.dataloader, "sampler", None)
                if isinstance(sampler, DistributedSampler):
                    sampler.set_epoch(self.idx_epoch)

                self.modelw.model.train()

                loss_mean = RunningMean()
                loss_raw_mean = RunningMean()
                data_wait = [0.0]

                for idx_batch, data_sb in enumerate(pbar := tqdm(
                    _timed_next(self.dataloader, data_wait),
                    total=len(self.dataloader),
                    desc=f"Train ({epoch_label}/{self.cfg.general['n-epochs']})",
                    leave=False,
                    disable=(dist.get_rank() != 0),
                    file=sys.stdout,
                )):
                    # Skip already-processed batches when resuming the interrupted epoch;
                    # on the last skipped batch restore RNG to match original run state.
                    if (
                        self._resume_state is not None
                        and self.idx_epoch == self._resume_state["idx_epoch"]
                        and idx_batch <= self._resume_state["idx_batch"]
                    ):
                        if idx_batch == self._resume_state["idx_batch"]:
                            self._restore_rng()
                            self._resume_state = None
                        continue

                    imgs_sb, texts_sb, class_encs_sb, targ_data_sb = data_sb

                    if self.idx_epoch == 1 and idx_batch == 0:
                        PrintLog.texts(texts_sb)

                    imgs_sb = self.modelw.prep_imgs(imgs_sb)  # uint8 -> device, fp32, normalized
                    class_encs_sb = class_encs_sb.to(self.cfg.device, non_blocking=True)
                    B = imgs_sb.size(0) * dist.get_world_size()
                    self.n_examps_seen += B

                    lr = self._update_lr_warmup() if self.lr_warmup > 0 else self.opt.param_groups[0]["lr"]

                    self.opt.zero_grad(set_to_none=True)
                    loss, loss_raw, embs_img_b, embs_txt_b, logits, batch_stats, grad_sum_sim = self._step_train(
                        imgs_sb,
                        texts_sb,
                        class_encs_sb,
                        targ_data_sb,
                    )
                    grad_norm_model = None
                    if self._batch_diag["grad-norm-model"]:
                        with torch.no_grad():
                            grad_norm_model = model_grad_l2_norm(self.modelw.model)
                    # the logit scalars are read before the step: batch_stats came out of the forward pass
                    # under this alpha, so the scale / bias series (and scale_bias.log's line) line up with
                    # the dscale / KL / scale_req points (and the grad_norm / sim_targ lines) of the same
                    # batch rather than sitting one update ahead of them
                    logit_scalars = self._logit_scalar_values()
                    logit_scalars_log = PrintLog.batch_logit_scalars(self.modelw.model)
                    # the step is taken before logging so the line can carry the update norm too;
                    # grads survive it (zero_grad only runs at the top of the next iteration)
                    delta_norm_model = self._step_optimizer()
                    PrintLog.batch(idx_batch, lr, loss, embs_img_b, embs_txt_b, logits, logit_scalars_log,
                                   grad_norm_model, delta_norm_model, batch_stats, self.modelw.text_toks,
                                   self._batch_diag)

                    if self.n_examps_seen >= self.lr_warmup:
                        self.lr_sched.step()

                    with torch.no_grad():
                        loss = loss.detach().item()
                        loss_raw = loss_raw.detach().item()
                        loss_mean.update(loss)
                        loss_raw_mean.update(loss_raw)
                        self.n_batches_seen += 1

                    self._record_train_batch(lr, loss, loss_raw, grad_norm_model, delta_norm_model, batch_stats,
                                             grad_sum_sim, logit_scalars)

                    if self.n_examps_seen >= self.chkpt_thresh:
                        pbar.clear()
                        self.timer_train.stop()

                        while self.n_examps_seen >= self.chkpt_thresh:
                            threshold_hit = self.chkpt_thresh
                            self.chkpt_thresh += self.cfg.chkpt_interval

                        # skip the last train-time eval+checkpoint (idx >= n_chkpts) -- the final
                        # eval+checkpoint right below cover eval<n_chkpts> at example_volume
                        if threshold_hit // self.cfg.chkpt_interval < self.cfg.general["n-chkpts"]:
                            # TRAIN-TIME EVAL
                            if self.eval_enabled:
                                with _rng_untouched():
                                    eval_metrics, time_eval, eval_bundles, _ = self.eval_pipe.evaluate(
                                        self.modelw,
                                        loss_flag=True,
                                        collect_eval_bundles=self._manifold_viz,
                                    )
                                    self.time_tracker.add("eval", time_eval)
                                    self._record_eval(eval_metrics, time_eval)
                                    self._save_mid_eval(threshold_hit, eval_bundles)
                                # KILL CHECK (kill-thresh): a trial that has not beaten its base eval by
                                # this checkpoint ends here -- this checkpoint is its final one (plots,
                                # trial_metadata.json's killed: true) and the final eval below is skipped
                                if threshold_hit // self.cfg.chkpt_interval == self._kill_chkpt and self._kill_verdict(eval_metrics):
                                    self._killed = True
                            self._checkpoint(
                                header=f"{threshold_hit // self.cfg.chkpt_interval}/{self.cfg.general['n-chkpts']}" + (" - Killed" if self._killed else ""),
                                idx_batch=idx_batch,
                                final=self._killed,
                            )

                        self.timer_train.start()
                        pbar.refresh()

                    # REQUESTED STOP (opt-in: utils.stop) -- honored here, at a batch boundary (the same one on every
                    # rank: _stop_requested), after whatever eval + checkpoint this batch owed: the state is saved as
                    # a checkpoint a resume picks up mid-pass (no eval, no plots; the eval schedule, the kill check
                    # and the stop thresholds are untouched), unless this batch's own checkpoint just saved it, and
                    # the trial exits unfinished. A killed trial is over already and runs out instead.
                    if self._stop_requested() and not self._killed:
                        pbar.clear()
                        if self._n_batches_chkpt != self.n_batches_seen:
                            self._checkpoint(header=None, idx_batch=idx_batch, stop=True)
                        self._print_stop(idx_batch)
                        raise TrialStopped

                    if self._killed or self.n_examps_seen >= self.examps_stop:
                        break

                # EPOCH DONE

                self.timer_train.stop()
                time_train = self.timer_train.get_elapsed_time()
                self.timer_train.reset()
                self.time_tracker.add("train", time_train)

                # gather per-rank dataloader wait so rank0 can log all ranks (collective: every rank must reach this)
                wait_t = torch.tensor([data_wait[0]], device=self.cfg.device)
                waits = [torch.zeros_like(wait_t) for _ in range(dist.get_world_size())]
                dist.all_gather(waits, wait_t)
                time_data_wait_ranks = [w.item() for w in waits]

                PrintLog.epoch(
                    time_train,
                    self.time_tracker.mean("train"),
                    time_data_wait_ranks,
                    loss_mean.value(),
                    loss_raw_mean.value(),
                    self.n_examps_seen,
                    epoch_first,
                    epoch_last,
                    self.cfg.general["n-epochs"],
                )

                if self._killed or self.n_examps_seen >= self.examps_stop:
                    break  # killed, or chkpt_stop reached mid-pass (trainval phase): no further passes

            # FINAL EVAL -- a killed trial's kill checkpoint was its final one: nothing left to evaluate or write

            if self.eval_enabled and not self._killed:
                eval_metrics, time_eval, eval_bundles, _ = self.eval_pipe.evaluate(
                    self.modelw,
                    loss_flag=True,
                    collect_eval_bundles=self._manifold_viz,
                )
                self.time_tracker.add("eval", time_eval)
                self._record_eval(eval_metrics, time_eval)
                self._save_eval_data(ArtifactManager.dpath_eval_final)
                if self._manifold_viz:
                    self._viz_eval(eval_bundles, self.cfg.general["n-chkpts"])  # COLLECTIVE compute+cache; rendered post-trial off-process
            if not self._killed:
                self._checkpoint(
                    header=f"{self.cfg.general['n-chkpts']}/{self.cfg.general['n-chkpts']}",
                    idx_batch=-1,
                    final=True,
                )
            dist.barrier()

            PrintLog.trial_time(self.data)

        finally:
            PrintLog.close_logs()

@rank0
def _deliver_base_model(cfg, modelw, mem):
    """chkpt_stop 0 -- the pick's BASE eval won its refine checkpoint selection (checkpoint 0 is the pretrained
    model, a selection candidate like any other: report.update_chkpt_selection), so the trainval phase's
    deliverable is that pretrained model itself. It is saved untrained as model.pt and the trial trains not at
    all. The trial dir is still filled out like a completed trainval trial's, its training telemetry empty --
    there is no run behind it: a TrialData that recorded no batch, hence a data_trial.pkl of empty series and
    blank learning curves (the figures whose series went unrecorded get none, as for any trial not recording
    them). The coord-level files are already written, and the runner's normal success path (rmtree chkpts/ +
    mark-complete) closes the trial out."""
    data = TrialData(ArtifactManager.dpath_trial)
    ArtifactManager.save_model(modelw)
    data.save()
    ArtifactManager.save_metadata_trial(data, 0, TimeTracker(), 0, cfg.general["n-epochs"], cfg.general["n-chkpts"], 0, mem, False, init_flag=True,
                                        base_selected=True)
    plot_metrics(data, ArtifactManager.dpath_trial, [], cfg.examps_per_epoch,
                 cfg.reporting["learning-curves"]["hpsm"], eval_regimes(cfg.reporting), load_learning_curves_config_dict()["dpi"])

def _stamp(msg):
    """Rank-tagged, flushed startup breadcrumb. Trial startup has hung with ranks stuck at different steps
    (ranks stalled in the model load while the rest timed out in DDP init's param-verify allgather), so each
    rank stamps every startup step: in a hung trial, a rank's last stamp in the slurm log names its stuck step."""
    print(f"[rank {dist.get_rank()} | {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run_training(cfg):
    local_gpu_rank, device = setup_ddp(cfg.hw.pg_timeout)
    _stamp("startup: process group up")
    start_ram_peak_tracker(cfg.hw.ram_poll_interval)
    cfg.device = device  # set local device
    seed_libs(cfg.seed)
    apply_backend_flags(cfg.hw)
    configure_htargs(cfg.split["split"], cfg.split["train-pt"], cfg.general["batch-size"],
                     cfg.ht["kernel"], cfg.ht["exp"]["beta"], cfg.ht["shuffle"], cfg.seed)

    ArtifactManager.set_paths(cfg)
    dist.barrier()  # every rank has read the trial dir's state before rank0 clears a leftover one
    ArtifactManager.create_trial_dirs()
    dist.barrier()  # ensure rank0 finishes creating dirs before other ranks proceed
    ArtifactManager.save_metadata_coord(cfg)
    if cfg.reporting["logging"]:
        PrintLog.create_logs(ArtifactManager.dpath_trial / "logs", cfg.split["train-pt"] != "trainval",
                             cfg.reporting["batch-diagnostics"], cfg.loss["crit"] == "xnce")
    PrintLog.init_train(cfg)

    _stamp("startup: building model")
    modelw = VLMWrapper.build(cfg, verbose=(dist.get_rank() == 0))
    _stamp("startup: model built")

    if cfg.chkpt_stop == 0:
        _deliver_base_model(cfg, modelw, snapshot_memory(device))  # COLLECTIVE snapshot -- every rank must enter
        cleanup_ddp()
        return

    modelw.crit = Criterion.build(
        cfg.loss, cfg.loss["loss1"], cfg.loss["loss2"], cfg.dataset, cfg.split["split"], cfg.split["train-pt"],
        device, cfg.general["batch-size"], cfg_fosa=cfg.fosa,
    )

    resume_state = None
    trial_state = None
    if ArtifactManager.resuming:
        _stamp("startup: loading resume checkpoint")
        resume_state = ArtifactManager.load_train_state()
        modelw._unwrapped_model.load_state_dict(resume_state["model"])
        trial_state = ArtifactManager.load_trial_state()

    # freeze BEFORE the DDP wrap: the freeze loops match the unwrapped parameter names (DDP prefixes them
    # "module."), and DDP builds its reducer over the params trainable at wrap time -- a tower frozen after
    # the wrap never reports its grads ready, so the next backward errors; with the logit scalars frozen
    # too there is nothing left to train and DDP refuses to wrap at all
    modelw.freeze(cfg.model["freeze"]["text"], cfg.model["freeze"]["image"])
    _stamp("startup: wrapping DDP")
    modelw.model = DDP(modelw.model, device_ids=[local_gpu_rank], output_device=local_gpu_rank)

    _stamp("startup: building train pipeline (dataloaders + evaluators)")
    train_pipe = TrainPipeline(
        modelw, 
        cfg, 
        resume_state=resume_state, 
        trial_state=trial_state, 
        local_rank=local_gpu_rank,
    )
    _stamp("startup: ready, training begins")
    try:
        train_pipe.train()
    except TrialStopped:  # a requested stop, checkpointed: the trial is neither finished nor failed (utils.stop)
        cleanup_ddp()
        raise
    if cfg.phase == "trainval":
        # the trainval phase's product: the weights at the refine-selected checkpoint (chkpt_stop); it runs no evals,
        # so there is nothing to select or aggregate
        ArtifactManager.save_model(train_pipe.modelw)
    else:
        cfg_stats = get_config_stats()  # stats.yaml is render-time only: read live, not frozen into the study
        regimes = eval_regimes(cfg.reporting)  # the eval regimes the study has in play (frozen)
        # one trial's aggregation at a time, phase-wide (the updates are rank 0's alone, and so is the lock)
        with report_lock(ArtifactManager.dpath_phase) if dist.get_rank() == 0 else nullcontext():
            # reselects this coord/dataset's checkpoint over ALL its completed trials (this one included) and
            # rewrites their eval/sel/, so the aggregates below see the current selection
            update_chkpt_selection(regimes, cfg_stats)
            update_metric_stats(regimes, cfg_stats)
            # this trial's arm's (arm_summary) and dataset's (dataset_summary) pngs refresh at every trial completion,
            # over whatever trials are in -- mid-sweep their rows carry different trial counts, each row naming its
            # own; the phase workbooks (phase_summary) alone wait for the seed to complete across the whole matrix
            update_arm_metrics(cfg.dataset, cfg.arm, regimes, cfg_stats)
            update_dataset_metrics(cfg.dataset, regimes, cfg_stats)
            if seed_sweep_complete(cfg.idx_seed + 1):
                update_phase_metrics(regimes, cfg_stats)

    cleanup_ddp()
