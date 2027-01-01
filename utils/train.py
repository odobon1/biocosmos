from dataclasses import asdict
import math
import os
import time
import random
import numpy as np
import torch
import shutil

from utils.utils import (
    atomic_write,
    dir_lock,
    save_pickle,
    load_pickle,
    save_json,
    load_json,
    update_json,
    central_now,
    commit_hash,
)
from utils import chkpt
from utils.paths import paths
from utils.timing import TimeTracker, Timer
from utils.config import cls_imb_on, eval_regimes, regime_path, targ_dependent_loss, without_live, yaml_keys
from utils.ddp import rank0
from utils.hardware import get_gpus, with_gpus

import pdb


# names the session a trial runs under -- a campaign_runner launch or a job-chain worker, which sets it (campaign_runner)
# and whose processes inherit it: the key of that session's clock on a phase (ArtifactManager.update_campaign_time)
ENV_SESSION = "BC_SESSION"


def format_mem(mem):
    # {"ram": (used_bytes, total_bytes), "vram": ...} -> {"ram": "4.2/128.0 GB", "vram": ...}
    return {k: f"{used / 2**30:.1f}/{total / 2**30:.1f} GB" for k, (used, total) in mem.items()}

def merge_mem(mem_prev, mem_new):
    """Per key keep whichever formatted 'used/total GB' reading has the higher used -- a running max
    across snapshots (kept as a pair so used/total stay from the same reading if totals ever differ
    across relaunches). None (no reading yet) is always superseded."""
    def used(s):
        return float(s.split("/")[0])
    return {
        k: mem_new[k] if mem_prev[k] is None or used(mem_new[k]) > used(mem_prev[k]) else mem_prev[k]
        for k in mem_new
    }


class TrialData:

    def __init__(self, dpath_trial):

        self.fpath_data = dpath_trial / "data_trial.pkl"

        self.data_epoch = {
            "n_examps_seen": [],
            "lr": [],
            "loss_train": [],
            "loss_raw_train": [],
            # var_penalty: per batch, the variance penalty's [image, text] modality values (utils.loss.variance_penalty;
            # a list, not a scalar) -- unweighted: what loss_train carries on top of its criterion's weighted loss is
            # lambda * B times the two values' mean; its own panel in optim.png, a line per modality.
            # Recorded only while loss.vicreg.var.lambda is non-zero, so the series stays empty otherwise.
            "var_penalty": [],
            # decorr_penalty: per batch, the decorrelation penalty's [image, text] modality values
            # (utils.loss.decorr_penalty) and the isotropic reference they read against, (D - 1) / B -- unweighted: what
            # loss_train carries is lambda_decorr * B times the two values' mean; its own panel in optim.png, under the
            # variance penalty's. Recorded only while both loss.vicreg.var.lambda and loss.vicreg.decorr.lambda-factor
            # are non-zero, so the series stays empty otherwise.
            "decorr_penalty": [],
            "grad_norm_model": [],
            "delta_norm_model": [],  # ||delta theta||: the L2 norm of each step's parameter update
            "grad_sum_sim": [],
            # the logit scalars, scale as the alpha the logits carry -- exp(logit_scale), capped at
            # 100 under loss.logits.scalars.scale.clamp (TrainPipeline._logit_scalar_values), read before the
            # batch's optimizer step so a point is the value the batch's logits and batch stats were
            # computed under; logit_scale is the scale parameter itself, read off the model as is (log
            # alpha: no exp, no clamp -- so it keeps reading the raw value while a held clamp pins scale
            # at 100). The scale's pair is recorded frozen or not (a frozen one a flat line on its figures);
            # the bias only while learnable under a BCE-family loss, its series staying empty otherwise
            # (TrainPipeline._tracked_logit_scalars) and then getting no curve panel. scale2 / logit_scale2 /
            # bias2: loss2's term's own pair under separate logit scalars (loss.logits.scalars.shared false),
            # empty otherwise
            "scale": [],
            "logit_scale": [],
            # logit_scale_grad: per batch, model.logit_scale's own signed .grad -- read after the backward and
            # before the optimizer step, so exactly what the optimizer consumes (TrainPipeline._logit_scalar_values).
            # THE measurement of what the scale receives; the dlogscale_* family below is an analytical
            # decomposition and need not match it (blend coefficients, loss.unitless). logit_scale2_grad: the same
            # for loss2's term's own scale under separate logit scalars. Recorded for a learnable scale only (a
            # frozen parameter has no .grad), so an empty series beside a recorded logit_scale is how the
            # figures read a scale as frozen (utils.report.plot_scale_curves), drawing its (actual) panels flat zero.
            "logit_scale_grad": [],
            "logit_scale2_grad": [],
            "bias": [],
            "scale2": [],
            "logit_scale2": [],
            "bias2": [],
            "sim_min": [],
            "sim_max": [],
            "sim_mean": [],
            # sim_margin*: per batch, the mean hard-pair similarity margin at each
            # reporting.learning-curves.hpsm.kappas value (a list in config order, not a scalar)
            # over the blended targets (sim_targ_batch_stats): the I2T / T2I directions and their mean,
            # each its own curve strip with one line per kappa (the directional strips only under
            # hpsm.multimodal)
            "sim_margin_i2t": [],
            "sim_margin_t2i": [],
            "sim_margin": [],
            # sim_hist / targ_hist / p_hist: per batch, the similarities binned over [-1, 1] and the blended
            # targets and predicted pair probabilities binned over [0, 1] (a list of bin fractions, not a
            # scalar) -- the curve strips render them as heatmap columns. p_hist is recorded only for a
            # single-probability BCE-family loss (FOSA has no single pair probability).
            "sim_hist": [],
            "targ_hist": [],
            "p_hist": [],
            # scale_req_{min,mean,max}: per batch, the min / mean / max over rows of the row-wise
            # target-implied scale bound 0.5 * log(max_j Y_ij / min_j Y_ij) on the blended target
            # distribution Y (Criterion.targ_dist, the row-normalized / softmaxed targets) -- the scale
            # panel's bound lines; log_scale_req_* the same trio in the logscale panel's units, the log
            # of each, so a batch crosses its bound in both figures or in neither.
            # Recorded only for an InfoNCE loss (utils.loss.infonce_batch_stats),
            # so a BCE-family loss's series stay empty and its scale panel gets no lines.
            "scale_req_min": [],
            "scale_req_mean": [],
            "scale_req_max": [],
            "log_scale_req_min": [],
            "log_scale_req_mean": [],
            "log_scale_req_max": [],
            # dscale_{sum,sum_abs,ratio,row_abs,ratio_row}_{full,struct,res,ures,ires}: per batch, the InfoNCE logit-scale
            # gradient decomposition (utils.loss.infonce_batch_stats): the per-pair dL/dscale terms,
            # split into the structural part (p vs the reachable optimum p*) and the residual (p* vs
            # the target), the residual splitting again along s* = infonce_s_opt, the geometry that
            # realizes p*, into ures (the model's geometry standing off s*) and ires (what s* itself
            # still pushes on alpha), each summed, summed in magnitude (A) and their coherence ratio
            # |sum| / A, then summed in magnitude per anchor row (C = sum_i |sum_j .|, over each direction's
            # own anchors) and its ratio_row = |sum| / C -- every
            # value an [all, positive-mass, negative-mass] triple (a list, not a scalar), one curve
            # strip per key with a line per entry; dlogscale_*: the same for the log-scale parameter
            # the model learns (alpha times the dscale sums, the same ratios -- the sums zero and the ratios NaN while
            # logits.scalars.scale.clamp holds the parameter above its cap, the clamp passing no gradient, so
            # there is no pressure on it whose cancellation could be reported;
            # dscale_* is the pressure on the effective, post-clamp scale either way). Recorded only for
            # an InfoNCE loss (VLMWrapper._batch_stats), so a BCE-family loss's series stay empty and
            # get no panels.
            **{
                f"{prefix}_{agg}_{comp}": []
                for prefix in ("dscale", "dlogscale")
                for agg in ("sum", "sum_abs", "ratio", "row_abs", "ratio_row")
                for comp in ("full", "struct", "res", "ures", "ires")
            },
            # sim_grad_entropy_{pair,anchor,active}_{actual,full,struct,res}: per batch, the concentration of the
            # InfoNCE similarity-level gradient's magnitude (utils.loss.infonce_sim_grad_entropies): the normalized
            # Shannon entropy of |dL/dS| over the batch's pairs (against log B^2) and per anchor row over its
            # candidates (against log B, each direction over its own anchors that carry any gradient mass, the two
            # averaged) -- 1 where the magnitude is spread uniformly, 0 where it sits on few pairs -- for the
            # gradient and its structural / residual parts (the dscale_* split; the residual goes no further, the
            # sim-level residual having no s factor to split along s*), and active, the fraction of anchors the
            # anchor entropy is the mean over (a residual's feasible rows sit at exactly zero and drop out; NaN
            # only with none active). Those three are analytic, off the unweighted loss_raw gradient on the blended
            # target distribution; actual is the same trio off the gradient the towers actually received, the
            # retained sims' .grad after the backward (utils.loss.sim_grad_entropies_actual, TrainPipeline._step_train;
            # so under batch-diagnostics.sim-grad-sums too) -- every weight the loss carries -- its anchor entropy
            # over the folded gradient's rows and columns where the analytic reads each anchor's own CE term before
            # the fold. Scalars, one curve strip each (sim_grad_entropy.png). InfoNCE only, like dscale_*.
            **{
                f"sim_grad_entropy_{level}_{comp}": []
                for level in ("pair", "anchor", "active")
                for comp in ("actual", "full", "struct", "res")
            },
            # kl*: per batch, the InfoNCE KL decomposition (utils.loss.infonce_kl_terms, both anchor
            # directions averaged): kl = D_KL(y || p), the raw loss less the targets' entropy, and its
            # parts kl_u = E_u = D_KL(p* || p) (structural: the model's p vs the reachable optimum),
            # kl_ir = E_ir = D_KL(y || p*) (irreducible: the target outside the reachable set) and
            # kl_ur = E_ur, the cross term -- scalars, one curve strip each. InfoNCE only, like dscale_*.
            **{f"kl{suffix}": [] for suffix in ("", "_u", "_ir", "_ur")},
            # resid_paths: per batch, the fractions of anchor rows whose residual family (res / ures / ires,
            # kl_ir / kl_ur) came off each calculation -- [hard-target closed form, feasible row's exact zero,
            # plain p* - y subtraction] (utils.loss.infonce_batch_stats). The first two are exact at any alpha;
            # the third is numerically unvalidated -- no error estimate stands behind it -- and the curves mark
            # every batch where it is non-zero, whatever its values read (utils.report._RESID_UNVALIDATED).
            # InfoNCE only, like dscale_*.
            "resid_paths": [],
            # lambda_eff: per batch, loss2's term's share of a unitless loss blend's coefficients, lambda L_1 /
            # (lambda L_1 + (1 - lambda) L_2) (utils.loss.Criterion.term_coeffs) -- where loss.unitless moves the
            # blend off the nominal loss.blend.lambda; a scalar, its own figure (unitless_loss_blend.png). Recorded only under
            # loss.unitless over a live loss blend (loss.blend.type loss), so the series stays empty otherwise.
            "lambda_eff": [],
            # dlogscale_correction: per batch, the delta loss.xnce.block-res made to model.logit_scale's
            # gradient, signed so that grad_after = grad_before + dlogscale_correction -- i.e. MINUS the blocked
            # residual, sum_k c_k * d(alpha)/d(log alpha_raw) * (the term's residual scale gradient over the rows
            # the correction was APPLIED to; a skipped row adds zero) (utils.loss.infonce_block_resid). The
            # correction the parameter actually received: zero while logits.scalars.scale.clamp holds or the scale is
            # frozen. The exact reading of the intervention: the dlogscale_* family is built from the blended
            # target distribution, which on a loss blend is not what the correction is applied per term against
            # (see utils.loss.infonce_batch_stats). A scalar; recorded only under loss.xnce.block-res
            # (utils.loss.InfoNCECriterion.block_stats, whether or not sim-targ-stats is on), so the series stays
            # empty otherwise. dlogscale_correction2 is the same for logit_scale2 under separate logit scalars
            # (loss.logits.scalars.shared: false), the second term's correction; empty otherwise.
            "dlogscale_correction": [],
            "dlogscale_correction2": [],
            # block_coverage: per batch, one [applied, feasible, skipped] triple of anchor-row fractions per loss
            # term (utils.loss.infonce_train_resid: a residual resolved and applied / the row inside the band, nothing
            # to apply / unresolved, so the row kept its ordinary gradient) -- how much of the batch the
            # blocking actually covered, summarized per checkpoint (TrainPipeline._print_block_coverage); recorded
            # with dlogscale_correction, empty otherwise.
            "block_coverage": [],
            # block_bound: per batch, one [U, bound] pair per loss term (utils.loss.infonce_block_resid): U the L1
            # bound 2 (B - 1) r / (1 + (B - 1) r) on any infeasible row's residual at that term's alpha, and the
            # bound it puts on that term's correction after its coefficient and reduction. A magnitude bound only,
            # recorded beside the correction; recorded with dlogscale_correction, empty otherwise.
            "block_bound": [],
        }
        self.data_eval = {
            "n_examps_seen": [],
        }
        self.data = {
            "epoch": self.data_epoch,
            "eval": self.data_eval,
        }

        self.n_evals = 0

        self.eval_metrics = None  # most recent eval metrics
        self.time_eval = None  # most recent eval time

        self.timer_trial = Timer()
        self.timer_trial.start()

    def update_train_batch(self, n_examps_seen, lr=None, loss_train=None, loss_raw_train=None, var_penalty=None,
                           decorr_penalty=None, grad_norm_model=None, delta_norm_model=None, batch_stats=None,
                           grad_sum_sim=None, logit_scalars=None):

        self.data_epoch["n_examps_seen"].append(n_examps_seen)

        if lr is not None:
            self.data_epoch["lr"].append(lr)
        if loss_train is not None:
            self.data_epoch["loss_train"].append(loss_train)
        if loss_raw_train is not None:
            self.data_epoch["loss_raw_train"].append(loss_raw_train)
        if var_penalty is not None:
            self.data_epoch["var_penalty"].append(var_penalty)
        if decorr_penalty is not None:
            self.data_epoch["decorr_penalty"].append(decorr_penalty)
        if grad_norm_model is not None:
            self.data_epoch["grad_norm_model"].append(grad_norm_model)
        if delta_norm_model is not None:
            self.data_epoch["delta_norm_model"].append(delta_norm_model)
        if grad_sum_sim is not None:
            self.data_epoch["grad_sum_sim"].append(grad_sum_sim)
        if batch_stats is not None:
            for stat_key, stat_value in batch_stats.items():
                self.data_epoch[stat_key].append(stat_value)
        if logit_scalars is not None:
            for key, value in logit_scalars.items():
                self.data_epoch[key].append(value)

    def update_eval(self, n_examps_seen):

        def append_nested(dst, src):
            for score_name, score_value in src.items():
                if isinstance(score_value, dict):
                    if score_name not in dst:
                        dst[score_name] = {}
                    append_nested(dst[score_name], score_value)
                else:
                    if score_name not in dst:
                        dst[score_name] = []
                    dst[score_name].append(score_value)

        self.n_evals += 1

        self.data_eval["n_examps_seen"].append(n_examps_seen)

        for k, v in self.eval_metrics.items():
            if k not in self.data_eval:
                self.data_eval[k] = {}
            append_nested(self.data_eval[k], v)

    @classmethod
    def resume(cls, dpath_trial, trial_state):
        obj = cls(dpath_trial)
        obj.data = trial_state["data"]  # the checkpoint's own copy of the series (ArtifactManager.load_trial_state), not data_trial.pkl's
        obj.data_epoch = obj.data["epoch"]
        obj.data_eval = obj.data["eval"]
        obj.n_evals = trial_state["n_evals"]
        obj.timer_trial = Timer()
        obj.timer_trial.set_elapsed_time(trial_state["timer_trial_elapsed"])
        obj.timer_trial.start()
        return obj

    @rank0
    def save(self):
        save_pickle(self.data, self.fpath_data)


def dpath_eval_seq(dpath_trial):
    """A trial's eval sequence dir, TRIAL_IDX/eval/all/: one subdir per checkpoint index, named by the index
    (0 = the base eval, then 1..n_chkpts); the selection copies sit beside it, in TRIAL_IDX/eval/{sel,best}/."""
    return dpath_trial / "eval" / "all"

def fpath_eval_scores(dpath_eval, regime_key):
    """An eval dir's score file for eval regime `regime_key`: scores.json for native,
    secondary/scores_REGIME.json for the rest (utils.config.regime_path)."""
    return regime_path(dpath_eval, regime_key, "scores", ".json")

def dpath_viz_cache(dpath_eval):
    """An eval dir's manifold-viz cache (embs.npz, projections.npz, orient_ref.pkl): viz/cache/."""
    return dpath_eval / "viz" / "cache"

def dpath_viz_plots(dpath_eval):
    """An eval dir's manifold-viz stills dir, viz/: one subdir per panel group drawn (2panel/, 6panel/, 7panel/),
    beside cache/."""
    return dpath_eval / "viz"

def viz_plot_dirs(dpath_eval):
    """The panel-group dirs of an eval dir's stills (dpath_viz_plots' subdirs but cache/): none until they are drawn."""
    dpath = dpath_viz_plots(dpath_eval)
    return [d for d in dpath.iterdir() if d.name != "cache"] if dpath.exists() else []

def dpath_viz_dyn(dpath_trial):
    """A trial dir's manifold-viz evolving-GIF dir: viz_dyn/, laid out by panel group as dpath_viz_plots."""
    return dpath_trial / "viz_dyn"

def copy_viz(dpath_eval, dpath_dest):
    """Mirror an eval's manifold-viz stills (viz/'s panel-group dirs, not viz/cache/: the bulky embs/projections
    they are drawn from stay in eval/all/EVAL_IDX/ only) to dpath_dest/viz/ -- a trial's eval/sel/ or eval/best/. The old
    copy goes first, so a moved selection leaves nothing stale; nothing lands where the eval has no stills (a trial
    outside the manifold_viz seed window, or one whose detached render has not run yet -- tools.regen_manifold_viz
    re-copies then)."""
    if (dpath_dest / "viz").exists():
        shutil.rmtree(dpath_dest / "viz")
    for dpath_group in viz_plot_dirs(dpath_eval):
        shutil.copytree(dpath_group, dpath_viz_plots(dpath_dest) / dpath_group.name)

def arm_lock(dpath_arm):
    """Exclusive flock on `dpath_arm` (_dataset/DATASET/_arm/ARM/), held by every writer of the arm's trials'
    eval/{sel,best}/ (report.update_chkpt_selection, tools.regen_manifold_viz's re-copy) and of its
    arm_summary/best_coord/ mirror, which copies them (report.update_best_coord) -- the train process, the runner
    and the detached render worker (which overlaps the next trial) each do some of this, so they take turns. Not
    reentrant: never nest two holds in one process. Released by the OS if the holder dies."""
    return dir_lock(dpath_arm)

def report_lock(dpath_phase):
    """Exclusive flock on a phase dir's .report.lock, held by a trial process across its end-of-trial reselection +
    aggregation (train.run_training) and by a pool's close-out of the phase, which re-renders its tables from disk
    (utils.job_chain.plan). Each of those reads
    "every trial that is in" and rewrites files the whole phase shares (coord_summary/, arm_summary/,
    dataset_summary/, phase_summary/), so trials finishing together -- one phase run by several workers
    (utils.job_chain) -- take turns, and the last to finish aggregates over all of them. Its own lock file, not
    the phase dir's .lock: that one is a leaf every checkpoint takes (update_json), and must never wait out an
    aggregation. Taken outside the arm's lock (arm_lock), never inside it."""
    return dir_lock(dpath_phase, ".report.lock")

class ArtifactManager:

    dpath_phase = None
    dpath_coord = None
    dpath_trial = None
    fpath_metadata_trial = None
    dpath_eval_final = None
    dpath_model_checkpoint = None  # TRIAL_IDX/chkpts/in_progress: the trial's checkpoint generations (utils.chkpt)
    dpath_resume = None  # the dir the resume state is loaded from: the committed generation's
    resume_gen = 0  # that generation's number; 0 on a fresh start
    resuming = False
    dataset = None
    split = None
    commit = None

    @staticmethod
    def set_paths(cfg_train):

        ArtifactManager.dpath_phase = (paths["artifacts"] / cfg_train.campaign / "_study" / cfg_train.study
                                       / "_phase" / cfg_train.phase)
        ArtifactManager.dpath_coord = (ArtifactManager.dpath_phase / "_dataset" / cfg_train.dataset / "_arm" / cfg_train.arm
                                       / "_coord" / cfg_train.coord)
        ArtifactManager.dataset = cfg_train.dataset
        ArtifactManager.split = cfg_train.split["split"]
        ArtifactManager.commit = commit_hash()  # the repo's HEAD as this trial process starts: what trial_metadata.json records

        trial_name = cfg_train.idx_seed + 1
        ArtifactManager.dpath_trial = ArtifactManager.dpath_coord / "_trial" / str(trial_name)
        ArtifactManager.fpath_metadata_trial = ArtifactManager.dpath_trial / "trial_metadata.json"

        ArtifactManager.dpath_eval_final = dpath_eval_seq(ArtifactManager.dpath_trial) / str(cfg_train.general["n-chkpts"])
        ArtifactManager.dpath_model_checkpoint = ArtifactManager.dpath_trial / "chkpts/in_progress"

        # A trial with a checkpoint resumes from it (utils.chkpt.resume_point). A trial WITHOUT one starts from
        # scratch, and only if no launch ever initialized it or it verifiably never committed a checkpoint
        # (create_trial_dirs decides that, and never deletes anything).
        # trial_metadata.json's progress is written once a checkpoint has committed (TrainPipeline._checkpoint_commit),
        # so progress past zero with no checkpoint to show for it means the checkpoint has gone missing -- deleted,
        # unreadable, on storage that is misbehaving -- which is reported here, by name, on every rank.
        point = chkpt.resume_point(ArtifactManager.dpath_model_checkpoint)
        if point is None and ArtifactManager.fpath_metadata_trial.exists():
            n_examps_seen = load_json(ArtifactManager.fpath_metadata_trial)["progress"]["n_examps_seen"]
            if n_examps_seen > 0:
                raise chkpt.ChkptError(
                    f"{ArtifactManager.dpath_trial} records progress ({n_examps_seen:,} examples) but holds no checkpoint "
                    f"under {ArtifactManager.dpath_model_checkpoint} -- its state is uncertain, so it is left as it is "
                    f"and not restarted. If the checkpoint is really gone, delete the trial dir to rerun the trial."
                )
        ArtifactManager.dpath_resume, ArtifactManager.resume_gen = point if point is not None else (None, 0)
        ArtifactManager.resuming = point is not None

    @staticmethod
    @rank0
    def create_trial_dirs():
        """Initialize a trial that starts from scratch: one no launch has initialized before, or one that was
        initialized and never committed a checkpoint (it died first: during model load, the base eval, or -- a
        trainval trial -- its first checkpoint interval), which is restarted in place: its files are written over
        and its logs appended to. Nothing is ever deleted here. Any other trial without a resume point (set_paths)
        is uncertain state, whatever its trial_metadata.json says or doesn't (missing, zero progress): its checkpoint
        may be deleted, unreadable, or merely not visible from this node yet (a shared filesystem can answer a stat
        or a listing from a stale cache) -- it is left as it is, and the launch fails.

        Both decisions are made by operations the server answers, so neither rests on this node's cached view.
        Whether the trial was initialized before: by creating its logs/ dir, the first thing every initialization
        makes and nothing removes -- os.mkdir fails on a dir that exists even where the cached view says there is
        none. Whether an initialized trial never committed: by REMOVING its fresh marker (utils.chkpt.FRESH, put
        back for the new start), which initialization leaves and every commit removes before it publishes -- the
        removal succeeds only if the server still had it. The trial dir itself may already be there -- the
        launcher's crash logs (errors/, error.log) of an attempt that died before it got this far."""
        if ArtifactManager.resuming:
            return
        ArtifactManager.dpath_trial.mkdir(parents=True, exist_ok=True)
        fpath_fresh = ArtifactManager.dpath_model_checkpoint / chkpt.FRESH
        try:
            os.mkdir(ArtifactManager.dpath_trial / "logs")
        except FileExistsError:
            try:
                os.unlink(fpath_fresh)
            except FileNotFoundError:
                raise chkpt.ChkptError(
                    f"{ArtifactManager.dpath_trial} was initialized by an earlier launch but holds no checkpoint to resume "
                    f"from under {ArtifactManager.dpath_model_checkpoint}, and is not marked as never having committed one "
                    f"({chkpt.FRESH}) -- its state is uncertain, so it is left as it is and not restarted. To rerun the "
                    f"trial from scratch, delete the trial dir."
                ) from None
        ArtifactManager.dpath_model_checkpoint.mkdir(parents=True, exist_ok=True)
        fpath_fresh.touch()

    @staticmethod
    @rank0
    def update_campaign_time():

        def format_duration(seconds: float) -> str:
            seconds = int(seconds)
            days, seconds = divmod(seconds, 86400)
            hours, seconds = divmod(seconds, 3600)
            minutes, seconds = divmod(seconds, 60)
            return f"{days}-{hours:02}:{minutes:02}:{seconds:02}"
        
        fpath_pkl = ArtifactManager.dpath_phase / "time.pkl"
        fpath_json = ArtifactManager.dpath_phase / "phase_metadata.json"
        now = central_now()

        # one critical section under the phase dir's lock (update_json): time.pkl's read-modify-write rides in it
        with update_json(fpath_json) as metadata_camp:
            time_data = load_pickle(fpath_pkl)
            session = os.environ[ENV_SESSION]  # each session's clock is its own; the phase's elapsed time adds them up

            time_last_updated = time_data["last_updated"][session]
            time_curr = time.time()

            time_elapsed = time_data["elapsed"]
            time_elapsed = time_elapsed + (time_curr - time_last_updated)

            time_data["last_updated"][session] = time_curr
            time_data["elapsed"] = time_elapsed
            save_pickle(time_data, fpath_pkl)

            metadata_camp["duration"] = format_duration(time_elapsed)
            metadata_camp["datetime_last_seen"] = now
            metadata_camp["gpus"] = with_gpus(metadata_camp["gpus"])

        # the study-level and campaign-level files (campaign_runner._study_metadata): a study's
        # last_seen tracks its latest trial progress, whichever phase that trial is in; a campaign's, that of
        # whichever of its studies the trial is in (CAMP/_study/STUDY/_phase/PHASE/). The GPUs this trial runs on go
        # on each level's record with it, as on the phase's above (`gpus`)
        for fpath in (ArtifactManager.dpath_phase.parents[1] / "study_metadata.json",
                      ArtifactManager.dpath_phase.parents[3] / "camp_metadata.json"):
            with update_json(fpath) as metadata:
                metadata["datetime_last_seen"] = now
                metadata["gpus"] = with_gpus(metadata["gpus"])

    @staticmethod
    @rank0
    def update_campaign_memory(mem):
        # study-level memory = running max across every trial's snapshots (== max across
        # trial-level values, maintained incrementally so it survives an OOM-killed trial)
        with update_json(ArtifactManager.dpath_phase / "phase_metadata.json") as metadata_camp:
            metadata_camp["memory"] = merge_mem(metadata_camp["memory"], format_mem(mem))

    @staticmethod
    @rank0
    def save_metadata_coord(cfg_train):

        def clean_metadata(metadata):
            """Params rendered inert by other config params are pruned, so absence in config.json
            is the inert signal (the stats overrides tables render absent params as '-')."""

            del metadata["campaign"]
            del metadata["study"]
            del metadata["phase"]
            del metadata["arm"]
            del metadata["coord"]
            del metadata["seed"]
            del metadata["idx-seed"]
            del metadata["idx-trial"]
            del metadata["n-trials-total"]
            del metadata["dataset"]
            del metadata["split"]["split"]  # split.train-pt stays: the trainval phase's partition is recorded
            # dataset-resolved duration and checkpoint count (config/train/dataset_specific.yaml fills a null
            # n_epochs / n_chkpts per dataset), not arm/coord params; the duration is recorded in
            # coord_metadata.json's horizon (and each trial's trial_metadata.json progress), the
            # checkpoint count in every eval file's chkpt field
            del metadata["general"]["n-epochs"]
            del metadata["general"]["n-chkpts"]

            del metadata["reporting"]
            del metadata["live"]  # which params are live (TrainConfig.live), not a param
            # the dev switch and the campaign/run-management knobs (when the runner kills a hopeless trial, and
            # when it clears base_eval_cache/), not arm/coord params
            del metadata["operational"]

            # family-specific sections: models.py reads arch.siglip / dropout.siglip only when
            # is_siglip, and arch.clip.non-causal drives disable_causal_mask_text (CLIPWrapper-only)
            model = metadata["model"]
            is_siglip = "siglip" in model["arch"]["model-type"].lower()
            if is_siglip:
                del model["arch"]["clip"]
                if model["arch"]["siglip"]["vis-proj-head"] is None:
                    del model["dropout"]["siglip"]["proj-head"]  # head dropout needs a projection head
            else:
                del model["arch"]["siglip"]
                del model["dropout"]["siglip"]

            # opt.wd-excl: a weight decay of 0.0 decays nothing, whichever params it would reach; and the
            # pooling query is the SigLIP vision tower's (the two rules utils.config.inert_params carries)
            opt = metadata["opt"]
            if opt["wd"] == 0.0:
                del opt["wd-excl"]
            elif not is_siglip:
                del opt["wd-excl"]["siglip"]

            # target specs: loss2 carries weight lambda, loss1 weight 1 - lambda (utils.loss.targ_specs)
            lambda_ = metadata["loss"]["blend"]["lambda"]
            if lambda_ == 0.0:
                del metadata["loss"]["loss2"]
            if lambda_ == 1.0:
                del metadata["loss"]["loss1"]

            loss = metadata["loss"]
            crit = loss["crit"]
            is_bce_family = crit in ("bce", "bif-bce")  # sigmoid-BCE losses; wting.bce applies

            # FOSA has its own square tile size (null for dense), independent of the BCE and InfoNCE row sizes.
            chunks = metadata["hw"]["loss-chunk-size"]
            if loss["bce"]["fosa"]:
                metadata["hw"]["loss-chunk-size"] = {"fosa": chunks["fosa"]}
            else:
                del metadata["fosa"]
                del chunks["fosa"]

            # blend.type: a lone target has nothing to blend, and on shared logit scalars without a loss
            # factor that reads the target (unitless, focal, DSMR, targ-mass-neut, block-res) the loss
            # is affine in it -- a loss blend is then the target blend's loss, value and gradients. Taken
            # from the one predicate inert_params reads, so a param this prunes is exactly one a study
            # may not override. logits.scalars.shared: only a live loss blend has two terms to give separate scalars
            targ_dep = targ_dependent_loss(loss)
            if lambda_ in (0.0, 1.0) or loss["blend"]["type"] == "targ":
                del loss["logits"]["scalars"]["shared"]
            if lambda_ in (0.0, 1.0) or not targ_dep:
                del loss["blend"]["type"]

            # the logit bias goes with the criterion (models.py): InfoNCE carries none, whichever the family,
            # so the whole bias block is never read; and under a BCE-family loss a CLIP model's is a fixed 0.0
            # buffer under bias.init: null (logits = sim * scale.exp() + 0), a no-op block just the same
            if crit == "xnce" or (not is_siglip and loss["logits"]["scalars"]["bce"]["bias"]["init"] is None):
                del loss["logits"]["scalars"]["bce"]

            # per-target xnce sub-block: the BCE losses never read it, and under sp the linear tsm
            # mapping is an identical no-op (row sums already 1)
            for key in ("loss1", "loss2"):
                if key in loss and (is_bce_family or loss[key]["targ"] == "sp"):
                    del loss[key]["xnce"]

            # xnce sub-block (block-res): the BCE losses never read it
            if is_bce_family:
                del loss["xnce"]

            # Only SigLIP's ordinary BCE can select FOSA. Bifurcated BCE reads targ-mass-neut
            # when a live target can have non-unit row mass.
            if crit != "bce" or not is_siglip:
                del loss["bce"]["fosa"]
            if crit != "bif-bce" or all(loss[k]["targ"] == "sp" for k in ("loss1", "loss2") if k in loss):
                del loss["bce"]["targ-mass-neut"]
            if not loss["bce"]:
                del loss["bce"]

            # variance penalty: lambda 0.0 switches it off, and nothing then reads its hinge threshold -- nor the
            # decorrelation penalty's block, whose strength is var.lambda * decorr.lambda-factor: a factor of 0.0
            # switches that one off by itself, leaving its type unread
            if loss["vicreg"]["var"]["lambda"] == 0.0:
                del loss["vicreg"]["var"]["c"]
                del loss["vicreg"]["decorr"]
            elif loss["vicreg"]["decorr"]["lambda-factor"] == 0.0:
                del loss["vicreg"]["decorr"]["type"]

            # weighting: drop params the loss type never reads (the bce sub-block is BCE-only -- absent
            # from InfoNCE's 1D weighting), params at their disabling value (cls-imb.inv-freq-gamma /
            # class-bal-beta 0.0; focal-gamma 0.0 is already pruned from the working config at load), and
            # cls-imb.norm under loss.unitless: the unitless rescale (loss / loss.detach()) cancels any
            # per-batch scalar factor on a loss term
            wting = loss["wting"]
            cls_imb_live = cls_imb_on(loss)
            focal_on = "focal-gamma" in wting
            dsmr_on = is_bce_family and wting["bce"]["dsmr"]
            if not (cls_imb_live or focal_on or dsmr_on):
                del loss["wting"]  # no active weight factor -> W == ones -> whole block inert
            else:
                cls_imb = wting["cls-imb"]
                if not cls_imb_live:
                    del wting["cls-imb"]
                else:
                    for key in ("inv-freq-gamma", "class-bal-beta"):  # the method left off
                        if cls_imb[key] == 0.0:
                            del cls_imb[key]
                    if loss["unitless"]:
                        del cls_imb["norm"]

                if not is_bce_family:
                    del wting["bce"]

        # config.json spells its keys as every config dict does: the dataclasses' field names, with dashes
        metadata = yaml_keys(asdict(cfg_train))
        metadata["hw"] = yaml_keys(metadata["hw"])
        clean_metadata(metadata)

        # coord-level config params (the arm's + coord's effective config) live in config.json (write-once;
        # asserted unchanged on later trials of the coord). coord_metadata.json holds only n_crashes --
        # mutable per-cause counters the campaign runner bumps on crashes -- so the two concerns don't
        # share a file.
        fpath_config = ArtifactManager.dpath_coord / "config.json"
        if fpath_config.exists():
            # the study's live params (config/harness/live.yaml) may read differently from one trial of the coord
            # to the next: the file keeps them as its first trial had them, and is held to the rest
            assert without_live(metadata, cfg_train.live) == without_live(load_json(fpath_config), cfg_train.live), "Coord params changed!"
        else:
            save_json(metadata, fpath_config)

        fpath_meta = ArtifactManager.dpath_coord / "coord_metadata.json"
        # horizon: the trial duration in optimizer steps and the examples those steps actually consume, with
        # the LR warmup's share OF each total (not additional to it). Example volume is data-derived
        # (train-set size); identical across trials of a coord/dataset, so overwriting is idempotent. Every
        # batch is a full batch_size (drop_last) and training breaks the moment n_examps_seen >= example_volume,
        # hence ceil -- so n_examps overshoots the example_volume / warmup targets to the batch that reaches them
        # (the targets themselves need not be batch-aligned: chain-shuffle's nominal epochs, the warmup
        # fraction). The warmup converts the way the trainer does (warmup fraction -> examples -> steps,
        # train.py's scheduler warmup-step count). examps_per_epoch converts n_examps_seen to epochs.
        n_steps = math.ceil(cfg_train.example_volume / cfg_train.general["batch-size"])
        n_steps_warmup = math.ceil(round(cfg_train.lr["warmup"] * cfg_train.example_volume) / cfg_train.general["batch-size"])
        # created or updated as one section under the coord dir's lock: the file is shared with the runner's crash
        # counts and every trial's reselection (update_json), and two trials of the coord can start together
        with dir_lock(ArtifactManager.dpath_coord):
            if fpath_meta.exists():
                metadata_coord = load_json(fpath_meta)
            else:
                # sel_chkpt: the checkpoint (native's pick) every trial of this
                # coord is scored at -- filled in at each trial end by report.update_chkpt_selection
                metadata_coord = {
                    "n_crashes": {"ram": 0, "vram": 0, "other": 0},
                    "horizon": {},
                    "sel_chkpt": {},
                }
            metadata_coord["horizon"] = {
                "n_examps": {"total": n_steps * cfg_train.general["batch-size"], "warmup": n_steps_warmup * cfg_train.general["batch-size"]},
                "n_steps": {"total": n_steps, "warmup": n_steps_warmup},
                "examps_per_epoch": cfg_train.examps_per_epoch,
            }
            save_json(metadata_coord, fpath_meta)

    @staticmethod
    def _get_trial_runtime_data(data: TrialData, idx_epoch: int, time_tracker: TimeTracker):

        def fmt(seconds):
            return f"{seconds:.2f}" if seconds is not None else None

        def mean_bucket(name):
            return {"mean": fmt(time_tracker.mean(name)), "n": time_tracker.n(name)}

        # train mean keyed on idx_epoch (epochs *started*) to match its per-epoch cadence; shows
        # "0.00" between the first epoch's start and finish, as before.
        if idx_epoch > 0:
            mean_time_train = fmt(time_tracker.mean("train") or 0.0)
        else:
            mean_time_train = None

        time_trial = data.timer_trial.get_elapsed_time()
        # remainder of the trial wall-clock not attributed to a tracked bucket -- checkpoint I/O,
        # sync/barriers, and any in-progress epoch's train time not yet folded into the train mean
        time_other = time_trial - time_tracker.attributed()

        runtime_data = {
            "train": {"mean": mean_time_train, "n": idx_epoch},
            "eval": mean_bucket("eval"),
            "viz_compute": mean_bucket("viz_compute"),
            "other": fmt(time_other),
            "trial": fmt(time_trial),
        }

        return runtime_data

    @staticmethod
    @rank0
    def save_metadata_trial(data: TrialData, idx_epoch: int, time_tracker: TimeTracker, epoch: int, n_epochs, n_chkpts: int, n_examps_seen: int, mem, killed, init_flag=False, base_selected=False):
        # killed: whether the trial was killed at its kill checkpoint (kill-thresh)
        runtime_data = ArtifactManager._get_trial_runtime_data(data, idx_epoch, time_tracker)
        # epoch/n_epochs feed the manifest's progress display; n_examps_seen stays for crash-log keying
        progress_data = {"epoch": epoch, "n_epochs": n_epochs, "n_examps_seen": n_examps_seen}
        now = central_now()
        if init_flag:
            metadata_trial = {
                "dataset": ArtifactManager.dataset,
                "split": ArtifactManager.split,
                "runtime": runtime_data,
                "progress": progress_data,
                "memory": format_mem(mem),
                "datetime_start": now,
                "datetime_last_seen": now,
                "commit": ArtifactManager.commit,  # the commit the trial last ran at: this launch's, replaced by that of a launch that resumes it
                "gpus": [get_gpus()],  # every [GPU type, count] the trial has run on, once each, in order of first use: more than one, and it was resumed on other GPUs than it was started on
                "complete": False,
                "render_owed": False,  # the trial is complete and its post-trial render still to be done: set with `complete` (campaign_runner._mark_trial_complete), cleared by the render at its end (tools.regen_manifold_viz.render_trial)
                "n_chkpts": n_chkpts,  # the final eval's index: the trial's evals are all in once eval/all/<n_chkpts> is (report._chkpt_dpaths)
                "chkpt": {"sel": None, "best": None},  # eval indices behind eval/sel and eval/best, set by report.update_chkpt_selection
                "killed": killed,
                "base_selected": base_selected,  # a trainval trial at chkpt_stop 0: model.pt is the pretrained model, saved untrained, with no training behind the telemetry (train.py's _deliver_base_model)
                "n_crashes": {"ram": 0, "vram": 0, "other": 0},  # crashes this trial has recovered from, bucketed by cause; bumped by campaign_runner._bump_crash_counts
            }
            save_json(metadata_trial, ArtifactManager.fpath_metadata_trial)
        else:
            with update_json(ArtifactManager.fpath_metadata_trial) as metadata_trial:
                metadata_trial["runtime"] = runtime_data
                metadata_trial["progress"] = progress_data
                metadata_trial["memory"] = merge_mem(metadata_trial["memory"], format_mem(mem))
                metadata_trial["datetime_last_seen"] = now
                metadata_trial["commit"] = ArtifactManager.commit
                metadata_trial["gpus"] = with_gpus(metadata_trial["gpus"])
                metadata_trial["killed"] = killed

    @staticmethod
    @rank0
    def save_eval_data(dpath_model, eval_metrics):
        # one score file per eval regime (fpath_eval_scores), holding just that regime's scores subtree
        # ({partition: ..., 'comp': ...}); loss_raw/sim_targ/emb live only in data_trial.pkl
        for regime_key, scores_regime in eval_metrics["scores"].items():
            fpath = fpath_eval_scores(dpath_model, regime_key)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            save_json(scores_regime, fpath)

    @staticmethod
    def base_eval_cache_fpath(cfg_train):
        # one pickle per combo in a flat dir, named by the serialized combo key -- a save touches
        # only its own combo's file (no shared-file rewrite) and a load reads only its own
        fname = "__".join(str(c) for c in ArtifactManager.base_eval_key(cfg_train)) + ".pkl"
        return paths["root"] / "base_eval_cache" / fname

    @staticmethod
    def base_eval_key(cfg_train):
        """Combo key for one base-eval reading: the config settings that determine the base model's
        eval output. Numerics-level knobs (hw mixed_prec, t-SNE perplexity) are
        deliberately not keyed. Family-inert components are normalized to None so equivalent configs
        share one entry: non-causal is CLIP-only, vis-proj-head is SigLIP-only, and seed only enters
        through the random init of a linear/mlp vis-proj-head. Dataset-wise image normalization stats
        are the trained-on partition's, so under img-norm: dataset that partition keys the entry too."""
        from models import CLIP_MODELS, SIGLIP_MODELS  # local: models pulls open_clip/transformers, too heavy for module import
        arch = cfg_train.model["arch"]
        model_type = arch["model-type"]
        img_norm = f"dataset-{cfg_train.split['train-pt']}" if cfg_train.general["img-norm"] == "dataset" else "base"
        non_causal = arch["clip"]["non-causal"] if model_type in CLIP_MODELS else None
        vis_proj_head = arch["siglip"]["vis-proj-head"] if model_type in SIGLIP_MODELS else None
        seed = cfg_train.seed if vis_proj_head is not None else None
        return (
            model_type,
            cfg_train.dataset,
            cfg_train.split["split"],
            img_norm,
            non_causal,
            cfg_train.general["text-template"]["eval"],
            vis_proj_head,
            seed,
        )

    @staticmethod
    @rank0
    def load_base_eval_cache(cfg_train, require_projections, require_embs):
        # @rank0: a concurrent same-combo study can create/replace this combo's file at any
        # moment, so independent per-rank reads could disagree on hit/miss; rank 0 alone reads and
        # the caller broadcasts the decision. Entries carry only what the caching trial computed
        # (the eval regimes its reporting.yaml had in play; projections + embs for viz trials): a
        # trial must read an entry missing a piece it needs as a miss (recompute, overwriting the
        # entry with the richer version) rather than trip _write_base_eval on the missing piece
        # downstream. Leaner entries stay valid hits for trials that don't need the missing pieces.
        fpath = ArtifactManager.base_eval_cache_fpath(cfg_train)
        if not fpath.exists():
            return None
        entry = load_pickle(fpath)
        if not eval_regimes(cfg_train.reporting).keys() <= entry["metrics"]["scores"].keys():
            return None
        if require_projections and entry["projections"] is None:
            return None
        if require_embs and entry["embs"] is None:
            return None
        return entry

    @staticmethod
    @rank0
    def save_base_eval_cache(cfg_train, eval_metrics, loss_inputs):
        """Write this combo's entry to its own cache file and return the entry. `metrics` carries the scores alone:
        the loss-side metrics (loss_raw, sim_targ) depend on the loss config and the embedding statistics (emb) on
        the reporting config's bins, both of which the combo key excludes, so the
        entry carries `loss_inputs` instead -- each partition's gathered eval embeddings, paired text embeddings, class
        text embeddings, class encodings and target data (EvaluationPipeline.evaluate's, moved to CPU), from which a cache hit
        computes its own (EvaluationPipeline.loss_metrics). The npz arrays are
        ingested from this trial's base eval viz cache (eval/all/0/viz/cache/), where compute_projections just wrote them
        (both absent for non-viz trials; UMAP is fit post-trial, so entries never carry it). Written via temp file +
        atomic replace: concurrent same-combo studies overwrite each other with equivalent entries,
        and readers never see a torn file; other combos' files are untouched."""
        entry = {
            "metrics": {k: v for k, v in eval_metrics.items() if k not in ("loss_raw", "sim_targ", "emb")},
            "loss_inputs": {
                partition: {k: v.cpu() if torch.is_tensor(v) else v for k, v in inputs.items()}
                for partition, inputs in loss_inputs.items()
            },
            "projections": None,
            "embs": None,
        }
        dpath_base = dpath_viz_cache(dpath_eval_seq(ArtifactManager.dpath_trial) / "0")
        for name in ("projections", "embs"):
            fpath_npz = dpath_base / f"{name}.npz"
            if fpath_npz.exists():
                entry[name] = dict(np.load(fpath_npz))
        fpath = ArtifactManager.base_eval_cache_fpath(cfg_train)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        save_pickle(entry, fpath)
        return entry

    @staticmethod
    def dpath_gen(gen):
        """Checkpoint generation `gen`'s dir (utils.chkpt), created on demand: rank 0 and every rank's RNG save each
        write into it."""
        dpath = chkpt.dpath_gen(ArtifactManager.dpath_model_checkpoint, gen)
        dpath.mkdir(parents=True, exist_ok=True)
        return dpath

    @staticmethod
    @rank0
    def save_train_state(train_pipe, idx_batch, gen):
        state = {
            "model": train_pipe.modelw._unwrapped_model.state_dict(),
            "optimizer": train_pipe.opt.state_dict(),
            "lr_sched": train_pipe.lr_sched.state_dict(),
            "n_examps_seen": train_pipe.n_examps_seen,
            "n_batches_seen": train_pipe.n_batches_seen,
            "idx_epoch": train_pipe.idx_epoch,
            "idx_batch": idx_batch,
            "chkpt_thresh": train_pipe.chkpt_thresh,
            "killed": train_pipe._killed,
            "times": train_pipe.time_tracker.state_dict(),
        }
        with atomic_write(ArtifactManager.dpath_gen(gen) / "train_state.pt") as f:
            torch.save(state, f)

    @staticmethod
    @rank0
    def save_model(modelw):
        """The trial's product weights: the full state of the unwrapped model (encoders + logit scalars) as
        TRIAL_IDX/model.pt -- the trainval phase's deliverable, taken at its chkpt_stop (at chkpt_stop 0, the
        untrained pretrained model itself); loads back into VLMWrapper.build(cfg)'s model via load_state_dict."""
        with atomic_write(ArtifactManager.dpath_trial / "model.pt") as f:
            torch.save(modelw._unwrapped_model.state_dict(), f)

    @staticmethod
    def save_rng_states(rank, gen):
        rng_state = {
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_numpy": np.random.get_state(),
            "rng_random": random.getstate(),
        }
        with atomic_write(ArtifactManager.dpath_gen(gen) / f"rng_state_rank{rank}.pt") as f:
            torch.save(rng_state, f)

    @staticmethod
    @rank0
    def save_trial_state(data, gen):
        # data: the trial's recorded series as of THIS checkpoint -- what a resume restores (TrialData.resume).
        # data_trial.pkl at the trial root is the copy the reports read, rewritten at every checkpoint attempt
        # whether or not it commits, so it can run ahead of the checkpoint a resume lands on
        state = {
            "n_evals": data.n_evals,
            "timer_trial_elapsed": data.timer_trial.get_elapsed_time(),
            "data": data.data,
        }
        save_pickle(state, ArtifactManager.dpath_gen(gen) / "trial_state.pkl")

    @staticmethod
    @rank0
    def commit_checkpoint(gen, world_size, n_examps_seen):
        """Publish generation `gen` as the trial's resume point in place of the last one (utils.chkpt.commit): rank
        0's train + trial state and every rank's RNG state, all of which must be on disk by now."""
        fnames = ["train_state.pt", "trial_state.pkl", *(f"rng_state_rank{rank}.pt" for rank in range(world_size))]
        chkpt.commit(ArtifactManager.dpath_model_checkpoint, gen, fnames, n_examps_seen)

    @staticmethod
    def load_train_state():
        return torch.load(
            ArtifactManager.dpath_resume / "train_state.pt",
            map_location="cpu",
            weights_only=False,
        )

    @staticmethod
    def load_rng_state(rank):
        """Rank `rank`'s RNG states as the resume checkpoint saved them -- or None where it holds none for that rank:
        it was written by a run on fewer GPUs (a campaign resumed under allow-mixed-gpus)."""
        if f"rng_state_rank{rank}.pt" not in load_json(ArtifactManager.dpath_resume / chkpt.MANIFEST)["files"]:
            return None
        return torch.load(
            ArtifactManager.dpath_resume / f"rng_state_rank{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )

    @staticmethod
    def load_trial_state():
        return load_pickle(ArtifactManager.dpath_resume / "trial_state.pkl")
