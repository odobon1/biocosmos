import re
from pathlib import Path
from typing import List, Any, Dict, Optional

import torch

from utils.ddp import rank0
from utils.utils import atomic_write, load_json


class PrintLog:

    logging = False
    log_batch_general = None
    log_batch_grad_norm = None
    log_batch_scale_bias = None
    log_batch_similarity = None
    log_batch_kl = None
    log_batch_text_toks = None
    log_epoch = None
    log_eval = None
    log_init = None
    log_text_train = None
    log_text_eval = None

    @staticmethod
    @rank0
    def create_logs(dpath_logs, eval_logs, diag, infonce):
        """Open the trial's logs. A batch log is created only where something writes to it: diag
        (reporting.batch-diagnostics) decides grad_norm / sim_targ / kl / text_toks, and kl.log is an InfoNCE
        loss's (infonce) alone; a log left out stays None."""
        PrintLog.logging = True
        dpath_batch_logs = dpath_logs / "batch"
        dpath_batch_logs.mkdir(parents=True, exist_ok=True)
        PrintLog.log_batch_general = open(dpath_batch_logs / "general.log", "a", buffering=1)
        if diag["emb-logit-grads"] or diag["grad-norm-model"] or diag["delta-norm-model"]:
            PrintLog.log_batch_grad_norm = open(dpath_batch_logs / "grad_norm.log", "a", buffering=1)
        PrintLog.log_batch_scale_bias = open(dpath_batch_logs / "scale_bias.log", "a", buffering=1)
        if diag["sim-targ-stats"]:
            PrintLog.log_batch_similarity = open(dpath_batch_logs / "sim_targ.log", "a", buffering=1)
            if infonce:
                PrintLog.log_batch_kl = open(dpath_batch_logs / "kl.log", "a", buffering=1)
        if diag["text-toks"]:
            PrintLog.log_batch_text_toks = open(dpath_batch_logs / "text_toks.log", "a", buffering=1)
        PrintLog.log_epoch = open(dpath_logs / "epoch.log", "a", buffering=1)
        PrintLog.log_init = open(dpath_logs / "init.log", "a", buffering=1)
        PrintLog.log_text_train = open(dpath_logs / "text_train.log", "a", buffering=1)
        if eval_logs:  # the trainval phase runs no evals: nothing ever writes these
            PrintLog.log_eval = open(dpath_logs / "eval.log", "a", buffering=1)
            PrintLog.log_text_eval = open(dpath_logs / "text_eval.log", "a", buffering=1)

    @staticmethod
    def manifest(dpath_phase: Path, trials: List[tuple], seeds: List[int], in_progress: List[tuple]) -> None:
        """Write <dpath_phase>/phase_manifest.log: a human-readable snapshot bucketing every planned trial
        into Failed / Completed / Post-Render / In Progress / Queued. Regenerated at study kickoff and at each trial's
        start and finish so it tracks progress. `trials` is the full planned set of (dataset, arm, coord, seed)
        tuples in launch order, `seeds` the phase's seed sweep (a trial's dir is _trial/TRIAL_IDX, n its seed's 1-based index
        there, and its trial_id here dataset/arm/coord/TRIAL_IDX); `in_progress` are the trials currently running (the campaign runner's one, or every trial a pool
        worker owns; empty when nothing is). A trial
        is Completed if its metadata says so -- Post-Render instead for as long as its post-trial manifold-viz render
        is still owed (metadata's render_owed: the render is in flight, waiting its turn, or was cut off and is to be
        redone; a trial with nothing to render goes straight to Completed) -- In Progress if it's the running one, Failed
        if it left an error.log behind, else Queued. Completed, Post-Render and Failed entries carry the trial's recorded
        wall-clock as 'trial_id --- D-HH:MM:SS', dash-aligned per section; a Completed / Post-Render trial that kill-thresh
        cut short additionally carries ' --- ABANDON SHIP' (metadata's killed flag); Failed entries additionally carry example
        progress as ' --- E/N' (epoch index / n_epochs) and the failure type as
        ' --- RAM|VRAM|Other|Mixed' (the aggregate cause over the fatal retry loop's crashes, parsed
        from error.log's 'failure=' marker written by campaign_runner._log_trial_error). A trial that
        failed before ever writing metadata shows 'n/a'. The filesystem can't tell a running trial
        from a crashed one (both leave chkpts/in_progress); the caller passes the live trials in explicitly."""

        def fmt_trial_time(metadata_trial):
            seconds = int(float(metadata_trial["runtime"]["trial"]))
            days, seconds = divmod(seconds, 86400)
            hours, seconds = divmod(seconds, 3600)
            minutes, seconds = divmod(seconds, 60)
            return f"{days}-{hours:02}:{minutes:02}:{seconds:02}"

        def fmt_trial_progress(metadata_trial):
            progress = metadata_trial["progress"]
            return f"{progress['epoch']}/{progress['n_epochs']}"

        buckets: Dict[str, List[Any]] = {"Failed": [], "Completed": [], "Post-Render": [], "In Progress": [], "Queued": []}
        for trial in trials:
            dataset, arm, coord, seed = trial
            dpath_trial = dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord / "_trial" / str(seeds.index(seed) + 1)
            trial_id = f"{dataset}/{arm}/{coord}/{dpath_trial.name}"
            fpath_metadata_trial = dpath_trial / "trial_metadata.json"
            metadata_trial = load_json(fpath_metadata_trial) if fpath_metadata_trial.exists() else None
            if metadata_trial is not None and metadata_trial["complete"]:
                killed = metadata_trial["killed"]
                bucket = "Post-Render" if metadata_trial["render_owed"] else "Completed"
                buckets[bucket].append((trial_id, fmt_trial_time(metadata_trial) + (" --- ABANDON SHIP" if killed else "")))
            elif trial in in_progress:
                buckets["In Progress"].append(trial_id)
            elif (dpath_trial / "error.log").exists():
                failure = re.search(r"failure=(\w+)", (dpath_trial / "error.log").read_text()).group(1)
                if metadata_trial is None:
                    buckets["Failed"].append((trial_id, f"n/a --- {failure}"))
                else:
                    buckets["Failed"].append((trial_id, f"{fmt_trial_time(metadata_trial)} --- {fmt_trial_progress(metadata_trial)} --- {failure}"))
            else:
                buckets["Queued"].append(trial_id)

        section_emojis = {"Failed": "❌", "Completed": "✅", "Post-Render": "🎨", "In Progress": "🏃", "Queued": "⏳"}
        lines: List[str] = []
        for title in ("Failed", "Completed", "Post-Render", "In Progress", "Queued"):  # a trial moves up the list as it goes
            lines.append(f"{section_emojis[title]} {title}:")
            if title in ("Failed", "Completed", "Post-Render"):
                if buckets[title]:
                    lines.append(PrintLog._dash_aligned_lines(buckets[title]))
            else:
                lines.extend(buckets[title])
            lines.append("")
        with atomic_write(dpath_phase / "phase_manifest.log", "w", encoding="utf-8") as f:  # a reader never sees it half-rewritten
            f.write("\n".join(lines).rstrip() + "\n")

    @staticmethod
    def study_manifest(dpath_study: Path, progress: Optional[Dict[str, tuple]], active: bool) -> None:
        """Write <dpath_study>/study_manifest.log: the study's name -- with ' --- INACTIVE' behind it while the study is
        switched off (`active: false`) -- over one dash-aligned line per phase its yaml names, 'Screen' / 'Refine' /
        'TrainVal --- [complete/planned]': the phase's trial completion progress. `progress` is {phase: (n complete,
        n planned)} in phase order (campaign_runner._study_progress); None, for a yaml that doesn't load, leaves the
        header alone."""
        labels = {"screen": "Screen", "refine": "Refine", "trainval": "TrainVal"}
        lines = [dpath_study.name + ("" if active else " --- INACTIVE")]
        if progress is not None:
            lines += ["", PrintLog._dash_aligned_lines([(labels[phase], f"[{n}/{n_planned}]") for phase, (n, n_planned) in progress.items()])]
        with atomic_write(dpath_study / "study_manifest.log", "w", encoding="utf-8") as f:  # a reader never sees it half-rewritten
            f.write("\n".join(lines) + "\n")

    @staticmethod
    def camp_manifest(dpath_campaign: Path, studies: List[tuple]) -> None:
        """Write <dpath_campaign>/camp_manifest.log: the campaign's name over one dash-aligned line per study in its
        config dir, 'STUDY --- [complete/planned]' -- the study's trial completion progress across its phases, a trial
        the refine phase copies from screening counted once -- with ' --- INACTIVE' behind it for a study switched off.
        `studies`: (study name, (n complete, n planned) | None, active) in name order (campaign_runner._write_manifests);
        None, for a yaml that doesn't load, reads '[n/a]'."""
        lines = [dpath_campaign.name]
        if studies:
            lines += ["", PrintLog._dash_aligned_lines([
                (study_name, ("[n/a]" if progress is None else f"[{progress[0]}/{progress[1]}]") + ("" if active else " --- INACTIVE"))
                for study_name, progress, active in studies])]
        with atomic_write(dpath_campaign / "camp_manifest.log", "w", encoding="utf-8") as f:  # a reader never sees it half-rewritten
            f.write("\n".join(lines) + "\n")

    @staticmethod
    @rank0
    def texts(texts_sb):
        if PrintLog.logging:
            text_printout = "\n".join(texts_sb)
            PrintLog.log_text_train.write(text_printout)

    @staticmethod
    @rank0
    def texts_eval(eval_pipe):
        if PrintLog.logging:
            texts_by_partition = eval_pipe.get_eval_texts()
            lines = []
            for partition, texts in texts_by_partition.items():
                lines.append(f"[{partition}]")
                lines.extend(texts)
                lines.append("")
            PrintLog.log_text_eval.write("\n".join(lines))
            PrintLog.wrote_text_eval = True

    @staticmethod
    def _make_epoch_header(epoch_first, epoch_last, n_epochs, width=75):
        label = f"Epoch {epoch_last}" if epoch_first == epoch_last else f"Epochs {epoch_first}-{epoch_last}"
        return f"{f' {label}/{n_epochs} ':#^{width}}"

    @staticmethod
    @rank0
    def batch_logs_epoch_header(epoch_first, epoch_last, n_epochs):
        if PrintLog.logging:
            header_epoch = PrintLog._make_epoch_header(epoch_first, epoch_last, n_epochs) + "\n"
            for handle in (PrintLog.log_batch_general, PrintLog.log_batch_grad_norm, PrintLog.log_batch_scale_bias,
                           PrintLog.log_batch_similarity, PrintLog.log_batch_kl, PrintLog.log_batch_text_toks):
                if handle is not None:  # None: nothing logs to it (create_logs)
                    handle.write(header_epoch)

    @staticmethod
    @rank0
    def epoch(time_train, time_train_avg, time_data_wait_ranks, loss_train_avg, loss_train_raw_avg, n_examps_seen, epoch_first, epoch_last, n_epochs):

        SECTION_WIDTH = 66

        lines_epoch = [
            PrintLog._make_epoch_header(epoch_first, epoch_last, n_epochs, width=SECTION_WIDTH),
            PrintLog._dash_aligned_lines((
                ("Loss", f"{loss_train_avg:.3e}"),
                ("Raw Loss", f"{loss_train_raw_avg:.3e}"),
                ("Examples Seen", f"{n_examps_seen:,}"),
                ("Time", f"{time_train:.2f} s (avg: {time_train_avg:.2f} s)"),
                ("Data Wait", " | ".join(f"r{i}: {w:.2f} s" for i, w in enumerate(time_data_wait_ranks))),
            )),
            f"{'':#^{SECTION_WIDTH}}",
            "",
        ]
        print("\n".join(lines_epoch))
        if PrintLog.logging:
            PrintLog.log_epoch.write("\n".join(lines_epoch))

    @staticmethod
    @rank0
    def trial_time(data):
        # data is the trial's TrialData (None off-rank0; the @rank0 body never runs there); the timer
        # accumulates across resumes, so this is the trial's total wall-clock
        seconds = int(data.timer_trial.get_elapsed_time())
        days, seconds = divmod(seconds, 86400)
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        print(f"Total Trial Time: {days}-{hours:02}:{minutes:02}:{seconds:02}")

    @staticmethod
    @rank0
    def batch_logit_scalars(model):
        """The scale_bias.log line's values, {s / b -> float} for the logit scalars the model carries
        (frozen ones included; the scale as the raw exp(logit_scale), which sits above 100 while
        logits.scalars.scale.clamp holds). Read by the train loop BEFORE the batch's optimizer step, so the line
        carries the values the batch's grad_norm / sim_targ lines were computed under, then handed to
        .batch, which writes after the step (its grad_norm line carries the update norm)."""
        values = {}
        for key, attr in (("s", "logit_scale"), ("b", "logit_bias"), ("s2", "logit_scale2"), ("b2", "logit_bias2")):
            scalar = getattr(model.module, attr, None)
            if scalar is None:
                continue
            if key.startswith("s"):
                values[key] = scalar.detach().exp().item()
            else:
                values[key] = scalar.detach().item() if isinstance(scalar, torch.Tensor) else float(scalar)
        return values

    @staticmethod
    @rank0
    def batch(idx_batch, lr, loss_batch, embs_img_b, embs_txt_b, logits, logit_scalars, grad_norm_model,
              delta_norm_model, batch_stats, text_toks, diag):

        def tensor_grad_l2_norm(x: torch.Tensor | None) -> float:
            if x is None:
                return float("nan")
            if x.grad is None:
                return float("nan")
            return x.grad.detach().pow(2).sum().sqrt().item()

        def branch_grad_l2_norm(branches) -> float:
            # aggregate over the branch tuple ([img-row, txt-col] each): norm of the
            # elementwise-summed branch grads. FOSA contributes two or four active logits.
            # For bif-bce the two un-halved branches each carry the full incoming grad, so
            # the aggregate reads 2x the non-bifurcated norm, consistent with the 2x loss.
            grads = [b.grad.float() for b in branches if b.grad is not None]
            if not grads:
                return float("nan")
            return sum(grads).pow(2).sum().sqrt().item()

        # each enabled reporting.batch-diagnostics component contributes its own grad_norm.log fields; with
        # every component off the line has none and is skipped outright (as is the sim_targ line when
        # sim-targ-stats is off -- batch_stats arrives None). A log nothing writes to was never created
        # (create_logs)
        fields_grad_norm = []
        if diag["emb-logit-grads"]:
            fields_grad_norm.append(f"img={tensor_grad_l2_norm(embs_img_b):.4e}")
            fields_grad_norm.append(f"txt={tensor_grad_l2_norm(embs_txt_b):.4e}")
            # logits: the branch tuple, or None on the chunked path (loss_chunk_size != null), where no
            # full logit matrix exists, so the diagnostic is structurally unavailable -- omit the field
            # rather than log nan
            if logits is not None:
                fields_grad_norm.append(f"logit={branch_grad_l2_norm(logits):.4e}")
        if diag["grad-norm-model"]:
            fields_grad_norm.append(f"model={grad_norm_model:.4e}")
        if diag["delta-norm-model"]:
            fields_grad_norm.append(f"step={delta_norm_model:.4e}")  # ||delta theta||: the update the optimizer actually applied
        line_grad_norm = " ".join(fields_grad_norm)

        # the pre-step read (batch_logit_scalars), so the line sits on the batch's own alpha / bias
        line_logits_param = " ".join(f"{key}={value:.4e}" for key, value in logit_scalars.items())

        batch_str = f"batch {idx_batch}:"
        if PrintLog.logging:
            PrintLog.log_batch_general.write(
                f"{batch_str:<10} "
                f"lr={lr:.2e} "
                f"loss={loss_batch:.4e} "
                # a unitless loss blend's effective lambda (batch_stats: needs reporting.batch-diagnostics.sim-targ-stats)
                + (f"lambda_eff={batch_stats['lambda_eff']:.4f} " if batch_stats is not None and "lambda_eff" in batch_stats else "")
                + f"\n"
            )
            if line_grad_norm:
                PrintLog.log_batch_grad_norm.write(
                    f"{batch_str:<10} "
                    f"{line_grad_norm}"
                    f"\n"
                )
            PrintLog.log_batch_scale_bias.write(
                f"{batch_str:<10} "
                f"{line_logits_param}"
                f"\n"
            )
            # the batch's text-token stats (reporting.batch-diagnostics.text-toks; off: no line): the
            # fewest / most tokens of a text over the tokenizer's context length (special tokens counted,
            # padding not) and, where the tokenizer has an UNK token at all (SigLIP's; CLIP's has none, so its
            # line omits them), the texts carrying one over the batch size and the fewest / most UNK tokens
            # of a text
            if diag["text-toks"]:
                tt = text_toks
                PrintLog.log_batch_text_toks.write(
                    f"{batch_str:<10} "
                    f"min_toks={tt['min_toks']}/{tt['max_len']} "
                    f"max_toks={tt['max_toks']}/{tt['max_len']}"
                    + (f" n_unk_examps={tt['n_unk_examps']}/{tt['batch_size']} "
                       f"min_unk_toks={tt['min_unk_toks']} "
                       f"max_unk_toks={tt['max_unk_toks']}" if "n_unk_examps" in tt else "")
                    + "\n"
                )
            if batch_stats is not None:
                stat_groups = ["sim", "targ"]
                PrintLog.log_batch_similarity.write(
                    f"{batch_str:<10} "
                    + " | ".join(
                        f"{group}: min={batch_stats[f'{group}_min']: .4f} max={batch_stats[f'{group}_max']: .4f} "
                        f"mean={batch_stats[f'{group}_mean']: .4f}"
                        for group in stat_groups
                    )
                    + "\n"
                )
            # the InfoNCE KL decomposition, the kl.log line's five values -- the raw D_KL(y || p), its
            # structural part, the two representational parts summed (E_R = E_UR + E_IR, derived here as
            # it is in the KL panels) and each of them. InfoNCE only (infonce_batch_stats), so a
            # BCE-family loss's line is skipped like its panels are
            if batch_stats is not None and "kl" in batch_stats:
                PrintLog.log_batch_kl.write(
                    f"{batch_str:<10} "
                    f"KL={batch_stats['kl']:.4e} "
                    f"E_U={batch_stats['kl_u']:.4e} "
                    f"E_R={batch_stats['kl_ur'] + batch_stats['kl_ir']:.4e} "
                    f"E_UR={batch_stats['kl_ur']:.4e} "
                    f"E_IR={batch_stats['kl_ir']:.4e}"
                    f"\n"
                )

    @staticmethod
    @rank0
    def eval(
        eval_metrics: Dict[str, Any],
        eval_pipe,
        eval_regimes: Dict[str, str],
        header: Optional[str] = None,
        banner_suffix: Optional[str] = None,
        n_examps_seen: Optional[int] = None,
        time_eval: Optional[float] = None,
        time_eval_avg: Optional[float] = None,
    ) -> None:
        
        SECTION_WIDTH = 77

        def _format_composite_block(title: str, map_scores: Dict[str, Any]) -> str:
            pairs = [
                ("Global", f"{map_scores['global']:.4f}"),
                ("I2I", f"{map_scores['i2i']:.4f}"),
                *((p.upper(), f"{map_scores[p]:.4f}") for p in partitions),
            ]
            return f"{title:-^{SECTION_WIDTH}}\n" + PrintLog._dash_aligned_lines(pairs) + "\n"
        
        partitions = eval_pipe.partitions

        lines_comp = f"{' ID/OOD Eval ':=^{SECTION_WIDTH}}\n"

        # one block per eval regime in play (reporting.yaml's `eval`), under its reported name
        for regime_key, regime_name in eval_regimes.items():
            lines_comp += _format_composite_block(
                f" {regime_name} Composite mAP ",
                eval_metrics["scores"][regime_key]["comp"]["map"],
            )

        loss_pairs = [
            (partition.upper(), f"{eval_metrics['loss_raw'][partition]:.3e}")
            for partition in partitions
            if eval_metrics["loss_raw"][partition] is not None
        ]
        lines_loss = (f"{' Loss ':-^{SECTION_WIDTH}}\n" + PrintLog._dash_aligned_lines(loss_pairs) + "\n") if loss_pairs else ""

        lines_sim_targ = ""
        if eval_metrics["sim_targ"]["comb"] is not None:  # the point stats over every partition's chunks together
            def _fmt_stats(prefix):
                stats = eval_metrics["sim_targ"]["comb"]
                return (
                    f"min={stats[f'{prefix}_min']: .4f} max={stats[f'{prefix}_max']: .4f} "
                    f"mean={stats[f'{prefix}_mean']: .4f}"
                )
            sim_targ_pairs = [
                ("Sim", _fmt_stats("sim")),
                ("Targ", _fmt_stats("targ")),
            ]
            lines_sim_targ = f"{' Sim/Targ ':-^{SECTION_WIDTH}}\n" + PrintLog._dash_aligned_lines(sim_targ_pairs) + "\n"

        lines_info = ""
        info = []
        if n_examps_seen is not None:
            info.append(("Examples Seen", f"{n_examps_seen:,}"))
        if time_eval is not None:
            time_str = f"{time_eval:.2f} s"
            if time_eval_avg is not None:
                time_str += f" (avg: {time_eval_avg:.2f} s)"
            info.append(("Time", time_str))
        if len(info) > 0:
            lines_info += f"{' Info ':=^{SECTION_WIDTH}}\n"
            lines_info += PrintLog._dash_aligned_lines(info) + "\n"

        eval_header = f" Eval {header} " if header is not None else " Eval "
        banner = f"{eval_header:#^{SECTION_WIDTH}}"
        if banner_suffix is not None:
            banner += f" {banner_suffix}"
        eval_printout = (
            f"{banner}\n"
            f"{lines_comp}"
            f"{lines_loss}"
            f"{lines_sim_targ}"
            f"{lines_info}"
            f"{'':#^{SECTION_WIDTH}}\n"
        )
        print(eval_printout)
        if PrintLog.logging:
            PrintLog.log_eval.write(eval_printout)

    @staticmethod
    @rank0
    def init_train(cfg_train):

        lines = [
            "",
            PrintLog._dash_aligned_lines((
                ("Campaign", cfg_train.campaign),
                ("Study",    cfg_train.study),
                ("Phase",    cfg_train.phase),
                ("Arm",      cfg_train.arm),
                ("Coord",    cfg_train.coord),
                ("Dataset",  cfg_train.dataset),
                ("Split",    cfg_train.split["split"]),
                ("Seed",     cfg_train.seed),
            )),
            "",
            PrintLog._dash_aligned_lines((
                ("Epochs",      f"{cfg_train.general['n-epochs']} ({cfg_train.example_volume:,} examples)"),
                ("Checkpoints", f"{cfg_train.general['n-chkpts']} (every {cfg_train.chkpt_interval:,} examples)"),
                ("Batch Size",  f"{cfg_train.general['batch-size']}"),
            )),
            "",
            "=== Architecture ===",
            PrintLog._dash_aligned_lines((
                ("Model Type", cfg_train.model["arch"]["model-type"]),
                ("Non-Causal", cfg_train.model["arch"]["clip"]["non-causal"]),
            )),
            "",
        ]

        lines.extend([  # freeze block
            "=== Freeze ===",
            PrintLog._dash_aligned_lines((
                ("Image", cfg_train.model["freeze"]["image"]),
                ("Text",  cfg_train.model["freeze"]["text"]),
            )),
            "",
        ])

        lines.extend(PrintLog._format_loss_block(cfg_train.loss, cfg_train.fosa))  # loss block

        lines.extend(PrintLog._format_aug_block(cfg_train.aug_cfg))  # image augmentation block

        lines.extend([  # text templates block
            "=== Text Templates ===",
            PrintLog._dash_aligned_lines((
                ("Train", cfg_train.general["text-template"]["train"]),
                ("Eval",  cfg_train.general["text-template"]["eval"]),
            )),
            "",
        ])

        lines.extend([  # optimization block
            "=== Optimization ===",
            "LR",
            PrintLog._dash_aligned_lines([
                ("- Init",         cfg_train.lr["init"]),
                ("- Decay Factor", cfg_train.lr["decay-factor"]),
                ("- Warmup",       f"{cfg_train.lr['warmup']:,}"),
            ]),
            PrintLog._dash_aligned_lines([
                ("Weight Decay", cfg_train.opt['wd']),
                ("β1", cfg_train.opt['beta1']),
                ("β2", cfg_train.opt['beta2']),
                ("ε",  cfg_train.opt['eps']),
            ]),
            "Weight Decay Exclusion",
            PrintLog._dash_aligned_lines([
                ("- Text Vocab",           cfg_train.opt["wd-excl"]["text-vocab"]),
                ("- SigLIP Pooling Query", cfg_train.opt["wd-excl"]["siglip"]["pooling-query"]),
            ]),
            "",
        ])

        lines.extend(PrintLog._format_hw_block(cfg_train))  # hardware block

        print(*lines, sep="\n")
        if PrintLog.logging:
            PrintLog.log_init.write("\n".join(lines) + "\n")

    @staticmethod
    def _format_hw_block(cfg_train):
        map_chunk_size = cfg_train.hw.eval["map-chunk-size"]
        lines_hw = [
            "=== Hardware ===",
            PrintLog._dash_aligned_lines((
                ("Num. GPUs",       cfg_train.n_gpus),
                ("Num. CPUs",       cfg_train.n_cpus),
                ("RAM",             f"{cfg_train.ram} GB"),
                ("Num. Workers",    cfg_train.n_workers),
                ("Prefetch Factor", cfg_train.prefetch_factor),
                ("Device",          cfg_train.device),
            )),
            "Chunk Size",
            PrintLog._dash_aligned_lines((
                ("- img-to-img mAP",  f"{map_chunk_size['img2img']:,}"),
                ("- cross-modal mAP", f"{map_chunk_size['cross-modal']:,}"),
            )),
            "",
        ]
        return lines_hw

    @staticmethod
    def _format_loss_block(cfg_loss: dict, cfg_fosa: dict) -> list[str]:

        lines = ["=== Loss ==="]
        # the live target specs with their blend weights (utils.loss.targ_specs)
        lambda_ = cfg_loss["blend"]["lambda"]
        targs = [(w, cfg_targ["targ"]) for w, cfg_targ in ((1.0 - lambda_, cfg_loss["loss1"]), (lambda_, cfg_loss["loss2"])) if w != 0.0]
        info = [
            ("Crit", cfg_loss["crit"]),
            ("Sim", cfg_loss["sim"]),
            ("Targs", " + ".join(f"{w:g} {targ}" for w, targ in targs) if len(targs) > 1 else targs[0][1]),
            *((("Blend Type", cfg_loss["blend"]["type"]),) if len(targs) > 1 else ()),
            *((("Shared Logit Scalars", cfg_loss["logits"]["scalars"]["shared"]),) if len(targs) > 1 and cfg_loss["blend"]["type"] == "loss" else ()),
            ("Unitless", cfg_loss["unitless"]),
        ]
        if cfg_loss["bce"]["fosa"]:
            info.extend([
                ("FOSA sim type", cfg_fosa["sim-type"]),
                ("FOSA loss weighting", cfg_fosa["loss-weighting"]),
                ("FOSA orth", cfg_fosa["orth"]),
                ("FOSA sharpness", cfg_fosa["sharpness"]),
                ("FOSA root offset", cfg_fosa["offset-root"]),
                ("FOSA tip offset", cfg_fosa["offset-tips"]),
            ])
        lines.append(PrintLog._dash_aligned_lines(info))

        gamma, beta = cfg_loss["wting"]["cls-imb"]["inv-freq-gamma"], cfg_loss["wting"]["cls-imb"]["class-bal-beta"]
        if gamma != 0.0 or beta != 0.0:
            lines_cw = [
                "Class Weighting",
                PrintLog._dash_aligned_lines((
                    ("- Type", "inv-freq" if gamma != 0.0 else "class-bal"),
                    *((("- gamma", gamma),) if gamma != 0.0 else ()),
                    *((("- beta", beta),) if beta != 0.0 else ()),
                )),
            ]
            lines.extend(lines_cw)

        if "focal-gamma" in cfg_loss["wting"]:
            lines_focal = [
                "Focal",
                PrintLog._dash_aligned_lines((
                    ("- gamma", cfg_loss["wting"]["focal-gamma"]),
                )),
            ]
            lines.extend(lines_focal)

        if cfg_loss.get("wting", {}).get("bce", {}).get("dsmr", False):
            lines.append("DSMR Enabled")

        if cfg_loss["vicreg"]["var"]["lambda"] != 0.0:
            lines_vicreg = [
                "Variance Penalty",
                PrintLog._dash_aligned_lines((
                    ("- lambda", cfg_loss["vicreg"]["var"]["lambda"]),
                    ("- c", cfg_loss["vicreg"]["var"]["c"]),
                )),
            ]
            lines.extend(lines_vicreg)

            if cfg_loss["vicreg"]["decorr"]["lambda-factor"] != 0.0:
                lines_decorr = [
                    "Decorrelation Penalty",
                    PrintLog._dash_aligned_lines((
                        ("- type", cfg_loss["vicreg"]["decorr"]["type"]),
                        ("- lambda-factor", cfg_loss["vicreg"]["decorr"]["lambda-factor"]),
                    )),
                ]
                lines.extend(lines_decorr)

        cfg_logits = cfg_loss["logits"]
        cfg_scalars = cfg_logits["scalars"]
        lines_logits = [
            "Logits",
            PrintLog._dash_aligned_lines((
                ("- Scalar LR Factor", cfg_scalars["lr-factor"]),
                ("- Scale Init",   cfg_scalars["scale"]["init"]),
                ("- Scale Freeze", cfg_scalars["scale"]["freeze"]),
                ("- Scale Clamp",  cfg_scalars["scale"]["clamp"]),
                ("- Center",       cfg_logits["bce"]["center"]),
                ("- Bias Init",    cfg_scalars["bce"]["bias"]["init"]),
                ("- Bias Freeze",  cfg_scalars["bce"]["bias"]["freeze"]),
            )),
        ]
        lines.extend(lines_logits)

        lines.append("")

        return lines

    @staticmethod
    def _format_aug_block(aug: dict) -> list[str]:
        lines = ["=== Image Augmentation ==="]

        lines.append("RRCrop")
        lines.append(PrintLog._dash_aligned_lines([
            ("- Scale", (aug["rrcrop"]["scale-min"], 1.0)),
        ]))

        if aug.get("hflip", False):
            lines.append("Horizontal Flip Enabled")

        if "cjit" in aug:
            lines.append(f"Color Jitter (p={aug['cjit']['prob']})")
            lines.append(PrintLog._dash_aligned_lines([
                ("- Brightness", aug["cjit"]["brightness"]),
                ("- Contrast",   aug["cjit"]["contrast"]),
                ("- Saturation", aug["cjit"]["saturation"]),
                ("- Hue",        aug["cjit"]["hue"]),
            ]))

        if "sharpness" in aug:
            lines.append(PrintLog._dash_aligned_lines([
                (f"Sharpness (p={aug['sharpness']['prob']})", aug["sharpness"]["factor"]),
            ]))

        if "gblur" in aug:
            lines.append(f"Gaussian Blur (p={aug['gblur']['prob']})")
            lines.append(PrintLog._dash_aligned_lines([
                ("- Kernel Size", aug["gblur"]["kernel-size"]),
                ("- Sigma",       (aug["gblur"]["sigma"]["min"], aug["gblur"]["sigma"]["max"])),
            ]))

        lines.append("")
        return lines

    @staticmethod
    def _dash_aligned_lines(metric_pairs):
        labels, values = zip(*metric_pairs)
        max_len = max(len(label) for label in labels)
        n_dashes = [3 + (max_len - len(label)) for label in labels]
        lines = [f"{label} {'-' * nd} {value}" for label, nd, value in zip(labels, n_dashes, values)]
        return "\n".join(lines)

    @staticmethod
    @rank0
    def close_logs():
        for handle in (
            PrintLog.log_batch_general,
            PrintLog.log_batch_grad_norm,
            PrintLog.log_batch_scale_bias,
            PrintLog.log_batch_similarity,
            PrintLog.log_batch_kl,
            PrintLog.log_batch_text_toks,
            PrintLog.log_epoch,
            PrintLog.log_eval,
            PrintLog.log_init,
            PrintLog.log_text_train,
            PrintLog.log_text_eval,
        ):
            if handle is not None and not handle.closed:
                handle.close()
