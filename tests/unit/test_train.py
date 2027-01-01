import errno
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open_clip
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import train
from models import CLIP_MODELS, SIGLIP_MODELS
from train import TrainPipeline, _deliver_base_model, kill_chkpt, pass_epoch_span, examps_stop
from tests.unit.test_chunked_loss_ddp import _free_port
from utils import chkpt, stop
from utils.log import PrintLog
from utils.timing import TimeTracker
from utils.train import ENV_SESSION, ArtifactManager, TrialData, copy_viz, format_mem, merge_mem
from utils.utils import save_json, save_pickle, load_pickle


def _full_loss_cfg(crit="bce", lambda_=0.0):
    return {
        "crit": crit,
        "sim": "cos",
        "blend": {"lambda": lambda_, "type": "targ"},
        "unitless": False,
        "xnce": {"block-res": None},
        "bce": {"fosa": False, "targ-mass-neut": False},
        "wting": {
            "cls-imb": {"inv-freq-gamma": 0.5, "class-bal-beta": 0.0, "norm": True},
            "focal-gamma": 2.0,
            "bce": {"dsmr": True},
        },
        "logits": {
            "scalars": {
                "shared": True, "lr-factor": 1.0,
                "scale": {"init": None, "freeze": False, "clamp": False},
                "bce": {"bias": {"init": None, "freeze": False}},
            },
            "bce": {"center": None},
        },
        "vicreg": {"var": {"lambda": 0.0, "c": 0.5}, "decorr": {"lambda-factor": 0.0, "type": "cov"}},
        "loss1": _targ_cfg("mp"),
        "loss2": _targ_cfg("phylo"),
    }


def _targ_cfg(targ):
    return {"targ": targ, "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}}


@dataclass
class _FakeCoordCfg:
    campaign: str = "c"
    study: str = "s"
    phase: str = "screen"
    arm: str = "sp"
    coord: str = "base"
    seed: int = 42
    idx_seed: int = 0
    idx_trial: int = 1
    n_trials_total: int = 8
    dataset: str = "cub"
    split: dict = field(default_factory=lambda: {"split": "main7", "train-pt": "train"})
    general: dict = field(default_factory=lambda: {"n-epochs": 5, "n-chkpts": 5, "batch-size": 1_024})
    reporting: dict = field(default_factory=dict)
    operational: dict = field(default_factory=lambda: {"dev": False, "kill-thresh": None, "del-base-eval-cache": None})
    model: dict = field(default_factory=lambda: {
        "arch": {"model-type": "siglip-vitb16", "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}},
        "dropout": {"patch-dropout": 0.0, "siglip": {"proj-head": 0.0, "stoch-depth": None}},
    })
    loss: dict = field(default_factory=_full_loss_cfg)
    fosa: dict = field(default_factory=lambda: {
        "sharpness": 17.5, "offset-root": 0.1, "offset-tips": 0.2,
        "sim-type": "rms-scaled", "loss-weighting": "rms", "orth": True,
    })
    opt: dict = field(default_factory=lambda: {"wd": 0.0, "wd-excl": {"text-vocab": True, "siglip": {"pooling-query": True}}})
    lr: dict = field(default_factory=lambda: {"warmup": 0.04})
    hw: dict = field(default_factory=lambda: {"loss_chunk_size": {"bce": 128, "xnce": None, "fosa": None}})
    live: dict = field(default_factory=dict)

    def __post_init__(self):
        # derived in TrainConfig.__post_init__, not config fields
        self.example_volume = 102_500
        self.examps_per_epoch = 20_500


def test_save_metadata_coord_splits_config_and_crash_count(tmp_path, monkeypatch) -> None:
    # coord-level config params go to config.json; coord_metadata.json holds the mutable state --
    # n_crashes (bumped by the campaign runner), sel_chkpt (rewritten at each trial end), and the
    # precomputed horizon (example/step totals with their LR-warmup shares). A later
    # trial of the same coord must re-assert config.json unchanged and must not reset the state.
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    cfg = _FakeCoordCfg()

    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "config.json").read_text())
    assert "loss" in config and "loss1" in config["loss"] and "phase" not in config and "arm" not in config and "coord" not in config  # config params kept, identity keys stripped
    assert config["split"] == {"train-pt": "train"} and "operational" not in config  # the split name and the run-management knobs stripped, the partition kept
    assert config["general"] == {"batch-size": 1_024}  # n-epochs / n-chkpts are dataset-resolved, not coord params
    assert json.loads((tmp_path / "coord_metadata.json").read_text()) == {
        "n_crashes": {"ram": 0, "vram": 0, "other": 0},
        "horizon": {
            # ceil(102_500 / 1_024): the batch that reaches example_volume still steps; warmup is the share OF
            # each total: round(0.04 x 102_500) = 4_100 examples, ceil'd to steps
            "n_steps": {"total": 101, "warmup": 5},
            # the examples those steps actually consume (101 x 1_024, 5 x 1_024), not the unaligned targets
            "n_examps": {"total": 103_424, "warmup": 5_120},
            "examps_per_epoch": 20_500,
        },
        "sel_chkpt": {},
    }

    metadata = {
        "n_crashes": {"ram": 1, "vram": 2, "other": 4},
        "horizon": {
            "n_steps": {"total": 101, "warmup": 5},
            "n_examps": {"total": 103_424, "warmup": 5_120},
            "examps_per_epoch": 20_500,
        },
        "sel_chkpt": {"idx": 3, "n_trials": 2, "mean_score": "0.5000"},
    }
    (tmp_path / "coord_metadata.json").write_text(json.dumps(metadata))  # runner/trials mutate it
    ArtifactManager.save_metadata_coord(cfg)  # a later trial re-saves: must not raise, must not reset the state
    assert json.loads((tmp_path / "coord_metadata.json").read_text()) == metadata
    assert json.loads((tmp_path / "config.json").read_text()) == config

    cfg.general["n-epochs"] = 2  # general.n-epochs is pruned from config.json, so a differing resolved duration still matches it
    ArtifactManager.save_metadata_coord(cfg)
    assert json.loads((tmp_path / "config.json").read_text()) == config


def test_save_metadata_coord_holds_a_coord_to_its_params_less_the_live_ones(tmp_path, monkeypatch) -> None:
    # a coord's trials all train under its config.json: a later trial whose config differs from it is refused. The
    # study's live params (TrainConfig.live) are the exception -- re-read between trials, they may read differently
    # by the next one: the file keeps them as the coord's first trial had them
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    cfg = _FakeCoordCfg(live={"lr": {"warmup": 0.04}, "hw": {"n-workers": 2}})
    cfg.hw.update({"n_workers": 2, "mixed_prec": True})
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["lr"]["warmup"] == 0.04 and "live" not in config
    assert config["hw"] == {"n-workers": 2, "mixed-prec": True, "loss-chunk-size": {"bce": 128, "xnce": None}}

    cfg.lr["warmup"], cfg.hw["n_workers"] = 0.5, 8  # the live params, re-read
    ArtifactManager.save_metadata_coord(cfg)
    assert json.loads((tmp_path / "config.json").read_text()) == config

    cfg.hw["mixed_prec"] = False  # a frozen one
    with pytest.raises(AssertionError, match="Coord params changed!"):
        ArtifactManager.save_metadata_coord(cfg)


@pytest.mark.parametrize("enabled,orth", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("tile_size", [None, 16])
def test_save_metadata_coord_fosa(tmp_path, monkeypatch, enabled, orth, tile_size):
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    cfg = _FakeCoordCfg()
    cfg.hw["loss_chunk_size"]["fosa"] = tile_size
    cfg.loss["bce"]["fosa"] = enabled
    cfg.fosa["orth"] = orth
    cfg.loss["wting"]["cls-imb"]["inv-freq-gamma"] = 0.0
    del cfg.loss["wting"]["focal-gamma"]
    cfg.loss["wting"]["bce"]["dsmr"] = False
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["loss"]["bce"] == {"fosa": enabled}
    if enabled:
        assert config["fosa"] == cfg.fosa
    else:
        assert "fosa" not in config
    assert config["hw"]["loss-chunk-size"] == ({"fosa": tile_size} if enabled else {"bce": 128, "xnce": None})


@pytest.mark.parametrize("model,crit,targ", [("clip-vitb16", "bce", "mp"), ("siglip-vitb16", "bif-bce", "sp")])
def test_save_metadata_coord_drops_inert_bce_toggles(tmp_path, monkeypatch, model, crit, targ):
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    cfg = _FakeCoordCfg()
    cfg.model["arch"]["model-type"] = model
    cfg.loss["crit"] = crit
    cfg.loss["loss1"]["targ"] = targ
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "config.json").read_text())
    assert "bce" not in config["loss"] and "fosa" not in config


def test_fosa_log_identifies_active_settings_only():
    cfg = _FakeCoordCfg()
    assert "FOSA" not in "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa))
    cfg.loss["bce"]["fosa"] = True
    cfg.fosa.update({"sim-type": "mass-scaled", "loss-weighting": "rms", "orth": False})
    text = "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa))
    for label, key in (("sim type", "sim-type"), ("loss weighting", "loss-weighting"), ("sharpness", "sharpness"),
                       ("root offset", "offset-root"), ("tip offset", "offset-tips"), ("orth", "orth")):
        assert any(line.startswith(f"FOSA {label}") and line.endswith(str(cfg.fosa[key])) for line in text.splitlines())


def test_save_metadata_coord_records_the_variance_penalty_threshold_only_when_on(tmp_path, monkeypatch) -> None:
    # loss.vicreg.var.lambda is the switch and always recorded (0.0: the penalty off); c only where the penalty reads it
    for name, lambda_, expected in (("off", 0.0, {"lambda": 0.0}), ("on", 0.25, {"lambda": 0.25, "c": 0.75})):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / name)
        cfg = _FakeCoordCfg()
        cfg.loss["vicreg"]["var"] = {"lambda": lambda_, "c": 0.75}
        ArtifactManager.save_metadata_coord(cfg)
        assert json.loads((tmp_path / name / "config.json").read_text())["loss"]["vicreg"]["var"] == expected


def test_save_metadata_coord_records_the_decorrelation_block_only_as_far_as_it_is_read(tmp_path, monkeypatch) -> None:
    # lambda_decorr = var.lambda * decorr.lambda-factor: under var.lambda 0.0 nothing reads the decorr block, which
    # goes whole; otherwise its factor is the penalty's switch and always recorded (0.0: off), the type only where
    # the penalty reads it
    cases = (("var_off", 0.0, 0.5, None), ("factor_off", 0.25, 0.0, {"lambda-factor": 0.0}),
             ("on", 0.25, 0.5, {"lambda-factor": 0.5, "type": "corr"}))
    for name, lambda_, factor, expected in cases:
        (tmp_path / name).mkdir()
        monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / name)
        cfg = _FakeCoordCfg()
        cfg.loss["vicreg"] = {"var": {"lambda": lambda_, "c": 0.75}, "decorr": {"lambda-factor": factor, "type": "corr"}}
        ArtifactManager.save_metadata_coord(cfg)
        assert json.loads((tmp_path / name / "config.json").read_text())["loss"]["vicreg"].get("decorr") == expected


def test_variance_penalty_log_identifies_a_live_penalty_only():
    cfg = _FakeCoordCfg()
    assert "Variance Penalty" not in "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa))
    cfg.loss["vicreg"]["var"] = {"lambda": 0.25, "c": 0.75}
    lines = "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa)).splitlines()
    block = lines[lines.index("Variance Penalty") + 1:][:2]
    assert block[0].startswith("- lambda") and block[0].endswith(" 0.25")
    assert block[1].startswith("- c") and block[1].endswith(" 0.75")


def test_decorrelation_penalty_log_identifies_a_live_penalty_only():
    # live under both of its switches: var.lambda and decorr.lambda-factor non-zero
    for lambda_, factor in ((0.0, 0.5), (0.25, 0.0)):
        cfg = _FakeCoordCfg()
        cfg.loss["vicreg"] = {"var": {"lambda": lambda_, "c": 0.75}, "decorr": {"lambda-factor": factor, "type": "corr"}}
        assert "Decorrelation Penalty" not in "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa))
    cfg = _FakeCoordCfg()
    cfg.loss["vicreg"] = {"var": {"lambda": 0.25, "c": 0.75}, "decorr": {"lambda-factor": 0.5, "type": "corr"}}
    lines = "\n".join(PrintLog._format_loss_block(cfg.loss, cfg.fosa)).splitlines()
    block = lines[lines.index("Decorrelation Penalty") + 1:][:2]
    assert block[0].startswith("- type") and block[0].endswith(" corr")
    assert block[1].startswith("- lambda-factor") and block[1].endswith(" 0.5")


def test_save_metadata_coord_prunes_inert_params(tmp_path, monkeypatch) -> None:
    # absence in config.json is the inert signal (the stats overrides table renders absent params
    # as '-'): every param another param renders inert must be pruned from the saved dict

    # SigLIP + BCE + inv-freq + loss2 off (the fake's defaults)
    (tmp_path / "s1").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s1")
    ArtifactManager.save_metadata_coord(_FakeCoordCfg())
    config = json.loads((tmp_path / "s1" / "config.json").read_text())
    assert "clip" not in config["model"]["arch"]  # non-causal is CLIP-only
    assert "proj-head" not in config["model"]["dropout"]["siglip"]  # arch.siglip.vis-proj-head null -> no head to drop out
    assert "stoch-depth" in config["model"]["dropout"]["siglip"]
    assert "loss2" not in config["loss"]  # lambda 0.0
    assert "type" not in config["loss"]["blend"] and config["loss"]["unitless"] is False  # a lone target: nothing to blend
    assert "shared" not in config["loss"]["logits"]["scalars"]  # ... and no second term to give its own logit scalars
    assert config["loss"]["loss1"] == {"targ": "mp"}  # the InfoNCE-only tsm sub-block pruned under a BCE crit
    assert config["loss"]["bce"] == {"fosa": False}  # targ-mass-neut is bif-bce-only
    assert config["loss"]["wting"]["cls-imb"] == {"inv-freq-gamma": 0.5, "norm": True}  # class-bal off (beta 0.0)
    assert "freeze" in config["loss"]["logits"]["scalars"]["bce"]["bias"]  # SigLIP logit_bias is a real Parameter
    assert config["opt"] == {"wd": 0.0}  # no weight decay: nothing for wd-excl to keep out of it

    # SigLIP under a weight decay: both wd-excl toggles are read
    (tmp_path / "s9").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s9")
    cfg = _FakeCoordCfg()
    cfg.opt["wd"] = 0.2
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s9" / "config.json").read_text())
    assert config["opt"]["wd-excl"] == {"text-vocab": True, "siglip": {"pooling-query": True}}

    # CLIP + InfoNCE + class-bal: the 1D path reads none of the BCE-only machinery
    (tmp_path / "s2").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s2")
    cfg = _FakeCoordCfg()
    cfg.model["arch"] = {"model-type": "clip-vitb16", "clip": {"non-causal": True}, "siglip": {"vis-proj-head": None}}
    cfg.opt["wd"] = 0.2
    cfg.loss = _full_loss_cfg(crit="xnce")
    cfg.loss["wting"]["cls-imb"] = {"inv-freq-gamma": 0.0, "class-bal-beta": 0.9999, "norm": False}
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s2" / "config.json").read_text())
    assert "siglip" not in config["model"]["arch"] and "siglip" not in config["model"]["dropout"]
    assert config["model"]["arch"]["clip"] == {"non-causal": True}
    assert config["loss"]["loss1"]["xnce"] == {"tsm": {"type": "linear", "sm-scale": "pinned"}}  # xnce + mp: block live
    wting = config["loss"]["wting"]
    assert "bce" not in wting and "bce" not in config["loss"]  # BCE-only
    assert wting["cls-imb"] == {"class-bal-beta": 0.9999, "norm": False}  # inv-freq off (gamma 0.0)
    assert "bce" not in config["loss"]["logits"]["scalars"]  # InfoNCE carries no logit bias, whichever the family
    assert config["opt"]["wd-excl"] == {"text-vocab": True}  # a CLIP model has no pooling query

    # bif-bce: 1D per-anchor weighting, and the BCE-family blocks stay live
    (tmp_path / "s4").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s4")
    cfg = _FakeCoordCfg()
    cfg.loss = _full_loss_cfg(crit="bif-bce")
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s4" / "config.json").read_text())
    assert "xnce" not in config["loss"]["loss1"]
    assert config["loss"]["bce"] == {"targ-mass-neut": False}  # bif-bce reads it
    assert config["loss"]["wting"]["bce"] == {"dsmr": True}  # dsmr applies to bif-bce too

    # all weight factors off -> whole wting block inert; a live blend keeps both target specs
    (tmp_path / "s3").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s3")
    cfg = _FakeCoordCfg()
    cfg.loss["wting"]["cls-imb"]["inv-freq-gamma"] = 0.0
    del cfg.loss["wting"]["focal-gamma"]  # config load prunes the key when gamma = 0.0
    cfg.loss["wting"]["bce"]["dsmr"] = False
    cfg.loss["blend"]["lambda"] = 0.3
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s3" / "config.json").read_text())
    assert "wting" not in config["loss"]
    assert config["loss"]["blend"]["lambda"] == 0.3
    assert "type" not in config["loss"]["blend"]  # no loss factor reads the target: the blend types coincide
    assert config["loss"]["loss1"] == {"targ": "mp"} and config["loss"]["loss2"] == {"targ": "phylo"}

    # lambda 1.0: the primary target spec is never read
    (tmp_path / "s5").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s5")
    cfg = _FakeCoordCfg()
    cfg.loss["blend"]["lambda"] = 1.0
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s5" / "config.json").read_text())
    assert "loss1" not in config["loss"] and config["loss"]["loss2"] == {"targ": "phylo"}

    # InfoNCE: the tsm sub-block is read for every live target, except under sp (the linear mapping is a no-op)
    (tmp_path / "s6").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s6")
    cfg = _FakeCoordCfg()
    cfg.loss = _full_loss_cfg(crit="xnce", lambda_=0.3)
    cfg.loss["loss1"] = _targ_cfg("sp")
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s6" / "config.json").read_text())
    assert config["loss"]["loss1"] == {"targ": "sp"}
    assert config["loss"]["loss2"]["xnce"] == {"tsm": {"type": "linear", "sm-scale": "pinned"}}
    assert config["loss"]["blend"]["type"] == "targ"  # a live blend under focal: the blend types differ
    assert "shared" not in config["loss"]["logits"]["scalars"]  # a target blend is one loss on one set of logits
    assert config["loss"]["xnce"] == {"block-res": None}

    # unitless: its rescale cancels cls-imb.norm's per-batch normalizer, and makes a blend's type matter
    (tmp_path / "s7").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s7")
    cfg = _FakeCoordCfg()
    cfg.loss = _full_loss_cfg(lambda_=0.3)
    cfg.loss["unitless"], cfg.loss["blend"]["type"] = True, "loss"
    del cfg.loss["wting"]["focal-gamma"]
    cfg.loss["wting"]["bce"]["dsmr"] = False
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s7" / "config.json").read_text())
    assert (config["loss"]["blend"]["type"], config["loss"]["unitless"]) == ("loss", True)
    assert config["loss"]["logits"]["scalars"]["shared"] is True  # a live loss blend: its terms could run on separate scalars
    assert config["loss"]["wting"]["cls-imb"] == {"inv-freq-gamma": 0.5}

    # block-res is a target-dependent factor too (each term's residual is its own target's), so a
    # loss blend under it keeps blend.type -- which that configuration REQUIRES, making a pruned one a
    # recorded config the trial could not be rebuilt from (utils.config.targ_dependent_loss)
    (tmp_path / "s8").mkdir()
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "s8")
    cfg = _FakeCoordCfg()
    cfg.loss = _full_loss_cfg(crit="xnce", lambda_=0.3)
    cfg.loss["blend"]["type"] = "loss"
    cfg.loss["xnce"]["block-res"] = "alpha-res"
    cfg.loss["loss1"], cfg.loss["loss2"] = _targ_cfg("mp"), _targ_cfg("sp")
    del cfg.loss["wting"]["focal-gamma"]
    cfg.loss["wting"]["cls-imb"]["inv-freq-gamma"] = 0.0
    ArtifactManager.save_metadata_coord(cfg)
    config = json.loads((tmp_path / "s8" / "config.json").read_text())
    assert config["loss"]["blend"]["type"] == "loss"
    assert config["loss"]["xnce"] == {"block-res": "alpha-res"}


def _set_gpus(monkeypatch, gpu: str, n_gpus: int) -> None:
    """The GPUs of the session a trial process runs in from here on (utils.hardware.get_gpus): `n_gpus` of type
    `gpu` -- stand-ins, so the tests of what goes on record run without a GPU too."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: gpu)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: n_gpus)


def test_update_campaign_time_stamps_phase_study_and_campaign_last_seen(tmp_path, monkeypatch) -> None:
    # every checkpoint write moves the phase's accumulated duration on and re-stamps datetime_last_seen
    # on the phase's metadata, the study's and the campaign's, leaving the recorded starts alone
    dpath_phase = tmp_path / "cmp" / "_study" / "study" / "_phase" / "screen"
    dpath_phase.mkdir(parents=True)
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setenv(ENV_SESSION, "me")
    _set_gpus(monkeypatch, "gpu-a", 1)
    save_pickle({"last_updated": {"me": time.time() - 3661.0}, "elapsed": 0.0}, dpath_phase / "time.pkl")
    stale = {"datetime_start": "2020-01-01 00:00:00 CT", "datetime_last_seen": "2020-01-01 00:00:00 CT", "gpus": [["gpu-a", 1]]}
    (dpath_phase / "phase_metadata.json").write_text(json.dumps({**stale, "duration": "0-00:00:00"}))
    (tmp_path / "cmp" / "_study" / "study" / "study_metadata.json").write_text(json.dumps({**stale, "runner": "campaign_runner"}))
    (tmp_path / "cmp" / "camp_metadata.json").write_text(json.dumps(stale))

    ArtifactManager.update_campaign_time()

    meta_phase = json.loads((dpath_phase / "phase_metadata.json").read_text())
    meta_study = json.loads((tmp_path / "cmp" / "_study" / "study" / "study_metadata.json").read_text())
    meta_camp = json.loads((tmp_path / "cmp" / "camp_metadata.json").read_text())
    assert meta_phase["duration"].startswith("0-01:01:")
    assert meta_phase["datetime_start"] == meta_study["datetime_start"] == meta_camp["datetime_start"] == "2020-01-01 00:00:00 CT"
    assert (meta_phase["datetime_last_seen"] == meta_study["datetime_last_seen"] == meta_camp["datetime_last_seen"]
            != "2020-01-01 00:00:00 CT")
    assert meta_study["runner"] == "campaign_runner"  # the rest of the file is left as it was

def test_update_campaign_time_adds_the_time_since_its_own_sessions_last_stamp(tmp_path, monkeypatch) -> None:
    # every session working on a phase has its own clock on it (time.pkl's last_updated, by the session's id): a
    # checkpoint stamp adds the time since ITS session's last to the phase's elapsed time, and moves that clock
    # alone -- so sessions on the phase side by side each count in full, whichever of them stamps when
    dpath_phase = tmp_path / "cmp" / "_study" / "study" / "_phase" / "screen"
    dpath_phase.mkdir(parents=True)
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    _set_gpus(monkeypatch, "gpu-a", 1)
    stamps = {"datetime_start": "2020-01-01 00:00:00 CT", "datetime_last_seen": "2020-01-01 00:00:00 CT", "gpus": [["gpu-a", 1]]}
    save_json({**stamps, "duration": "0-00:00:00"}, dpath_phase / "phase_metadata.json")
    save_json(stamps, tmp_path / "cmp" / "_study" / "study" / "study_metadata.json")
    save_json(stamps, tmp_path / "cmp" / "camp_metadata.json")
    now = time.time()
    save_pickle({"last_updated": {"a": now - 100.0, "b": now - 3_000.0}, "elapsed": 10.0}, dpath_phase / "time.pkl")

    monkeypatch.setenv(ENV_SESSION, "a")
    ArtifactManager.update_campaign_time()
    clock = load_pickle(dpath_phase / "time.pkl")
    assert 110.0 <= clock["elapsed"] < 120.0  # 10 + a's 100 s
    assert clock["last_updated"]["a"] >= now and clock["last_updated"]["b"] == now - 3_000.0  # b's clock is b's

    monkeypatch.setenv(ENV_SESSION, "b")
    ArtifactManager.update_campaign_time()
    clock = load_pickle(dpath_phase / "time.pkl")
    assert 3_110.0 <= clock["elapsed"] < 3_120.0  # ...+ b's 3,000 s, all of it: a's stamp took nothing off it
    assert json.loads((dpath_phase / "phase_metadata.json").read_text())["duration"].startswith("0-00:51:5")


def test_update_eval_appends_none_leaves_for_a_partition_without_a_loss_chunk(tmp_path) -> None:
    # a partition with fewer examples than one loss chunk (the global batch) reads None in loss_raw and sim_targ at
    # every eval (EvaluationPipeline.loss_metrics); update_eval must append the bare None as a placeholder (not
    # crash on it) so the eval curves stay index-aligned, while a partition with chunks nests its stats' series
    data = TrialData(tmp_path)
    stats = lambda mean: {"sim_mean": mean, "sim_hist": [0.5, 0.5], "sim_margin": [0.1]}
    data.eval_metrics = {"scores": {"comp": {"map": {"global": 0.5}}}, "loss_raw": {"id": 0.7, "ood": None},
                         "sim_targ": {"id": stats(0.09), "ood": None, "comb": stats(0.09)}}
    data.update_eval(0)
    data.eval_metrics = {"scores": {"comp": {"map": {"global": 0.6}}}, "loss_raw": {"id": 0.6, "ood": None},
                         "sim_targ": {"id": stats(0.11), "ood": None, "comb": stats(0.11)}}
    data.update_eval(1000)

    assert data.data_eval["n_examps_seen"] == [0, 1000]
    assert data.data_eval["loss_raw"] == {"id": [0.7, 0.6], "ood": [None, None]}
    assert data.data_eval["sim_targ"]["id"] == {"sim_mean": [0.09, 0.11], "sim_hist": [[0.5, 0.5]] * 2, "sim_margin": [[0.1]] * 2}
    assert data.data_eval["sim_targ"]["ood"] == [None, None]


def _cfg_eval_regimes(**toggles):
    """A stub config carrying just reporting.eval -- what load_base_eval_cache reads off it."""
    eval_cfg = {"native-macro": False, "joint": False, "joint-macro": False, **toggles}
    return SimpleNamespace(reporting={"eval": eval_cfg})


def test_load_base_eval_cache_misses_when_entry_lacks_needed_pieces(tmp_path, monkeypatch) -> None:
    # entries carry only what the caching trial computed -- a trial must read an entry missing a
    # piece it needs (a viz trial: projections and embs) as a miss (recompute + upgrade the
    # entry) rather than hit the missing piece downstream in _write_base_eval; leaner trials
    # still reuse the entry
    fpath = tmp_path / "combo.pkl"
    cfg = _cfg_eval_regimes()
    monkeypatch.setattr(ArtifactManager, "base_eval_cache_fpath", lambda cfg: fpath)
    entry = {"metrics": {"scores": {"native": {"comp": {"map": {"global": 0.50}}}}}, "projections": None, "embs": None}

    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=False, require_embs=False) is None  # no file for this combo

    save_pickle(entry, fpath)
    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=True, require_embs=False) is None  # metrics-only entry, viz trial
    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=False, require_embs=False) == entry

    entry_viz = {**entry, "projections": {"pca_id": [0.0]}}
    save_pickle(entry_viz, fpath)
    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=True, require_embs=False) == entry_viz
    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=True, require_embs=True) is None  # no embs

    entry_embs = {**entry_viz, "embs": {"embs_id": [0.0]}}
    save_pickle(entry_embs, fpath)
    assert ArtifactManager.load_base_eval_cache(cfg, require_projections=True, require_embs=True) == entry_embs


def test_load_base_eval_cache_misses_when_entry_lacks_an_eval_regime_in_play(tmp_path, monkeypatch) -> None:
    # an entry written by a study with fewer eval regimes in play carries only those regimes' scores;
    # a study needing more must recompute rather than KeyError on the missing regime downstream, while
    # the leaner study still reuses the richer entry
    fpath = tmp_path / "combo.pkl"
    monkeypatch.setattr(ArtifactManager, "base_eval_cache_fpath", lambda cfg: fpath)
    scores = {"native": {"comp": {"map": {"global": 0.50}}}, "joint-macro": {"comp": {"map": {"global": 0.40}}}}
    entry = {"metrics": {"scores": scores}, "projections": None, "embs": None}
    save_pickle(entry, fpath)

    cfg_lean = _cfg_eval_regimes(joint_macro=True)
    cfg_rich = _cfg_eval_regimes(joint_macro=True, joint=True)

    assert ArtifactManager.load_base_eval_cache(cfg_lean, require_projections=False, require_embs=False) == entry
    assert ArtifactManager.load_base_eval_cache(cfg_rich, require_projections=False, require_embs=False) is None


def test_save_base_eval_cache_writes_per_combo_file(tmp_path, monkeypatch) -> None:
    # each save ingests the npz files compute_projections wrote into this trial's eval/all/0/viz/cache/
    # (absent for non-viz trials -> None) and writes its combo's entry to that combo's own file,
    # leaving other combos' files untouched
    dpath_cache = tmp_path / "base_eval_cache"
    monkeypatch.setattr(ArtifactManager, "base_eval_cache_fpath", lambda cfg: dpath_cache / "combo.pkl")
    monkeypatch.setattr(ArtifactManager, "dpath_trial", tmp_path / "trial")
    dpath_base = tmp_path / "trial" / "eval" / "all" / "0" / "viz" / "cache"
    dpath_base.mkdir(parents=True)
    np.savez(dpath_base / "projections.npz", pca_id=np.arange(3))
    eval_metrics = {"scores": {"comp": {"map": {"global": 0.5}}}, "loss_raw": {"id": 0.7, "ood": None},
                    "sim_targ": {"id": {"sim_mean": 0.1}, "ood": None, "comb": {"sim_mean": 0.1}},
                    "emb": {"id": {"img": {"energy": [0.5], "var": [0.1]}}, "comb": {"img": {"energy": [0.5], "var": [0.1]}}, "dim": 3}}
    loss_inputs = {"id": {"embs_img": torch.zeros(2, 3), "embs_txt": torch.ones(2, 3), "embs_txt_class": torch.ones(2, 3),
                          "class_encs": torch.tensor([0, 1]),
                          "targ_data": [{"cid": "a"}, {"cid": "b"}]}}

    ArtifactManager.save_base_eval_cache(None, eval_metrics, loss_inputs)

    entry = load_pickle(dpath_cache / "combo.pkl")
    assert entry["metrics"] == {"scores": {"comp": {"map": {"global": 0.5}}}}  # loss_raw / sim_targ / emb stripped
    assert list(entry["loss_inputs"]) == ["id"] and entry["loss_inputs"]["id"]["targ_data"] == [{"cid": "a"}, {"cid": "b"}]
    assert torch.equal(entry["loss_inputs"]["id"]["embs_txt"], torch.ones(2, 3))  # the loss inputs, as given
    assert list(entry["projections"]) == ["pca_id"]
    assert entry["embs"] is None

    monkeypatch.setattr(ArtifactManager, "base_eval_cache_fpath", lambda cfg: dpath_cache / "combo2.pkl")
    monkeypatch.setattr(ArtifactManager, "dpath_trial", tmp_path / "trial2")  # no base npzs -> non-viz trial

    ArtifactManager.save_base_eval_cache(None, eval_metrics, loss_inputs)

    assert sorted(p.name for p in dpath_cache.iterdir()) == ["combo.pkl", "combo2.pkl"]
    assert load_pickle(dpath_cache / "combo2.pkl")["projections"] is None


def test_copy_viz_takes_an_evals_stills_and_leaves_its_cache(tmp_path) -> None:
    # an eval's viz/ holds its stills, one dir per panel group, beside cache/: the stills are mirrored, the cache is
    # not, and the copy before them goes first -- so an eval whose stills are not drawn yet (its cache alone on
    # disk) leaves the dest with no viz/ at all
    dpath_drawn, dpath_undrawn, dpath_dest = tmp_path / "1", tmp_path / "2", tmp_path / "sel"
    for dpath_eval, subs in ((dpath_drawn, ("6panel/joint.png", "2panel/pca/id.png", "cache/embs.npz")),
                             (dpath_undrawn, ("cache/embs.npz",))):
        for sub in subs:
            (dpath_eval / "viz" / sub).parent.mkdir(parents=True, exist_ok=True)
            (dpath_eval / "viz" / sub).write_text(sub)

    copy_viz(dpath_drawn, dpath_dest)
    assert sorted(str(f.relative_to(dpath_dest)) for f in dpath_dest.rglob("*.png")) == ["viz/2panel/pca/id.png", "viz/6panel/joint.png"]
    assert not (dpath_dest / "viz" / "cache").exists()

    copy_viz(dpath_undrawn, dpath_dest)
    assert not (dpath_dest / "viz").exists()


def test_base_eval_key_normalizes_family_inert_components() -> None:
    # non-causal is CLIP-only, vis-proj-head is SigLIP-only, and seed only enters through the random
    # init of a linear/mlp vis-proj-head -- inert components read as None so equivalent configs
    # share one cache entry
    def cfg(model_type, non_causal=False, vis_proj_head=None, img_norm="base", train_pt="train"):
        return SimpleNamespace(
            model={"arch": {"model-type": model_type, "clip": {"non-causal": non_causal}, "siglip": {"vis-proj-head": vis_proj_head}}},
            dataset="cub", split={"split": "dev", "train-pt": train_pt},
            general={"img-norm": img_norm, "text-template": {"train": "train", "eval": "sci"}}, seed=42,
        )

    assert ArtifactManager.base_eval_key(cfg("siglip-vitb16")) == \
        ("siglip-vitb16", "cub", "dev", "base", None, "sci", None, None)  # headless: seed shared
    assert ArtifactManager.base_eval_key(cfg("siglip-vitb16", vis_proj_head="mlp")) == \
        ("siglip-vitb16", "cub", "dev", "base", None, "sci", "mlp", 42)  # random head: seed kept
    assert ArtifactManager.base_eval_key(cfg("clip-vitb16", non_causal=True)) == \
        ("clip-vitb16", "cub", "dev", "base", True, "sci", None, None)
    # non-causal true vs false are two separate cached readings
    assert ArtifactManager.base_eval_key(cfg("clip-vitb16", non_causal=True)) != \
        ArtifactManager.base_eval_key(cfg("clip-vitb16", non_causal=False))
    # dataset-wise normalization stats are the trained-on partition's: one reading per partition, and under
    # the base model's own stats the partition does not enter
    assert ArtifactManager.base_eval_key(cfg("clip-vitb16", img_norm="dataset")) == \
        ("clip-vitb16", "cub", "dev", "dataset-train", False, "sci", None, None)
    assert ArtifactManager.base_eval_key(cfg("clip-vitb16", img_norm="dataset", train_pt="trainval")) == \
        ("clip-vitb16", "cub", "dev", "dataset-trainval", False, "sci", None, None)
    assert ArtifactManager.base_eval_key(cfg("clip-vitb16", train_pt="trainval")) == \
        ArtifactManager.base_eval_key(cfg("clip-vitb16"))
    # the combo key serializes to the flat per-combo cache filename
    fpath = ArtifactManager.base_eval_cache_fpath(cfg("siglip-vitb16", vis_proj_head="mlp"))
    assert fpath.parent.name == "base_eval_cache"
    assert fpath.name == "siglip-vitb16__cub__dev__base__None__sci__mlp__42.pkl"


def test_format_and_merge_mem_running_max() -> None:
    # bytes -> 'used/total GB' (GiB), and merge keeps the higher-used reading per key -- a running
    # max across snapshots; None (no reading yet) is always superseded
    snap = format_mem({"ram": (4.2 * 2**30, 128 * 2**30), "vram": (37.5 * 2**30, 79.3 * 2**30)})
    assert snap == {"ram": "4.2/128.0 GB", "vram": "37.5/79.3 GB"}

    assert merge_mem({"ram": None, "vram": None}, snap) == snap

    later = {"ram": "6.0/128.0 GB", "vram": "12.0/79.3 GB"}
    assert merge_mem(snap, later) == {"ram": "6.0/128.0 GB", "vram": "37.5/79.3 GB"}


def _fake_pipe(loss_crit, requires_grad, sep=False):
    """A stand-in TrainPipeline carrying just what _tracked_logit_scalars reads: the loss config and an
    unwrapped model whose logit scalars have the given requires_grad flags -- under `sep` a live loss blend
    on separate logit scalars, the model then carrying the second pair (same flags)."""
    attrs = {attr: SimpleNamespace(requires_grad=requires_grad[attr]) for attr in ("logit_scale", "logit_bias")}
    if sep:
        attrs.update({f"{attr}2": scalar for attr, scalar in attrs.items()})
    loss = {"crit": loss_crit, "blend": {"lambda": 0.3 if sep else 0.0, "type": "loss"}, "logits": {"scalars": {"shared": not sep}}}
    return SimpleNamespace(cfg=SimpleNamespace(loss=loss), modelw=SimpleNamespace(_unwrapped_model=SimpleNamespace(**attrs)))


def test_tracked_logit_scalars_keep_a_frozen_scale_and_skip_a_frozen_or_inert_bias() -> None:
    # the bias gets a learning-curve series only when it's learnable AND meaningful: it is
    # BCE-family-only (inert under InfoNCE). The scale parameter feeds three series: scale (alpha),
    # logit_scale (the parameter itself, log alpha) and logit_scale_grad (that parameter's signed .grad)
    all_learnable = {"logit_scale": True, "logit_bias": True}
    tracked = TrainPipeline._tracked_logit_scalars

    assert tracked(_fake_pipe("bce", all_learnable)) == {"scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale", "bias": "logit_bias"}
    assert tracked(_fake_pipe("bif-bce", all_learnable)) == {"scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale", "bias": "logit_bias"}
    assert tracked(_fake_pipe("xnce", all_learnable)) == {"scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale"}

    # a frozen scale keeps its two value series -- a flat line, but the alpha its figures' bound lines and
    # gradient decomposition read against -- and drops only the .grad one (a frozen parameter has none, which
    # is also how the figures tell it is frozen); a frozen bias is dropped outright
    frozen_scale = {"scale": "logit_scale", "logit_scale": "logit_scale"}
    assert tracked(_fake_pipe("bce", {"logit_scale": False, "logit_bias": True})) == {**frozen_scale, "bias": "logit_bias"}
    assert tracked(_fake_pipe("xnce", {"logit_scale": False, "logit_bias": True})) == frozen_scale
    assert tracked(_fake_pipe("bce", {"logit_scale": True, "logit_bias": False})) == {
        "scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale"}

    # separate logit scalars: loss2's term's pair gets its own series, under the same rules
    assert tracked(_fake_pipe("bce", all_learnable, sep=True)) == {
        "scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale", "bias": "logit_bias",
        "scale2": "logit_scale2", "logit_scale2": "logit_scale2", "logit_scale2_grad": "logit_scale2", "bias2": "logit_bias2"}
    assert tracked(_fake_pipe("xnce", all_learnable, sep=True)) == {
        "scale": "logit_scale", "logit_scale": "logit_scale", "logit_scale_grad": "logit_scale",
        "scale2": "logit_scale2", "logit_scale2": "logit_scale2", "logit_scale2_grad": "logit_scale2"}
    assert tracked(_fake_pipe("bce", {"logit_scale": False, "logit_bias": True}, sep=True)) == {
        **frozen_scale, "bias": "logit_bias", "scale2": "logit_scale2", "logit_scale2": "logit_scale2", "bias2": "logit_bias2"}


def test_logit_scalar_values_cap_the_scale_under_the_clamp() -> None:
    # the scale series carries the alpha the logits carry, exp(logit_scale) held at 100 by
    # loss.logits.scalars.scale.clamp (compute_logits' cap) once the raw parameter sits above ln(100); the
    # logit_scale series the parameter as the model holds it (log alpha: no exp, no clamp), the
    # bias series the raw bias
    model = SimpleNamespace(logit_scale=torch.tensor(140.0).log(), logit_bias=torch.tensor(-0.5))
    pipe = SimpleNamespace(
        cfg=SimpleNamespace(loss={"logits": {"scalars": {"scale": {"clamp": True}}}}),
        modelw=SimpleNamespace(_unwrapped_model=model),
        _logit_scalars_tracked={"scale": "logit_scale", "logit_scale": "logit_scale", "bias": "logit_bias"},
    )
    values = TrainPipeline._logit_scalar_values(pipe)
    assert values == pytest.approx({"scale": 100.0, "logit_scale": torch.tensor(140.0).log().item(), "bias": -0.5}, rel=1e-5)
    # the second pair's scale (separate logit scalars) reads the same way: alpha, under the same cap
    model.logit_scale2 = torch.tensor(50.0).log()
    pipe._logit_scalars_tracked = {"scale2": "logit_scale2"}
    assert TrainPipeline._logit_scalar_values(pipe) == pytest.approx({"scale2": 50.0}, rel=1e-5)
    pipe._logit_scalars_tracked = {"scale": "logit_scale", "bias": "logit_bias"}
    pipe.cfg.loss["logits"]["scalars"]["scale"]["clamp"] = False  # unbounded: the raw scale, wherever it sits
    assert TrainPipeline._logit_scalar_values(pipe)["scale"] == pytest.approx(140.0, rel=1e-5)


def test_logit_scalar_values_read_the_scale_parameters_own_signed_grad() -> None:
    # the *_grad series is model.logit_scale.grad itself -- signed, untouched by the clamp / exp the value
    # series go through, and per parameter under separate logit scalars. It is THE measurement of what the
    # scale received: the train loop reads it after the batch's backward and before the optimizer step, and
    # the dlogscale_* strips (an analytical decomposition off the blended target distribution) cannot stand
    # in for it -- they carry neither a term's blend coefficient nor loss.unitless' 1 / L
    scale, scale2 = torch.nn.Parameter(torch.tensor(140.0).log()), torch.nn.Parameter(torch.tensor(2.0))
    (-3.0 * scale + 0.25 * scale2).backward()  # a loss pulling the two scales opposite ways
    pipe = SimpleNamespace(
        cfg=SimpleNamespace(loss={"logits": {"scalars": {"scale": {"clamp": True}}}}),  # a held clamp must not touch a grad
        modelw=SimpleNamespace(_unwrapped_model=SimpleNamespace(logit_scale=scale, logit_scale2=scale2)),
        _logit_scalars_tracked={"scale": "logit_scale", "logit_scale_grad": "logit_scale", "logit_scale2_grad": "logit_scale2"},
    )
    values = TrainPipeline._logit_scalar_values(pipe)
    assert values == pytest.approx({"scale": 100.0, "logit_scale_grad": -3.0, "logit_scale2_grad": 0.25})


def test_pass_epoch_span_shares_the_straddled_epoch_between_passes() -> None:
    # chain_floor 16_000, batch_size 512, train set 5_549, n_epochs 5 -> chain_perms 3, so a pass is
    # 3 x 5_549 = 16_647 nominal, batch-aligned down to 16_384 (32 batches); the 263-example tail of
    # permutation 3 carries into pass 2. Pass 1 therefore covers epochs 1-3 (ending 263 examples shy
    # of epoch 3's end) and pass 2 picks epoch 3 back up and runs to 5 -- the boundary epoch counted
    # in BOTH passes, not skipped.
    cfg = SimpleNamespace(examps_per_pass=16_384, examps_per_epoch=5_549, example_volume=27_745)

    assert pass_epoch_span(cfg, 1) == (1, 3)
    assert pass_epoch_span(cfg, 2) == (3, 5)


def test_pass_epoch_span_without_chaining_is_one_epoch_per_pass() -> None:
    # no chain-shuffle: an epoch IS a batch-truncated pass, so every pass spans exactly its own epoch
    cfg = SimpleNamespace(examps_per_pass=5_536, examps_per_epoch=5_536, example_volume=27_680)

    assert [pass_epoch_span(cfg, p) for p in range(1, 6)] == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]


def test_record_train_batch_curves_the_targ_hist_and_drops_the_targ_point_stats() -> None:
    # of the targ stats the curve series keep only the histogram (the Q Hist. strip) -- whatever the target,
    # a lone sp / mp one's 0/1 indicator included; the point stats are sim_targ.log's alone. The sim stats
    # and histogram (the S Stats / S Hist. panels) pass through untouched
    recorded = {}
    pipe = _record_pipe(recorded, block_stats=None)
    batch_stats = {"sim_min": -0.2, "sim_hist": [0.5, 0.5], "targ_min": 0.0, "targ_mean": 0.1, "targ_hist": [0.9, 0.1]}
    TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, batch_stats, None, {})
    assert recorded["batch_stats"] == {"sim_min": -0.2, "sim_hist": [0.5, 0.5], "targ_hist": [0.9, 0.1]}
    assert pipe._block_tally == {"batches": 0, "batches_skipped": 0, "coverage": {}}  # no blocking: nothing tallied


def _record_pipe(recorded, block_stats, var_penalty=None, decorr_penalty=None):
    # a pipeline stub for _record_train_batch: the criterion's block-res record and the tally it feeds, and the
    # wrapper's variance- and decorrelation-penalty readings
    return SimpleNamespace(
        n_examps_seen=64, data=SimpleNamespace(update_train_batch=lambda n_examps_seen, **series: recorded.update(series)),
        modelw=SimpleNamespace(crit=SimpleNamespace(block_stats=block_stats), var_penalty=var_penalty,
                               decorr_penalty=decorr_penalty),
        _block_tally={"batches": 0, "batches_skipped": 0, "coverage": {}},
    )


def test_record_train_batch_curves_the_variance_penalty_only_while_it_is_on(tmp_path) -> None:
    # the wrapper's reading of the batch's variance penalty (VLMWrapper.var_penalty, its unweighted [image, text] values:
    # None while loss.vicreg.var is off) reaches its own curve series, a pair per batch beside the loss' point -- and none
    # while off, the series then staying empty, which is what leaves optim.png without the panel
    pipe = _record_pipe({}, block_stats=None)
    pipe.data = TrialData(tmp_path)
    TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, None, None, {})
    assert pipe.data.data_epoch["var_penalty"] == []
    assert pipe.data.data_epoch["loss_train"] == [0.5]

    pipe = _record_pipe({}, block_stats=None, var_penalty=torch.tensor([0.25, 0.5]))
    pipe.data = TrialData(tmp_path)
    for _ in range(2):
        TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, None, None, {})
    assert pipe.data.data_epoch["var_penalty"] == [[0.25, 0.5], [0.25, 0.5]]
    assert pipe.data.data_epoch["loss_train"] == [0.5, 0.5]


def test_record_train_batch_curves_the_decorrelation_penalty_only_while_it_is_on(tmp_path) -> None:
    # the wrapper's reading of the batch's decorrelation penalty (VLMWrapper.decorr_penalty, unweighted: its
    # [image, text] values and the isotropic reference; None while loss.vicreg.decorr is off) reaches its own curve
    # series, a triple per batch -- and none while off, which is what leaves optim.png without the panel
    pipe = _record_pipe({}, block_stats=None, var_penalty=torch.tensor([0.25, 0.5]))
    pipe.data = TrialData(tmp_path)
    TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, None, None, {})
    assert pipe.data.data_epoch["decorr_penalty"] == []

    pipe = _record_pipe({}, block_stats=None, var_penalty=torch.tensor([0.25, 0.5]),
                        decorr_penalty=torch.tensor([1.5, 0.75, 0.5]))
    pipe.data = TrialData(tmp_path)
    for _ in range(2):
        TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, None, None, {})
    assert pipe.data.data_epoch["decorr_penalty"] == [[1.5, 0.75, 0.5], [1.5, 0.75, 0.5]]
    assert pipe.data.data_epoch["var_penalty"] == [[0.25, 0.5], [0.25, 0.5]]


def test_record_train_batch_records_the_block_res_record_without_the_diagnostics(capsys) -> None:
    # loss.xnce.block-res' per-batch record (utils.loss.InfoNCECriterion.block_stats) reaches the curve
    # series whether or not sim-targ-stats put a batch_stats dict on the batch, and its coverage is tallied for
    # the checkpoint line (_print_block_coverage), which resets the tally
    recorded = {}
    block = {"dlogscale_correction": 0.25, "block_coverage": [[0.5, 0.25, 0.25], [1.0, 0.0, 0.0]]}
    pipe = _record_pipe(recorded, block_stats=block)
    TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, None, None, {})
    assert recorded["batch_stats"] == block  # no diagnostics dict: the record alone
    TrainPipeline._record_train_batch(pipe, 1e-4, 0.5, 0.6, None, None, {"sim_min": -0.2, "targ_min": 0.0}, None, {})
    assert recorded["batch_stats"] == {"sim_min": -0.2, **block}  # merged into the diagnostics' dict
    assert pipe._block_tally == {"batches": 2, "batches_skipped": 2, "coverage": {0: [1.0, 0.5, 0.5], 1: [2.0, 0.0, 0.0]}}

    TrainPipeline._print_block_coverage(pipe, "3/10")
    line = capsys.readouterr().out
    assert line.startswith("[3/10] block-res coverage over 2 batches, 2 with skipped rows -- ")
    assert "term 0: applied 50.0%, feasible 25.0%, skipped 25.0%; term 1: applied 100.0%, feasible 0.0%, skipped 0.0%" in line
    assert pipe._block_tally == {"batches": 0, "batches_skipped": 0, "coverage": {}}
    TrainPipeline._print_block_coverage(pipe, "4/10")
    assert capsys.readouterr().out == ""  # nothing tallied, nothing printed


def test_examps_stop_is_the_selected_checkpoint_threshold() -> None:
    # the trainval phase stops at chkpt_stop's threshold; null (every other phase) and the last index run to
    # example_volume itself, which covers the skipped last mid-train threshold the way the final eval does
    cfg = SimpleNamespace(example_volume=1_000, general={"n-chkpts": 10}, chkpt_interval=100, chkpt_stop=None)
    assert examps_stop(cfg) == 1_000
    cfg.chkpt_stop = 3
    assert examps_stop(cfg) == 300
    cfg.chkpt_stop = 10
    assert examps_stop(cfg) == 1_000


def test_kill_chkpt_rounds_the_threshold_up_to_the_nearest_eval() -> None:
    # kill-thresh is a fraction of the run; the kill check runs at the train-time eval nearest it,
    # rounded up (ceil(kill-thresh * n_chkpts)); null turns it off
    cfg = SimpleNamespace(general={"n-chkpts": 10}, operational={"kill-thresh": None})
    assert kill_chkpt(cfg) is None
    cfg.operational["kill-thresh"] = 0.05
    assert kill_chkpt(cfg) == 1
    cfg.operational["kill-thresh"] = 0.25
    assert kill_chkpt(cfg) == 3
    cfg.operational["kill-thresh"] = 0.3
    assert kill_chkpt(cfg) == 3
    cfg.operational["kill-thresh"] = 0.7  # 0.7 * 10 is 7.000000000000001 in floats: still eval 7, not 8
    assert kill_chkpt(cfg) == 7


def test_deliver_base_model_fills_the_trial_dir_with_untrained_weights(tmp_path, monkeypatch) -> None:
    # chkpt_stop 0: the pick's base eval won refine selection, so the trainval trial saves the pretrained
    # model untrained and runs no training -- the trial dir is still filled out like a completed one, its
    # training telemetry empty (no batch recorded), which the runner then marks complete
    dpath_trial = tmp_path / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    monkeypatch.setattr(ArtifactManager, "dpath_trial", dpath_trial)
    monkeypatch.setattr(ArtifactManager, "fpath_metadata_trial", dpath_trial / "trial_metadata.json")
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path / "_arm" / "sp" / "_coord" / "base")
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")
    monkeypatch.setattr(ArtifactManager, "split", "main7")
    model = torch.nn.Linear(2, 1)
    cfg = SimpleNamespace(
        general={"n-epochs": 5, "n-chkpts": 3},
        examps_per_epoch=1_000,
        reporting={"eval": {"native-macro": False, "joint": False, "joint-macro": False},
                   "learning-curves": {"hpsm": {"kappas": [0.0], "multimodal": False}}},
    )

    _deliver_base_model(cfg, SimpleNamespace(_unwrapped_model=model), {"ram": (1, 2), "vram": (3, 4)})

    state = torch.load(dpath_trial / "model.pt", weights_only=True)
    assert torch.equal(state["weight"], model.weight.detach())  # the untrained weights, as built
    metadata = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert metadata["base_selected"] is True and metadata["killed"] is False
    assert metadata["complete"] is False  # the runner flips it once the subprocess exits cleanly
    assert metadata["progress"] == {"epoch": 0, "n_epochs": 5, "n_examps_seen": 0}
    assert all(not series for series in load_pickle(dpath_trial / "data_trial.pkl")["epoch"].values())
    # the optim figure is rendered blank off that empty data (its loss and LR panels always draw); the rest record no series, so -- as
    # for any trial not recording them -- they get no figure
    assert [p.name for p in (dpath_trial / "learning_curves").iterdir()] == ["optim.png"]


def test_save_model_writes_unwrapped_state_dict(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ArtifactManager, "dpath_trial", tmp_path)
    model = torch.nn.Linear(2, 1)

    ArtifactManager.save_model(SimpleNamespace(_unwrapped_model=model))

    state = torch.load(tmp_path / "model.pt")
    assert set(state) == {"weight", "bias"}
    assert torch.equal(state["weight"], model.weight.detach())


def test_rng_untouched_puts_every_generator_back() -> None:
    # what an eval draws depends on things the training run must not -- a base eval computed here draws where one
    # loaded from the cache doesn't: run under _rng_untouched, whatever a block drew, the stream after it is the
    # one it would have been without the block
    def draws():
        on_gpu = [torch.rand(3, device=f"cuda:{i}").cpu() for i in range(torch.cuda.device_count())]
        return torch.rand(3), on_gpu, np.random.rand(3), random.random()

    def seed():
        torch.manual_seed(7)
        torch.cuda.manual_seed_all(7)
        np.random.seed(7)
        random.seed(7)

    seed()
    expected = draws()
    seed()
    with train._rng_untouched():
        consumed = draws(), torch.randperm(50), np.random.permutation(50), random.sample(range(50), 10)
    after = draws()

    assert torch.equal(consumed[0][0], expected[0])  # the block itself drew from the seeded stream...
    assert torch.equal(after[0], expected[0]) and all(torch.equal(a, e) for a, e in zip(after[1], expected[1]))  # ...and left it there
    assert np.array_equal(after[2], expected[2]) and after[3] == expected[3]


@pytest.mark.parametrize("lr_warmup", [1_500, 4_100])  # a warmup ending one batch in; one ending on a near-full batch
def test_lr_warmup_hands_the_full_base_lrs_to_the_cosine(lr_warmup) -> None:
    # the train loop's LR sequence: each batch adds B to n_examps_seen, sets the warmup LR, and steps the cosine
    # once n_examps_seen >= lr_warmup. The batch that reaches lr_warmup must run at the full base LRs (the logit
    # scalars' group at its lr-factor), and the cosine -- whose recursive form scales its whole curve by
    # the LR it starts from -- must then follow its closed form from those bases
    B, n_steps, lr_init, factor = 1_024, 20, 1.0e-4, 10.0
    opt = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr_init},
                             {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr_init * factor}])
    n_warmup = -(-lr_warmup // B)
    t_max = n_steps - n_warmup
    pipe = SimpleNamespace(opt=opt, lr_warmup=lr_warmup, lr_init_nom=lr_init, n_examps_seen=0,
                           lr_sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max, eta_min=0.0))

    lrs = []
    for _ in range(n_steps):
        pipe.n_examps_seen += B
        lr = TrainPipeline._update_lr_warmup(pipe)
        assert lr == opt.param_groups[0]["lr"]
        lrs.append([pg["lr"] for pg in opt.param_groups])
        opt.step()
        if pipe.n_examps_seen >= lr_warmup:
            pipe.lr_sched.step()

    for k, (lr, lr_scalar) in enumerate(lrs, start=1):
        if k < n_warmup:
            frac = k * B / lr_warmup
        else:  # the crossing batch (cosine step 0) and on
            frac = (1 + math.cos(math.pi * (k - n_warmup) / t_max)) / 2
        assert lr == pytest.approx(lr_init * frac, rel=1e-9)
        assert lr_scalar == pytest.approx(lr_init * factor * frac, rel=1e-9)


# every model the trainer can be pointed at, bar the two whose config is fetched from the hub: bioclip / bioclip2
# are open_clip's ViT-B-16 / ViT-L-14, the architectures of clip-vitb16 / clip-vitl14
_LOCAL_ARCHS = {k: v for k, v in {**CLIP_MODELS, **SIGLIP_MODELS}.items() if not v[0].startswith("hf-hub:")}


def _meta_model(model_type):
    """model_type's real architecture, built on the meta device: parameter names and shapes, no weights."""
    model_name, _, quick_gelu = _LOCAL_ARCHS[model_type]
    with torch.device("meta"):
        return open_clip.create_model(model_name, pretrained=None, load_weights=False, force_quick_gelu=quick_gelu, device="meta")


def _opt_groups(model, text_vocab=True, pooling_query=True):
    """The parameter names in each of the optimizer's groups -- (decay, no_decay, scalar) -- as the trainer
    builds them over `model`, under the given opt.wd-excl toggles."""
    ddp = torch.nn.Module()
    ddp.module = model  # the trainer's parameter names carry DDP's "module." prefix
    opt = {"wd": 0.2, "wd-excl": {"text-vocab": text_vocab, "siglip": {"pooling-query": pooling_query}},
           "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    cfg = SimpleNamespace(loss={"logits": {"scalars": {"lr-factor": 10.0}}}, lr={"init": 1.0e-4, "decay-factor": None},
                          opt=opt, example_volume=10_000, general={"batch-size": 1_000})
    pipe = SimpleNamespace(cfg=cfg, modelw=SimpleNamespace(model=ddp), lr_warmup=0)

    TrainPipeline.init_opt_and_lr_sched(pipe)

    names = {id(p): n for n, p in model.named_parameters()}
    assert [pg["weight_decay"] for pg in pipe.opt.param_groups] == [0.2, 0.0, 0.0]
    groups = [{names[id(p)] for p in pg["params"]} for pg in pipe.opt.param_groups]
    assert sum(len(g) for g in groups) == len(names)  # every parameter, in exactly one group
    return groups


@pytest.mark.parametrize("model_type", _LOCAL_ARCHS)
def test_weight_decay_reaches_only_the_weight_matrices(model_type) -> None:
    # the optimizer's groups under the shipped opt.wd-excl (both toggles on): weight decay reaches the weight
    # matrices alone -- linear / conv / attention weights and CLIP's two bare projection matrices. Everything
    # else trains undecayed: every bias and norm affine param, CLIP's class embedding, the embeddings
    # (positional, vocabulary, SigLIP's pooling probe), and the logit scalars in a group of their own
    model = _meta_model(model_type)
    decay, no_decay, scalar = _opt_groups(model)

    names = {id(p): n for n, p in model.named_parameters()}
    weights = {f"{mn}.weight" for mn, m in model.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))}
    weights |= {n for n in names.values() if n.endswith("in_proj_weight")}
    weights |= {"visual.proj", "text_projection"} & set(names.values())
    assert decay == weights

    embeds = {n for n, p in model.named_parameters() if p.ndim >= 2} & no_decay
    if model_type in CLIP_MODELS:
        assert embeds == {"visual.positional_embedding", "positional_embedding", "token_embedding.weight"}
        assert "visual.class_embedding" in no_decay
    else:
        assert embeds == {"visual.trunk.pos_embed", "visual.trunk.attn_pool.latent", "text.positional_embedding", "text.token_embedding.weight"}
    assert scalar == {"logit_scale", "logit_bias"} & set(names.values())


@pytest.mark.parametrize("model_type", ["clip-vitb16", "siglip-vitb16"])
def test_wd_excl_toggles_put_their_embedding_under_weight_decay(model_type) -> None:
    # opt.wd-excl's two toggles, each switched off on its own: its embedding moves into the decay group and
    # nothing else moves (siglip.pooling-query on a CLIP model, which has no probe: nothing at all)
    model = _meta_model(model_type)
    decay, no_decay, scalar = _opt_groups(model)
    is_clip = model_type in CLIP_MODELS
    vocab = {"token_embedding.weight" if is_clip else "text.token_embedding.weight"}
    probe = set() if is_clip else {"visual.trunk.attn_pool.latent"}

    assert _opt_groups(model, text_vocab=False) == [decay | vocab, no_decay - vocab, scalar]
    assert _opt_groups(model, pooling_query=False) == [decay | probe, no_decay - probe, scalar]


# ---- checkpoint generations, resume and the requested stop (utils.chkpt / utils.stop), through the trainer's own
# ---- checkpoint path: a TrainPipeline carrying just the state that path touches, over a real trial dir

_CHKPT_CFG = dict(campaign="cmp", study="study", phase="screen", dataset="cub", arm="sp", coord="base", idx_seed=0,
                  split={"split": "main7", "train-pt": "train"}, general={"n-chkpts": 5, "n-epochs": 5}, examps_per_epoch=1_000,
                  device=torch.device("cpu"),
                  reporting={"plot-every": "chkpt", "learning-curves": {"hpsm": {"kappas": [0.0], "multimodal": False}},
                             "eval": {"native-macro": False, "joint": False, "joint-macro": False}})


@pytest.fixture
def trial(tmp_path, monkeypatch):
    """The trial dir tmp_path/cmp/_study/study/_phase/screen/.../_trial/1 (not created) under a phase, study and
    campaign whose metadata files exist -- launched in a session of 1 x gpu-a, the session the trial's processes run
    in (_set_gpus) -- with ArtifactManager's class-level state, the DDP calls of the checkpoint path and the
    plotting stubbed -- every patch undone at teardown. Returns (cfg, dpath_trial, plots): `plots` collects one
    entry per learning-curve render."""
    for name in ("dpath_phase", "dpath_coord", "dpath_trial", "fpath_metadata_trial", "dpath_eval_final",
                 "dpath_model_checkpoint", "dpath_resume", "resume_gen", "resuming", "dataset", "split", "commit"):
        monkeypatch.setattr(ArtifactManager, name, getattr(ArtifactManager, name))
    monkeypatch.setattr("utils.train.paths", {"artifacts": tmp_path})
    monkeypatch.setattr(train, "snapshot_memory", lambda device: {"ram": (1 << 30, 2 << 30), "vram": (3 << 30, 4 << 30)})
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    plots = []
    monkeypatch.setattr(train, "plot_metrics", lambda *args: plots.append(args))
    monkeypatch.setattr(train, "load_learning_curves_config_dict", lambda: {"dpi": 50})

    dpath_phase = tmp_path / "cmp" / "_study" / "study" / "_phase" / "screen"
    dpath_phase.mkdir(parents=True)
    _set_gpus(monkeypatch, "gpu-a", 1)
    stamps = {"datetime_start": "2020-01-01 00:00:00 CT", "datetime_last_seen": "2020-01-01 00:00:00 CT", "gpus": [["gpu-a", 1]]}
    save_json(stamps, tmp_path / "cmp" / "_study" / "study" / "study_metadata.json")
    save_json(stamps, tmp_path / "cmp" / "camp_metadata.json")
    save_json({**stamps, "duration": "0-00:00:00", "memory": {"ram": None, "vram": None}}, dpath_phase / "phase_metadata.json")
    monkeypatch.setenv(ENV_SESSION, "me")
    save_pickle({"last_updated": {"me": time.time()}, "elapsed": 0.0}, dpath_phase / "time.pkl")
    cfg = SimpleNamespace(**_CHKPT_CFG)
    return cfg, dpath_phase / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1", plots


def _launch(cfg):
    """A trial process's startup, as run_training runs it (resolve the trial dir, then build the pipeline over
    it), down to the state the checkpoint path touches. Returns the pipeline; a fresh start also writes the
    trial's first metadata, as train() does."""
    ArtifactManager.set_paths(cfg)
    ArtifactManager.create_trial_dirs()
    model = torch.nn.Linear(2, 1)
    pipe = object.__new__(TrainPipeline)
    pipe.cfg = cfg
    pipe.modelw = SimpleNamespace(_unwrapped_model=model)
    pipe.opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    pipe.lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pipe.opt, T_max=10)
    pipe.time_tracker = TimeTracker()
    pipe.eval_enabled = False
    pipe.eval_pipe = None
    pipe._local_rank = 0
    pipe._killed = False
    pipe._block_tally = {"batches": 0, "batches_skipped": 0, "coverage": {}}
    pipe._chkpt_gen = ArtifactManager.resume_gen
    pipe._n_batches_chkpt = None
    pipe.n_examps_seen, pipe.n_batches_seen, pipe.idx_epoch, pipe.chkpt_thresh = 0, 0, 0, 1_000
    if ArtifactManager.resuming:
        state = ArtifactManager.load_train_state()
        model.load_state_dict(state["model"])
        pipe.n_examps_seen, pipe.n_batches_seen, pipe.idx_epoch = state["n_examps_seen"], state["n_batches_seen"], state["idx_epoch"]
        pipe.data = TrialData.resume(ArtifactManager.dpath_trial, ArtifactManager.load_trial_state())
    else:
        pipe.data = TrialData(ArtifactManager.dpath_trial)
        ArtifactManager.save_metadata_trial(pipe.data, 0, pipe.time_tracker, 0, cfg.general["n-epochs"], cfg.general["n-chkpts"], 0,
                                            train.snapshot_memory(None), False, init_flag=True)
    return pipe


def _train_to(pipe, n_examps_seen):
    """Stand-in for training up to `n_examps_seen`: the counters move, one batch is recorded, the weights change."""
    pipe.n_examps_seen, pipe.n_batches_seen, pipe.idx_epoch = n_examps_seen, n_examps_seen // 100, 1
    pipe.data.update_train_batch(n_examps_seen, loss_train=1.0 / n_examps_seen)
    with torch.no_grad():
        pipe.modelw._unwrapped_model.weight.fill_(float(n_examps_seen))


def _progress(dpath_trial):
    return json.loads((dpath_trial / "trial_metadata.json").read_text())["progress"]["n_examps_seen"]


def test_a_trials_metadata_records_the_commit_of_its_last_launch(trial, monkeypatch) -> None:
    # trial_metadata.json's `commit` is the repo's HEAD as the trial's process started: on record with the trial's
    # first metadata, and moved to the commit of a launch that resumes it -- its campaign having been moved there
    # (operational.allow-commit-change) -- by that launch's first checkpoint, not before the trial has run under it
    cfg, dpath_trial, _ = trial
    commit = lambda: json.loads((dpath_trial / "trial_metadata.json").read_text())["commit"]
    monkeypatch.setattr("utils.train.commit_hash", lambda: "a" * 40)
    pipe = _launch(cfg)
    assert commit() == "a" * 40
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    assert commit() == "a" * 40

    monkeypatch.setattr("utils.train.commit_hash", lambda: "b" * 40)  # the repo has moved on
    pipe = _launch(cfg)
    assert ArtifactManager.resuming and commit() == "a" * 40
    _train_to(pipe, 2_000)
    pipe._checkpoint(header="2/5", idx_batch=19)
    assert commit() == "b" * 40


def test_a_trials_metadata_lists_the_gpus_it_has_run_on_as_do_the_levels_above_it(trial, tmp_path, monkeypatch) -> None:
    # trial_metadata.json's `gpus` is every [type, count] the trial has run on, once each, in order of first use: its
    # first launch's with its first metadata, and those of a launch that resumes it elsewhere (allow-mixed-gpus)
    # added by that launch's first checkpoint, not before the trial has run on them -- so a list of more than one is
    # a trial whose GPUs changed under it. The same checkpoint puts them on its phase's, its study's and its
    # campaign's records
    cfg, dpath_trial, _ = trial
    on_record = lambda fpath: json.loads(fpath.read_text())["gpus"]
    above = lambda: [on_record(tmp_path / "cmp" / "_study" / "study" / "_phase" / "screen" / "phase_metadata.json"),
                     on_record(tmp_path / "cmp" / "_study" / "study" / "study_metadata.json"), on_record(tmp_path / "cmp" / "camp_metadata.json")]
    pipe = _launch(cfg)
    assert on_record(dpath_trial / "trial_metadata.json") == [["gpu-a", 1]]
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    assert on_record(dpath_trial / "trial_metadata.json") == [["gpu-a", 1]] and above() == [[["gpu-a", 1]]] * 3

    _set_gpus(monkeypatch, "gpu-b", 2)  # resumed in another allocation
    pipe = _launch(cfg)
    assert ArtifactManager.resuming and on_record(dpath_trial / "trial_metadata.json") == [["gpu-a", 1]]
    _train_to(pipe, 2_000)
    pipe._checkpoint(header="2/5", idx_batch=19)
    assert on_record(dpath_trial / "trial_metadata.json") == [["gpu-a", 1], ["gpu-b", 2]] and above() == [[["gpu-a", 1], ["gpu-b", 2]]] * 3

    _set_gpus(monkeypatch, "gpu-a", 1)  # ...and back in one like the first: nothing new to list
    pipe = _launch(cfg)
    _train_to(pipe, 3_000)
    pipe._checkpoint(header="3/5", idx_batch=29)
    assert on_record(dpath_trial / "trial_metadata.json") == [["gpu-a", 1], ["gpu-b", 2]] and above() == [[["gpu-a", 1], ["gpu-b", 2]]] * 3


def test_checkpoint_is_one_committed_generation_and_a_resume_loads_all_of_it(trial) -> None:
    cfg, dpath_trial, plots = trial
    pipe = _launch(cfg)
    assert not ArtifactManager.resuming
    _train_to(pipe, 1_000)

    pipe._checkpoint(header="1/5", idx_batch=9)

    dpath_chkpt = dpath_trial / "chkpts" / "in_progress"
    assert [p.name for p in dpath_chkpt.iterdir()] == ["gen-000001"]
    manifest = json.loads((dpath_chkpt / "gen-000001" / "manifest.json").read_text())
    assert manifest["n_examps_seen"] == 1_000
    assert sorted(manifest["files"]) == ["rng_state_rank0.pt", "train_state.pt", "trial_state.pkl"]  # rank 0's state + every rank's RNG
    assert _progress(dpath_trial) == 1_000  # the metadata's progress follows the commit
    assert len(plots) == 1  # plot-every: chkpt

    pipe = _launch(cfg)  # a relaunch resumes it
    assert ArtifactManager.resuming and ArtifactManager.dpath_resume == dpath_chkpt / "gen-000001"
    assert (pipe.n_examps_seen, pipe.n_batches_seen, pipe._chkpt_gen) == (1_000, 10, 1)
    assert pipe.modelw._unwrapped_model.weight.tolist() == [[1_000.0, 1_000.0]]
    assert pipe.data.data["epoch"]["n_examps_seen"] == [1_000]
    assert set(ArtifactManager.load_rng_state(0)) == {"rng_cpu", "rng_cuda", "rng_numpy", "rng_random"}

    _train_to(pipe, 2_000)
    pipe._checkpoint(header="2/5", idx_batch=19)
    assert [p.name for p in dpath_chkpt.iterdir()] == ["gen-000002"]  # the new one in, the old one out: retention is bounded


@pytest.mark.parametrize("failing", ["save_train_state", "save_rng_states", "commit_checkpoint"])
def test_failed_checkpoint_write_leaves_the_last_checkpoint_as_the_resume_point(trial, monkeypatch, failing) -> None:
    # the disk fills during the second checkpoint -- under rank 0's state, under a rank's RNG save, or under the
    # commit itself: the error surfaces with its errno, nothing is published, and a relaunch resumes the FIRST
    # checkpoint whole -- weights, counters, recorded series and RNG state all from that one save point, though the
    # trial root's data_trial.pkl (and, for the later failures, the abandoned generation) already hold the second's
    cfg, dpath_trial, _ = trial
    pipe = _launch(cfg)
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    _train_to(pipe, 2_000)

    def enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    with monkeypatch.context() as patch:
        patch.setattr(ArtifactManager, failing, staticmethod(enospc))
        with pytest.raises(OSError) as exc:
            pipe._checkpoint(header="2/5", idx_batch=19)
    assert exc.value.errno == errno.ENOSPC

    assert chkpt.resume_point(dpath_trial / "chkpts" / "in_progress") == (dpath_trial / "chkpts" / "in_progress" / "gen-000001", 1)
    assert _progress(dpath_trial) == 1_000  # still the committed checkpoint's
    assert load_pickle(dpath_trial / "data_trial.pkl")["epoch"]["n_examps_seen"] == [1_000, 2_000]  # the reports' copy ran ahead

    pipe = _launch(cfg)
    assert (pipe.n_examps_seen, pipe.n_batches_seen, pipe._chkpt_gen) == (1_000, 10, 1)
    assert pipe.modelw._unwrapped_model.weight.tolist() == [[1_000.0, 1_000.0]]
    assert pipe.data.data["epoch"]["n_examps_seen"] == [1_000]  # the checkpoint's own series, not data_trial.pkl's


def test_stop_checkpoint_saves_the_resume_state_and_nothing_else(trial) -> None:
    # a requested stop's checkpoint (utils.stop) lands mid-interval, with no eval behind it: it must commit a
    # generation a resume picks up from, and must not record an eval, log one, or plot -- an eval-enabled pipeline
    # whose eval state would crash any of those if they ran
    cfg, dpath_trial, plots = trial
    pipe = _launch(cfg)
    pipe.eval_enabled = True  # data.eval_metrics is None: update_eval / the eval printout / the score files would all raise
    _train_to(pipe, 700)

    pipe._checkpoint(header=None, idx_batch=6, stop=True)

    assert plots == []
    assert pipe.data.n_evals == 0 and pipe.data.data["eval"] == {"n_examps_seen": []}
    dpath_gen = dpath_trial / "chkpts" / "in_progress" / "gen-000001"
    assert sorted(p.name for p in dpath_gen.iterdir()) == ["manifest.json", "rng_state_rank0.pt", "train_state.pt", "trial_state.pkl"]
    metadata = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert metadata["progress"]["n_examps_seen"] == 700 and metadata["complete"] is False and metadata["killed"] is False
    assert pipe._n_batches_chkpt == pipe.n_batches_seen  # nothing new to save: a stop at this batch writes no second checkpoint

    pipe = _launch(cfg)
    state = ArtifactManager.load_train_state()
    assert (state["n_examps_seen"], state["idx_epoch"], state["idx_batch"]) == (700, 1, 6)  # mid-pass, where the resume replays to
    assert pipe.data.data["epoch"]["n_examps_seen"] == [700]


def test_resume_takes_a_checkpoint_written_on_another_number_of_gpus(trial, monkeypatch) -> None:
    # with allow-mixed-gpus on a campaign's sessions need not have the same number of GPUs, so a trial stopped on one count can be resumed on
    # another: a rank the checkpoint holds an RNG state for restores it -- GPU generators only as far as this run has
    # GPUs -- and a rank it holds none for keeps the state it has
    cfg, dpath_trial, _ = trial
    pipe = _launch(cfg)
    _train_to(pipe, 1_000)
    torch.manual_seed(7)
    saved = torch.get_rng_state()
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["gpu0", "gpu1"])  # written by rank 0 of a 2-GPU run...
    pipe._checkpoint(header="1/5", idx_batch=9)

    pipe = _launch(cfg)  # ...and resumed on 1: its second GPU's generator has nowhere to go
    assert ArtifactManager.load_rng_state(0)["rng_cuda"] == ["gpu0", "gpu1"]
    restored = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    torch.manual_seed(8)
    pipe._restore_rng()
    assert restored == [["gpu0"]] and torch.equal(torch.get_rng_state(), saved)

    pipe._local_rank = 1  # a rank the checkpoint's run did not have (the checkpoint here holds rank 0's state alone)
    assert ArtifactManager.load_rng_state(1) is None
    torch.manual_seed(8)
    kept = torch.get_rng_state()
    pipe._restore_rng()
    assert restored == [["gpu0"]] and torch.equal(torch.get_rng_state(), kept)


def test_a_stop_one_rank_has_seen_is_every_ranks_stop(tmp_path, monkeypatch) -> None:
    # a multi-GPU trial's ranks each poll the stop file, and a request can land between two ranks' polls of the same
    # batch: what they saw is max-reduced over the ranks, so every rank gets the one answer and they stop at the same
    # batch. With the mechanism off (BC_STOP_FILE unset) nothing is polled and no collective is run
    pipe = object.__new__(TrainPipeline)
    pipe.cfg = SimpleNamespace(device=torch.device("cpu"))
    other, reduced = 0, []  # what the other rank saw; what this one put in

    def all_reduce(tensor, op):
        assert op == dist.ReduceOp.MAX
        reduced.append(tensor.item())
        tensor.fill_(max(tensor.item(), other))

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.delenv(stop.ENV_STOP_FILE, raising=False)
    assert pipe._stop_requested() is False and reduced == []

    monkeypatch.setenv(stop.ENV_STOP_FILE, str(tmp_path / "stop"))
    assert pipe._stop_requested() is False and reduced == [0]
    other = 1  # the request landed after this rank's poll and before the other's
    assert pipe._stop_requested() is True and reduced == [0, 0]
    other = 0
    (tmp_path / "stop").touch()  # ...or the other way around
    assert pipe._stop_requested() is True and reduced == [0, 0, 1]


def _stop_seen_by_rank_1_alone(rank, port, fpath_stop):
    os.environ.update(MASTER_ADDR="localhost", MASTER_PORT=str(port), **{stop.ENV_STOP_FILE: fpath_stop})
    dist.init_process_group("nccl", rank=rank, world_size=2)
    pipe = object.__new__(TrainPipeline)
    pipe.cfg = SimpleNamespace(device=torch.device(f"cuda:{rank}"))
    assert pipe._stop_requested() is False  # no request: every rank trains on
    train.stop_requested = lambda: rank == 1
    assert pipe._stop_requested() is True  # rank 0 has not seen it, and stops with rank 1 all the same
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 CUDA devices")
def test_ddp_ranks_stop_together_on_a_request_only_one_of_them_has_seen(tmp_path) -> None:
    # the same, over a real 2-rank process group; an assertion failing in either rank propagates out of mp.spawn
    mp.spawn(_stop_seen_by_rank_1_alone, args=(_free_port(), str(tmp_path / "stop")), nprocs=2, join=True)


def test_trial_that_never_checkpointed_is_restarted_in_place(trial) -> None:
    # a trial killed before its first checkpoint (during model load, the base eval, a first checkpoint's write)
    # leaves an initialized trial dir with nothing to resume. Its fresh marker is still there -- no checkpoint was
    # ever committed -- so the next launch starts it from scratch, in place: nothing of the dead attempt is deleted
    cfg, dpath_trial, _ = trial
    _launch(cfg)
    ArtifactManager.dpath_gen(1)
    (dpath_trial / "chkpts" / "in_progress" / "gen-000001" / "train_state.pt").write_text("half a checkpoint")
    (dpath_trial / "logs" / "epoch.log").write_text("the dead attempt's")
    before = sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*"))

    pipe = _launch(cfg)  # the next launch

    assert not ArtifactManager.resuming and (pipe.n_examps_seen, pipe._chkpt_gen) == (0, 0)
    assert sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*")) == before
    assert (dpath_trial / "logs" / "epoch.log").read_text() == "the dead attempt's"

    # ...and from there it checkpoints (over the dead attempt's half-written generation) and resumes like any trial
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    pipe = _launch(cfg)
    assert ArtifactManager.resuming and pipe.n_examps_seen == 1_000


def test_first_commit_removes_the_fresh_marker_before_it_publishes(trial, monkeypatch) -> None:
    # the marker is what lets a trial be restarted from scratch, so it must never be there beside a committed
    # checkpoint -- not even for the instant a kill could land in: it goes before the manifest is published
    cfg, dpath_trial, _ = trial
    fpath_fresh = dpath_trial / "chkpts" / "in_progress" / chkpt.FRESH
    pipe = _launch(cfg)
    assert fpath_fresh.exists()
    there, save_json_ = [], chkpt.save_json
    monkeypatch.setattr(chkpt, "save_json", lambda obj, fpath: (there.append(fpath_fresh.exists()), save_json_(obj, fpath)))

    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)

    assert there == [False] and not fpath_fresh.exists()  # gone by the time the manifest was written
    _train_to(pipe, 2_000)
    pipe._checkpoint(header="2/5", idx_batch=19)
    assert not fpath_fresh.exists()


def test_initialized_trial_with_neither_checkpoint_nor_fresh_marker_is_left_alone(trial) -> None:
    # nothing to resume, and nothing that says no checkpoint was ever committed (here: the trial died between its
    # first commit's removal of the marker and the manifest). That is uncertain state -- the checkpoint may also be
    # unreadable, or not visible from this node -- so the launch neither restarts the trial nor deletes anything
    # of it: it fails, naming the dir
    cfg, dpath_trial, _ = trial
    _launch(cfg)
    ArtifactManager.dpath_gen(1)
    (dpath_trial / "chkpts" / "in_progress" / "gen-000001" / "train_state.pt").write_text("a checkpoint, unpublished")
    (dpath_trial / "chkpts" / "in_progress" / chkpt.FRESH).unlink()
    before = sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*"))

    ArtifactManager.set_paths(cfg)
    assert not ArtifactManager.resuming
    with pytest.raises(chkpt.ChkptError, match="initialized by an earlier launch but holds no checkpoint"):
        ArtifactManager.create_trial_dirs()

    assert sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*")) == before


def test_checkpointed_trial_survives_a_node_that_sees_none_of_it(trial, monkeypatch) -> None:
    # the destructive-startup regression: a trial with a committed checkpoint and recorded progress, launched on a
    # node whose cached view of the shared filesystem shows neither -- the listing of chkpts/in_progress comes
    # back empty and trial_metadata.json "does not exist". Nothing readable says the trial ever ran, and it still
    # must not be reinitialized or deleted: creating its logs/ dir is answered by the server, which has it
    cfg, dpath_trial, _ = trial
    pipe = _launch(cfg)
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    before = sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*"))

    monkeypatch.setattr(chkpt, "_entries", lambda dpath_chkpt: [])  # the stale listing
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: False if self.name == "trial_metadata.json" else exists(self))

    ArtifactManager.set_paths(cfg)
    assert not ArtifactManager.resuming  # as far as this node can tell, there is nothing to resume
    with pytest.raises(chkpt.ChkptError, match="initialized by an earlier launch but holds no checkpoint"):
        ArtifactManager.create_trial_dirs()

    monkeypatch.undo()
    assert sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*")) == before
    assert chkpt.progress(dpath_trial / "chkpts" / "in_progress") == 1_000  # the committed checkpoint is intact


def test_fresh_trial_initializes_beside_its_launchers_crash_logs(trial) -> None:
    # an attempt that died before it initialized the trial left only what the launcher wrote about it (errors/,
    # error.log: campaign_runner._log_crash / _log_trial_error). No launch has initialized the trial, so the next
    # one does -- into that dir, with the logs kept
    cfg, dpath_trial, _ = trial
    (dpath_trial / "errors").mkdir(parents=True)
    (dpath_trial / "errors" / "error-0-0.log").write_text("died at startup")

    ArtifactManager.set_paths(cfg)
    ArtifactManager.create_trial_dirs()

    assert sorted(p.name for p in dpath_trial.iterdir()) == ["chkpts", "errors", "logs"]
    assert (dpath_trial / "errors" / "error-0-0.log").read_text() == "died at startup"


@pytest.mark.parametrize("left", ["no chkpts dir", "an uncommitted generation"])
def test_trial_with_progress_but_no_checkpoint_is_left_alone(trial, left) -> None:
    # progress on record and no checkpoint to resume it from: the checkpoint is missing (deleted, unreadable,
    # lost), which is uncertain state -- the launch refuses, and neither deletes the trial nor restarts it
    cfg, dpath_trial, _ = trial
    pipe = _launch(cfg)
    _train_to(pipe, 1_000)
    pipe._checkpoint(header="1/5", idx_batch=9)
    for p in (dpath_trial / "chkpts" / "in_progress" / "gen-000001").iterdir():
        if left == "no chkpts dir" or p.name == "manifest.json":
            p.unlink()
    if left == "no chkpts dir":
        (dpath_trial / "chkpts" / "in_progress" / "gen-000001").rmdir()
        (dpath_trial / "chkpts" / "in_progress").rmdir()
        (dpath_trial / "chkpts").rmdir()
    before = sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*"))

    with pytest.raises(chkpt.ChkptError, match="records progress .1,000 examples. but holds no checkpoint"):
        ArtifactManager.set_paths(cfg)

    assert sorted(p.relative_to(dpath_trial) for p in dpath_trial.rglob("*")) == before
    assert load_pickle(dpath_trial / "data_trial.pkl")["epoch"]["n_examps_seen"] == [1_000]
