from pathlib import Path
from datetime import datetime
import errno
import json
import multiprocessing
import os
import pytest
import subprocess
import sys
import time
import yaml

import campaign_runner as cr
from utils import chkpt, stop
from utils.config import StudyConfig
from utils.config import fmt_name_value, regime_path, yaml_keys
from utils.report import fpath_workbook
from utils.log import PrintLog
from utils.train import ArtifactManager
from utils.utils import load_pickle, save_json, save_pickle, update_json


# the campaign every study of these tests is run under, unless the test is about campaigns
_CAMP = "grp"

# no sweep variable: the degenerate no-HPO case -- the one no-override coord 'base' -- so a study's matrix is its
# arms alone
_BASE_COORD = []

# The alias tables every arm / coord of these tests is named under (config/harness/aliases.yaml's `config` tables, as
# utils.config.load_aliases_config_dict hands them out: override key -> name component, and per key or key-independent
# value -> name component). The tests' own -- the file is retuned freely, and no name asserted here may move with it:
# the stand-in snapshots carry them, and the runner falls back on them wherever it would read the file's
# (_own_alias_tables). A key or a value with no entry here (loss.sim, cos, 7.0e-6) is spelled as it is.
_ALIASES = {"config": {
    "param": {"general.batch-size": "BS", "loss.blend.lambda": "Lambda", "loss.loss1.targ": "Targ", "loss.loss2.targ": "Targ2", "lr.init": "LR"},
    "param-value": {"general.batch-size": {1_024: "1k", 2_048: "2k"},
                    "loss.loss1.targ": {"mp": "MP", "phylo": "hp"}, "loss.loss2.targ": {"mp": "MP", "phylo": "hp"},
                    "lr.init": {2.0e-6: "2e-6", 2.0e-5: "2e-5", 2.0e-4: "2e-4"}},
    "universal-value": {True: "T", False: "F", None: "N"},
}}

# the stub snapshots' reporting.eval, and the eval regimes it puts in play: native (always) + joint-macro.
# native-macro / joint are off, so no artifact of theirs may be written anywhere.
_EVAL_TOGGLES = {"native-macro": False, "joint": False, "joint-macro": True}
_REGIMES_ON = ("native", "joint-macro")
_REGIMES_OFF = ("native-macro", "joint")


def _set_study(monkeypatch, active=True, **spec) -> None:
    """Point the runner's study-yaml read (_load_study_config) at `spec` -- what config/campaigns/CAMP/STUDY.yaml would
    hold (StudyConfig's fields; no baseline-overrides unless `spec` gives some). The runner re-reads the yaml
    before every trial, so calling this again -- between launches, or from inside a fake trial subprocess -- edits
    the study the way saving the file would."""
    cfg = StudyConfig(**{"active": active, "baseline_overrides": [], **spec})
    monkeypatch.setattr(cr, "_load_study_config", lambda camp_name, study_name, aliases=None: cfg)


@pytest.fixture(autouse=True)
def _stub_kickoff_config_validation(monkeypatch):
    """run_study constructs every arm x coord's effective TrainConfig at kickoff (fail-fast validation);
    the minimal baselines these tests inject can't build the real one (and there's no SLURM alloc in the
    test env), so stub the constructor. The kickoff loop itself still runs --
    test_run_study_invalid_config_fails_at_kickoff re-patches it to raise."""
    monkeypatch.setattr(cr, "get_config_train", lambda cfg_dict: None)


@pytest.fixture(autouse=True)
def _own_alias_tables(monkeypatch):
    """Point the runner at the tests' alias tables (_ALIASES) wherever it reads config/harness/aliases.yaml's: the
    tables it names an arm / coord under when it is handed none (cr._alias_tables: the file's, as loaded at import),
    and the file as a campaign that has not launched reads it (cr._camp_aliases, cr._load_or_build_campaign_config)."""
    monkeypatch.setattr(cr, "CFG_PARAM_ALIASES", _ALIASES["config"]["param"])
    monkeypatch.setattr(cr, "CFG_PARAM_VALUE_ALIASES", _ALIASES["config"]["param-value"])
    monkeypatch.setattr(cr, "CFG_UNIVERSAL_VALUE_ALIASES", _ALIASES["config"]["universal-value"])
    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: _ALIASES)


@pytest.fixture(autouse=True)
def _no_live_params(monkeypatch):
    """A campaign whose config is built here has no live params (config/harness/live.yaml lists whatever it lists):
    a test about live params lists its own (_set_live_params)."""
    monkeypatch.setattr(cr, "load_live_params", lambda: [])


def _set_live_params(monkeypatch, *key_paths: str) -> None:
    """What config/harness/live.yaml lists, for the campaigns launched from here on."""
    monkeypatch.setattr(cr, "load_live_params", lambda: list(key_paths))


@pytest.fixture(autouse=True)
def _a_gpu_type(monkeypatch):
    """The GPU type a launch reads off its session (utils.hardware.get_gpus) is a stand-in: these tests run without a
    GPU too. A test about a campaign's GPUs gives the session its own (_set_gpus)."""
    monkeypatch.setattr(cr.torch.cuda, "get_device_name", lambda idx: "gpu-a")


def _set_gpus(monkeypatch, gpu: str, n_gpus: int) -> None:
    """The GPUs of the session a launch is made in from here on (utils.hardware.get_gpus): `n_gpus` of type `gpu`."""
    monkeypatch.setattr(cr.torch.cuda, "get_device_name", lambda idx: gpu)
    monkeypatch.setattr(cr.torch.cuda, "device_count", lambda: n_gpus)


def _a_cluster(monkeypatch) -> None:
    """The cluster a launch is made on, and its section of hardware.yaml, are stand-ins: cluster-a, sec-a."""
    monkeypatch.setattr(cr, "cluster", "cluster-a")
    monkeypatch.setattr(cr, "CLUSTER_SECTIONS", {"cluster-a": "sec-a"})


def _set_allow_mixed_gpus(monkeypatch, allow: bool) -> None:
    """Set `allow-mixed-gpus` in the config a campaign reads as its own, in its hardware section's section of the
    cluster the launch is made on (_a_cluster): laid over the stand-in installed as
    cr._load_or_build_campaign_config (_stub_campaign_config, _setup_completing_study), the way a re-read of the
    live param off its config file would."""
    _a_cluster(monkeypatch)
    loader = cr._load_or_build_campaign_config

    def _load(camp_name: str) -> dict:
        cfg_snapshot = loader(camp_name)
        return {**cfg_snapshot, "hardware": {**cfg_snapshot["hardware"], "sec-a": {"allow-mixed-gpus": allow}}}

    monkeypatch.setattr(cr, "_load_or_build_campaign_config", _load)


def _dpath_trial(tmp_path, cfg_dict) -> Path:
    return (tmp_path / cfg_dict["campaign"] / "_study" / cfg_dict["study"] / "_phase" / cfg_dict["phase"] / "_dataset" / cfg_dict["dataset"]
            / "_arm" / cfg_dict["arm"] / "_coord" / cfg_dict["coord"] / "_trial" / str(cfg_dict["idx-seed"] + 1))


def _commit_gen(dpath_chkpt, gen, n_examps_seen) -> None:
    """Commit checkpoint generation `gen` under a trial's chkpts/in_progress/, the way a trial subprocess does
    (utils.chkpt): one stand-in state file, published by its manifest at training position `n_examps_seen`."""
    dpath_gen = chkpt.dpath_gen(dpath_chkpt, gen)
    dpath_gen.mkdir(parents=True, exist_ok=True)
    (dpath_gen / "train_state.pt").write_text(f"state-{gen}")
    chkpt.commit(dpath_chkpt, gen, ["train_state.pt"], n_examps_seen)


def _leave_completed_trial(tmp_path, cfg_dict) -> None:
    """Mimic a real successful trial subprocess: leave chkpts/in_progress + incomplete metadata behind so
    run_study's success path (rmtree in_progress + flip complete=True) has something to act on."""
    d = _dpath_trial(tmp_path, cfg_dict)
    (d / "chkpts" / "in_progress").mkdir(parents=True, exist_ok=True)
    with open(d / "trial_metadata.json", "w") as f:
        json.dump({"dataset": cfg_dict["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)


def _setup_completing_study(tmp_path, monkeypatch) -> list:
    """Wire run_study so trials complete cleanly without real subprocesses/renders: each fake trial
    leaves the chkpts/in_progress dir + incomplete metadata behind (the runner flips complete=True).
    Returns the list of (arm, coord, dataset, seed) tuples each launched trial was invoked with."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    baseline = {
        "campaign": "base_campaign",
        "study": "base_study",
        "arm": "base_arm",
        "coord": "base_coord",
        "seed": 0,
        "dataset": "cub",
        "split": {"split": "main7", "train-pt": "train"},
        "loss": {"crit": "bce", "sim": "cos", "loss1": {"targ": "sp"}},
        "operational": {"dev": False, "del-base-eval-cache": None, "allow-commit-change": False},
    }
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", lambda camp_name: {
        "train": baseline,
        "hardware": {"max-retries": 2, "use-img-cache": False},
        "manifold_viz": {"gif": {"frame-dur": {"short": 1500, "long": 3000}}},
        "model_specific": {},
        "reporting": {"eval": _EVAL_TOGGLES},
        "dev": {},
        "htargs": {"kernel": "bm", "exp": {"beta": 1.0}, "shuffle": False},
        "aliases": _ALIASES,
        "dataset_specific": {},
        "baseline_overrides": {},
        "live": {},
    })
    monkeypatch.setattr(cr, "_spawn_render", lambda *a, **k: None)

    scheduled: list = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append((cfg_dict["arm"], cfg_dict["coord"], cfg_dict["dataset"], cfg_dict["seed"]))
        d = _dpath_trial(tmp_path, cfg_dict)
        (d / "chkpts" / "in_progress").mkdir(parents=True)
        with open(d / "trial_metadata.json", "w") as f:
            json.dump({"dataset": cfg_dict["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    return scheduled


def test_load_or_build_campaign_config_reads_the_frozen_file_once_there_is_one(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    train_a = {"campaign": "dev", "study": "dev", "split": {"split": "main7"}, "operational": {"dev": False}}
    hw_a = {"mixed-prec": True, "prefetch-factor": 4}
    mviz_a = {"tsne": {"perplexity": 30, "n-iter": 1000}}
    ms_a = {"siglip": {"wd": 0.0, "beta2": 0.95}, "clip": {"wd": 0.2, "beta2": 0.98}}
    ds_a = {"cub": {"general.n-epochs": 100}, "leps": {"general.n-epochs": 20}}
    rep_a = {"logging": True}
    dev_a = {"general.n-epochs": 1}
    ht_a = {"kernel": "bm"}
    # param-value / universal-value keys are override VALUES (floats/ints/bools/null) -- the reload must
    # hand them back with their types intact (utils.config.freeze_aliases / thaw_aliases), not json-stringified
    al_a = {"config": {"param": {"a": "A"},
                       "param-value": {"lr.init": {6.0e-5: "6e-5"}, "general.batch-size": {2_048: "2k"}},
                       "universal-value": {True: "T", False: "F", None: "N"}}}

    train_b = {"campaign": "changed", "study": "changed", "split": {"split": "dev"}, "operational": {"dev": False}}
    hw_b = {"mixed-prec": False, "prefetch-factor": 2}
    mviz_b = {"tsne": {"perplexity": 5, "n-iter": 250}}
    ms_b = {"siglip": {"wd": 0.1, "beta2": 0.5}, "clip": {"wd": 0.3, "beta2": 0.7}}
    ds_b = {"cub": {"general.n-epochs": 5}, "leps": {"general.n-epochs": 2}}
    rep_b = {"logging": False}
    dev_b = {"general.n-epochs": 2}
    ht_b = {"kernel": "ou"}
    al_b = {"config": {"param": {"b": "B"}, "param-value": {}, "universal-value": {}}}

    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})
    monkeypatch.setattr(cr, "load_train_config_dict", lambda: train_a)
    monkeypatch.setattr(cr, "load_hardware_config_dict", lambda: hw_a)
    monkeypatch.setattr(cr, "load_manifold_viz_config_dict", lambda: mviz_a)
    monkeypatch.setattr(cr, "load_model_specific_config_dict", lambda: ms_a)
    monkeypatch.setattr(cr, "load_dataset_specific_config_dict", lambda: ds_a)
    monkeypatch.setattr(cr, "load_reporting_config_dict", lambda: rep_a)
    monkeypatch.setattr(cr, "load_dev_config_dict", lambda: dev_a)
    monkeypatch.setattr(cr, "load_htargs_config_dict", lambda: ht_a)
    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: al_a)
    out_first = cr._load_or_build_campaign_config(_CAMP)
    assert not (tmp_path / _CAMP).exists()  # built, not written: freezing is a step of its own (a launch's, once validated)
    cr._freeze_snapshot(out_first, cr._fpath_camp_config(_CAMP))

    monkeypatch.setattr(cr, "load_train_config_dict", lambda: train_b)
    monkeypatch.setattr(cr, "load_hardware_config_dict", lambda: hw_b)
    monkeypatch.setattr(cr, "load_manifold_viz_config_dict", lambda: mviz_b)
    monkeypatch.setattr(cr, "load_model_specific_config_dict", lambda: ms_b)
    monkeypatch.setattr(cr, "load_dataset_specific_config_dict", lambda: ds_b)
    monkeypatch.setattr(cr, "load_reporting_config_dict", lambda: rep_b)
    monkeypatch.setattr(cr, "load_dev_config_dict", lambda: dev_b)
    monkeypatch.setattr(cr, "load_htargs_config_dict", lambda: ht_b)
    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: al_b)
    out_second = cr._load_or_build_campaign_config(_CAMP)

    # the eight sources are bundled into one snapshot: read back from disk once it is frozen, whatever the files hold by then
    expected = {"train": train_a, "hardware": hw_a, "manifold_viz": mviz_a, "model_specific": ms_a, "dataset_specific": ds_a,
                "reporting": rep_a, "dev": dev_a,
                "htargs": ht_a, "aliases": al_a, "baseline_overrides": {}, "live": {}}
    assert out_first == expected
    assert out_second == expected
    assert (tmp_path / _CAMP / "camp_baseline_config.json").exists()  # the campaign's snapshot, at its root: its studies' are cut from it
    assert not (tmp_path / _CAMP / "_study").exists()


def _stub_config_files(monkeypatch, train: dict, hardware: dict, htargs: dict, manifold_viz: dict | None = None) -> None:
    """Stand in for the config files a campaign's snapshot is bundled from (_load_or_build_campaign_config): train,
    hardware, htargs and manifold_viz as given, reporting the stub eval toggles, the rest empty."""
    for loader, contents in (("load_train_config_dict", train), ("load_hardware_config_dict", hardware),
                             ("load_htargs_config_dict", htargs), ("load_dev_config_dict", {}),
                             ("load_manifold_viz_config_dict", manifold_viz or {}), ("load_model_specific_config_dict", {}),
                             ("load_dataset_specific_config_dict", {}), ("load_reporting_config_dict", {"eval": _EVAL_TOGGLES}),
                             ("load_aliases_config_dict", _ALIASES)):
        monkeypatch.setattr(cr, loader, lambda contents=contents: contents)


def test_load_or_build_campaign_config_lays_the_campaigns_baseline_overrides_over_the_config_files(tmp_path, monkeypatch) -> None:
    # config/campaigns/CAMP/_baseline_overrides.yaml moves the campaign off the config files' values: each override
    # lands in the snapshot section its key addresses -- general.yaml's fields and its sibling files' in `train`, any
    # other config file's in its own (hw.* in `hardware`, ht.* in `htargs`, reporting.*, manifold_viz.*) --
    # everything else is the files', and the set is put on record. The result is what is frozen: an edit of the
    # overrides after that reaches the campaign no more than an edit of the files does
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_config_files(monkeypatch,
                       train={"general": {"n-epochs": 1, "batch-size": 2}, "loss": {"crit": "a", "sim": "b"}, "operational": {"dev": False}},
                       hardware={"mixed-prec": True, "act-chkpt": True}, htargs={"kernel": "k0", "shuffle": False},
                       manifold_viz={"n-seeds": 1, "tsne": {"perplexity": 30}})
    overrides = {"general.n-epochs": 9, "loss.crit": "z", "hw.mixed-prec": False, "ht.kernel": "k9",
                 "reporting.eval.joint": not _EVAL_TOGGLES["joint"], "manifold_viz.tsne.perplexity": 5}
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: overrides)

    snapshot = cr._load_or_build_campaign_config(_CAMP)

    assert snapshot["train"] == {"general": {"n-epochs": 9, "batch-size": 2}, "loss": {"crit": "z", "sim": "b"}, "operational": {"dev": False}}
    assert snapshot["hardware"] == {"mixed-prec": False, "act-chkpt": True}
    assert snapshot["htargs"] == {"kernel": "k9", "shuffle": False}
    assert snapshot["reporting"] == {"eval": {**_EVAL_TOGGLES, "joint": not _EVAL_TOGGLES["joint"]}}
    assert snapshot["manifold_viz"] == {"n-seeds": 1, "tsne": {"perplexity": 5}}
    assert snapshot["baseline_overrides"] == overrides

    cr._freeze_snapshot(snapshot, cr._fpath_camp_config(_CAMP))
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {"general.n-epochs": 5})  # the yaml moves on
    assert cr._load_or_build_campaign_config(_CAMP) == snapshot
    assert cr._load_or_build_campaign_config("grp_other")["train"]["general"]["n-epochs"] == 5  # another campaign reads its own


def test_load_or_build_campaign_config_refuses_a_baseline_override_of_no_config_field(tmp_path, monkeypatch) -> None:
    # an override replaces a declared field, as an arm's or a coord's does: a key that addresses none raises, and
    # nothing is frozen -- the campaign can be launched again once the yaml is fixed
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_config_files(monkeypatch, train={"general": {"n-epochs": 1}, "operational": {"dev": False}}, hardware={"mixed-prec": True}, htargs={"kernel": "k0"})
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {"hw.mixed-precision": False})

    with pytest.raises(ValueError, match="Unknown override key 'hw.mixed-precision'"):
        cr._load_or_build_campaign_config(_CAMP)
    assert not (tmp_path / _CAMP).exists()


def test_load_or_build_campaign_config_keeps_unresolved_nulls(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    train_cfg = {
        "campaign": "dev",
        "study": "dev",
        "operational": {"dev": False},
        "general": {"n-epochs": None, "n-chkpts": None},
        "model": {"arch": {"model-type": "siglip-vitb16"}},
        "opt": {"wd": None, "beta2": None},
    }
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})
    monkeypatch.setattr(cr, "load_train_config_dict", lambda: train_cfg)
    monkeypatch.setattr(cr, "load_hardware_config_dict", lambda: {"max-retries": 2, "use-img-cache": False})
    monkeypatch.setattr(cr, "load_manifold_viz_config_dict", lambda: {})
    monkeypatch.setattr(cr, "load_model_specific_config_dict", lambda: {"siglip": {"wd": 0.0, "beta2": 0.95}})
    monkeypatch.setattr(cr, "load_dataset_specific_config_dict", lambda: {"cub": {"general.n-epochs": 100, "general.n-chkpts": 50}})
    monkeypatch.setattr(cr, "load_reporting_config_dict", lambda: {})
    monkeypatch.setattr(cr, "load_dev_config_dict", lambda: {})
    monkeypatch.setattr(cr, "load_htargs_config_dict", lambda: {})
    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: {"config": {"param-value": {}, "universal-value": {}}})

    snapshot = cr._load_or_build_campaign_config(_CAMP)

    # model-family and dataset-specific defaults are NOT resolved into the train snapshot -- they stay
    # null so a per-arm/coord model.arch.model-type override / the trial's dataset can pick up the matching
    # value per trial (resolution happens in the trial, from the model_specific/dataset_specific snapshots).
    assert snapshot["train"]["opt"]["wd"] is None
    assert snapshot["train"]["opt"]["beta2"] is None
    assert snapshot["train"]["general"]["n-epochs"] is None
    assert snapshot["train"]["general"]["n-chkpts"] is None


def _edit_config_files(monkeypatch, n_epochs: int, batch_size: int, mixed_prec: bool = True, act_chkpt: bool = True) -> None:
    """The config files as they read from here on, for the live-param tests: two params of general.yaml, two of
    hardware.yaml."""
    _stub_config_files(monkeypatch, train={"general": {"n-epochs": n_epochs, "batch-size": batch_size}, "operational": {"dev": False}},
                       hardware={"mixed-prec": mixed_prec, "act-chkpt": act_chkpt}, htargs={"kernel": "k0"})


def test_a_campaigns_live_params_are_re_read_off_the_config_files_and_the_rest_stay_frozen(tmp_path, monkeypatch, capsys) -> None:
    # config/harness/live.yaml lists the params a campaign launched now reads live: its snapshot holds them apart
    # ({frozen, live} on disk), and every load of it re-reads them off the config files -- the config in force is
    # the frozen params with the live ones as they read now, and the file's live group is rewritten to show it, its
    # frozen group left alone. Which params are live is the campaign's from its first launch on: an edit of the list
    # reaches the campaigns launched after it
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})
    _set_live_params(monkeypatch, "general.n-epochs", "hw.mixed-prec")
    _edit_config_files(monkeypatch, n_epochs=1, batch_size=2, mixed_prec=True, act_chkpt=True)
    fpath = cr._fpath_camp_config(_CAMP)

    snapshot = cr._load_or_build_campaign_config(_CAMP)
    assert snapshot["live"] == {"train": {"general": {"n-epochs": 1}}, "hardware": {"mixed-prec": True}}
    cr._freeze_snapshot(snapshot, fpath)
    on_disk = json.loads(fpath.read_text())
    assert list(on_disk) == ["frozen", "live"] and on_disk["live"] == snapshot["live"]
    assert (on_disk["frozen"]["train"]["general"], on_disk["frozen"]["hardware"]) == ({"batch-size": 2}, {"act-chkpt": True})
    assert cr._load_or_build_campaign_config(_CAMP) == snapshot and capsys.readouterr().out == ""  # nothing reads differently

    _edit_config_files(monkeypatch, n_epochs=7, batch_size=64, mixed_prec=False, act_chkpt=False)  # every param moves on
    _set_live_params(monkeypatch, "general.batch-size")  # ...and the list
    reread = cr._load_or_build_campaign_config(_CAMP)
    assert (reread["train"]["general"], reread["hardware"]) == ({"n-epochs": 7, "batch-size": 2}, {"mixed-prec": False, "act-chkpt": True})
    assert reread["live"] == {"train": {"general": {"n-epochs": 7}}, "hardware": {"mixed-prec": False}}
    assert json.loads(fpath.read_text()) == {"frozen": on_disk["frozen"], "live": reread["live"]}
    assert capsys.readouterr().out.count(f"live config params ({_CAMP}/camp_baseline_config.json): re-read") == 1
    assert cr._load_or_build_campaign_config(_CAMP) == reread and capsys.readouterr().out == ""  # said once per change

    assert cr._load_or_build_campaign_config("grp_other")["live"] == {"train": {"general": {"batch-size": 64}}}


def test_load_or_build_campaign_config_refuses_a_baseline_override_of_a_live_param(tmp_path, monkeypatch) -> None:
    # a live param is its config file's to set: the campaign's _baseline_overrides.yaml can't hold it too
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _set_live_params(monkeypatch, "general.n-epochs")
    _edit_config_files(monkeypatch, n_epochs=1, batch_size=2)
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {"general.n-epochs": 9})

    with pytest.raises(ValueError, match="baseline override 'general.n-epochs' sets a live param"):
        cr._load_or_build_campaign_config(_CAMP)


@pytest.mark.parametrize("breakage", ["a file caught mid-edit", "a live param its file no longer has", "a value the check turns down"])
def test_live_params_that_cant_be_re_read_stay_as_they_are_in_force(tmp_path, monkeypatch, capsys, breakage) -> None:
    # a re-read that fails -- the file doesn't parse, the param is gone from it, the config with the new value in
    # doesn't pass the caller's check -- changes nothing, in memory or on disk, and says so: the values in force
    # stay in force until the file is fixed, and the fixed file is taken up by the next re-read, into the very
    # snapshot the caller holds
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})
    _set_live_params(monkeypatch, "general.n-epochs")
    _edit_config_files(monkeypatch, n_epochs=1, batch_size=2)
    fpath = cr._fpath_camp_config(_CAMP)
    cr._freeze_snapshot(cr._load_or_build_campaign_config(_CAMP), fpath)
    snapshot, on_disk = cr._load_snapshot(fpath), fpath.read_text()

    def _turn_down(fresh: dict) -> None:
        raise ValueError(f"n-epochs: {fresh['train']['general']['n-epochs']}")

    check = None
    if breakage == "a file caught mid-edit":
        def _mid_edit():
            raise yaml.YAMLError("mid-edit")
        monkeypatch.setattr(cr, "load_train_config_dict", _mid_edit)
    elif breakage == "a live param its file no longer has":
        monkeypatch.setattr(cr, "load_train_config_dict", lambda: {"general": {"batch-size": 2}, "operational": {"dev": False}})
    else:
        _edit_config_files(monkeypatch, n_epochs=7, batch_size=2)
        check = _turn_down

    assert cr._refresh_live(snapshot, fpath, check=check) is snapshot
    assert snapshot == cr._load_snapshot(fpath) and fpath.read_text() == on_disk
    assert capsys.readouterr().out.count(f"live config params ({_CAMP}/camp_baseline_config.json): not re-read -- keeping the values in force") == 1

    _edit_config_files(monkeypatch, n_epochs=9, batch_size=2)  # fixed
    assert cr._refresh_live(snapshot, fpath, check=lambda fresh: None) is snapshot
    assert snapshot["train"]["general"]["n-epochs"] == 9 and json.loads(fpath.read_text())["live"] == {"train": {"general": {"n-epochs": 9}}}


def _stub_campaign_config(monkeypatch, hardware=None, manifold_viz=None, train_extra=None) -> dict:
    """Inject a minimal frozen campaign snapshot; returns its train baseline."""
    baseline = {
        "campaign": "base_campaign",
        "study": "base_study",
        "arm": "base_arm",
        "coord": "base_coord",
        "seed": 0,
        "dataset": "cub",
        "split": {"split": "main7", "train-pt": "train"},
        "loss": {"crit": "bce", "sim": "cos", "loss1": {"targ": "sp"}},
        "operational": {"dev": False, "del-base-eval-cache": None, "allow-commit-change": False},
        **(train_extra or {}),
    }
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", lambda camp_name: {
        "train": baseline,
        "hardware": hardware or {"max-retries": 2, "use-img-cache": False},
        "manifold_viz": manifold_viz or {"gif": {"frame-dur": {"short": 1500, "long": 3000}}},
        "model_specific": {},
        "reporting": {"eval": _EVAL_TOGGLES},
        "dev": {},
        "htargs": {"kernel": "bm", "exp": {"beta": 1.0}, "shuffle": False},
        "aliases": _ALIASES,
        "dataset_specific": {},
        "baseline_overrides": {},
        "live": {},
    })
    monkeypatch.setattr(cr, "_spawn_render", lambda *a, **k: None)
    return baseline


def test_run_study_matrix(tmp_path, monkeypatch) -> None:
    # arms x coords x datasets x seeds: every combination is launched once, with the arm's and the
    # coord's overrides both applied to the trial config
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch, train_extra={"lr": {"init": 1.0e-5}})

    scheduled = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append((cfg_dict["seed"], cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"],
                          cfg_dict["loss"]["loss1"]["targ"], cfg_dict["lr"]["init"]))
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=2, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[
            {"loss.loss1.targ": "sp", "name": "sp"},
            {"loss.loss1.targ": "phylo", "name": "hp"},
        ]],
        hpo_coords=[{"lr.init": [2.0e-5, 2.0e-6]}],
    )
    cr.run_study(_CAMP, "cmp_b", None)

    assert len(scheduled) == 16

    assert set(scheduled) == {
        (seed, dataset, arm, coord, targ, lr)
        for seed in (42, 43)
        for dataset in ("cub", "leps")
        for arm, targ in (("sp", "sp"), ("hp", "phylo"))
        for coord, lr in (("LR--2e-5", 2.0e-5), ("LR--2e-6", 2.0e-6))
    }
    # seed-major, then dataset, arm, coord (the inner loop) -- the cycle order the stats levels key off
    assert scheduled[:4] == [
        (42, "cub", "sp", "LR--2e-5", "sp", 2.0e-5),
        (42, "cub", "sp", "LR--2e-6", "sp", 2.0e-6),
        (42, "cub", "hp", "LR--2e-5", "phylo", 2.0e-5),
        (42, "cub", "hp", "LR--2e-6", "phylo", 2.0e-6),
    ]
    assert scheduled[4][1] == "leps" and scheduled[8][0] == 43

    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_b" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {d: {a: ["LR--2e-5", "LR--2e-6"] for a in ("sp", "hp")} for d in ("cub", "leps")}
    # the planned coords' overrides ride along, launched or not: the hpo2d tables grid over these (report._render_hpo2d_tables)
    assert meta["coords"] == {"LR--2e-5": {"lr.init": 2.0e-5}, "LR--2e-6": {"lr.init": 2.0e-6}}


def test_run_study_raises_on_arm_coord_key_collision_before_side_effects(tmp_path, monkeypatch) -> None:
    # arms and coords merge into one trial config, so a key claimed by both is rejected at kickoff, before
    # any filesystem side effect (no campaign dir, let alone the study's)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    with pytest.raises(ValueError, match=r"loss1\.targ.*appear in both ablation-arms and hpo-coords"):
        _set_study(
            monkeypatch,
            n_trials_screen=1, n_trials_refine=None, trainval=False,
            datasets=("cub",),
            ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
            hpo_coords=[{"loss.loss1.targ": ["mp"]}],
        )
        cr.run_study(_CAMP, "cmp_collide", None)

    assert not (tmp_path / _CAMP).exists()


def test_run_study_writes_split_overrides(tmp_path, monkeypatch) -> None:
    # a coord dir's overrides.json records the arm's and the coord's declared overrides separately
    monkeypatch.setattr(cr, "SEED0", 7)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch, train_extra={"lr": {"init": 1.0e-5}})
    scheduled = []

    def _fake_run_trial_subprocess(cfg_dict, spare_render_pid=None):
        scheduled.append(cfg_dict["_overrides"])
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=[{"lr.init": [2.0e-5]}],
    )
    cr.run_study(_CAMP, "cmp_c", None)

    fpath = tmp_path / _CAMP / "_study" / "cmp_c" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "LR--2e-5" / "overrides.json"
    assert fpath.exists()
    with open(fpath) as f:
        assert json.load(f) == {"arm": {"loss.loss1.targ": "sp"}, "coord": {"lr.init": 2.0e-5}}
    # the trial itself gets the merged set
    assert scheduled == [{"loss.loss1.targ": "sp", "lr.init": 2.0e-5}]


def test_write_overrides_keeps_declaration_order(tmp_path) -> None:
    # each side's keys land in the order the study yaml declares them (the payload order _expand_combo_groups /
    # _expand_hpo_coords build), not sorted
    cr._write_overrides(tmp_path, {"loss.loss1.targ": "sp"}, {"lr.init": 2.0e-5, "loss.logits.scalars.scale.init": 4})

    assert list(json.loads((tmp_path / "overrides.json").read_text())["coord"]) == ["lr.init", "loss.logits.scalars.scale.init"]


def test_run_study_defers_coord_dir_until_trial_launch(tmp_path, monkeypatch) -> None:
    # a coord's dir (_dataset/DATASET/_arm/ARM/_coord/COORD/, holding overrides.json) is created at
    # its first trial's launch, not at study kickoff -- a planned arm whose trials never start leaves
    # no _arm/ARM/ dir
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    dpath_arms = tmp_path / _CAMP / "_study" / "cmp_defer" / "_phase" / "screen" / "_dataset" / "cub" / "_arm"

    # abort the study during the first trial (arm 'sp'): its overrides.json must already be
    # in place at launch, while 'hp' -- planned but never launched -- must have no dir at all
    def _fake_run_trial_subprocess(cfg_dict, spare_render_pid=None):
        assert (dpath_arms / cfg_dict["arm"] / "_coord" / cfg_dict["coord"] / "overrides.json").exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[
            {"loss.loss1.targ": "sp", "name": "sp"},
            {"loss.loss1.targ": "phylo", "name": "hp"},
        ]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_defer", None)

    assert (dpath_arms / "sp" / "_coord" / "base" / "overrides.json").exists()
    assert not (dpath_arms / "hp").exists()


def test_run_study_marks_complete_after_successful_trial(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    dpath_trial = tmp_path / _CAMP / "_study" / "cmp_complete" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"

    # a real trial writes its metadata (complete still False) + leaves a chkpts/in_progress dir behind;
    # the campaign runner is what cleans up and flips complete=True on a clean exit
    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        (dpath_trial / "chkpts" / "in_progress").mkdir(parents=True)
        with open(dpath_trial / "trial_metadata.json", "w") as f:
            json.dump({"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_complete", None)

    with open(dpath_trial / "trial_metadata.json") as f:
        assert json.load(f)["complete"] is True
    assert not (dpath_trial / "chkpts").exists()  # the whole tree goes: it only ever held the resume state


class _FakeRender:
    """Stands in for _spawn_render's Popen: always still running until wait()ed."""
    pid = 999_999

    def __init__(self):
        self.waited = False

    def poll(self):
        return None

    def wait(self):
        self.waited = True
        return 0

    def terminate(self):
        pass


def test_run_study_hands_back_inflight_render_instead_of_draining(tmp_path, monkeypatch) -> None:
    # the last trial's render must ride out of the study undrained -- a blocking drain idles the GPUs for
    # the render's duration, tripping the cluster's 1-hour 0%-utilization cancellation. main() overlaps it
    # with the next study and drains only when the queue ends.
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)
    fake = _FakeRender()
    monkeypatch.setattr(cr, "_spawn_render", lambda camp_name, study_name, phase, trial: fake)

    dpath_trial = tmp_path / _CAMP / "_study" / "cmp_carry" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        (dpath_trial / "chkpts" / "in_progress").mkdir(parents=True)
        with open(dpath_trial / "trial_metadata.json", "w") as f:
            # n_chkpts above the eval dir's index: the aggregations treat the trial as not-yet-final and
            # skip it (_chkpt_dpaths), as in the no-eval fixtures -- only the render spawn is in play here
            json.dump({"dataset": "cub", "complete": False, "killed": False, "n_chkpts": 2, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        # a manifold cache, so the runner spawns the post-trial render
        dpath_cache = dpath_trial / "eval" / "all" / "1" / "viz" / "cache"
        dpath_cache.mkdir(parents=True)
        (dpath_cache / "projections.npz").touch()

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    completed, render_proc = cr.run_study(_CAMP, "cmp_carry", None)

    assert completed is True
    assert render_proc is fake  # handed back to the caller...
    assert fake.waited is False  # ...still running, not drained at study exit


def test_a_relaunch_redoes_a_render_that_was_cut_off(tmp_path, monkeypatch) -> None:
    # a completed trial's post-trial render runs detached, and whatever ends the run under it -- an interrupt, a
    # requested stop, the allocation -- ends the render too. The trial's own record says it is still owed one
    # (render_owed: set with `complete`, cleared by the render at its end), so the next launch redoes it instead of
    # leaving it to be redone by hand -- and a render that got to its end is not done again
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=_BASE_COORD)
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: dpath_trial.parents[3].name == "sp")  # sp's trial has viz to render
    spawned = []

    def spawn_render(camp_name, study_name, phase, trial):
        spawned.append(cr._render_trial_rel(camp_name, study_name, phase, trial))
        return _FakeRender()  # never gets to its end: cut off with the run

    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    rel = _CAMP + "/_study/cmp_owed/_phase/screen/_dataset/cub/_arm/{}/_coord/base/_trial/1"
    owed = lambda arm: json.loads((tmp_path / rel.format(arm) / "trial_metadata.json").read_text())["render_owed"]

    assert cr.run_study(_CAMP, "cmp_owed", None)[0]
    assert len(scheduled) == 2 and spawned == [rel.format("sp")] and (owed("sp"), owed("hp")) == (True, False)

    del scheduled[:], spawned[:]
    assert cr.run_study(_CAMP, "cmp_owed", None)[0]  # the next launch
    assert scheduled == [] and spawned == [rel.format("sp")]  # nothing is trained again; the render that is owed is redone

    with cr.update_json(tmp_path / rel.format("sp") / "trial_metadata.json") as metadata_trial:
        metadata_trial["render_owed"] = False  # this time it gets to its end (tools.regen_manifold_viz.render_trial's last step)
    del spawned[:]
    assert cr.run_study(_CAMP, "cmp_owed", None)[0]
    assert scheduled == [] and spawned == []


_ARM_SP = [[{"loss.loss1.targ": "sp", "name": "sp"}]]


def _setup_replan_with_render_inflight(tmp_path, monkeypatch, coords_after) -> tuple:
    """Wire a one-arm study on coord loss.sim--cos whose trial leaves a manifold cache (so its render spawns) and,
    from inside its fake subprocess, edits the study yaml to plan `coords_after` -- the runner sees the edit
    at its next re-read, with that render in flight. Returns (fake render, _kill_render calls, the coords
    launched)."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)
    fake = _FakeRender()

    def _fake_spawn_render(camp_name, study_name, phase, trial):
        fake.camp_name, fake.study_name, fake.phase, fake.trial = camp_name, study_name, phase, trial
        return fake

    monkeypatch.setattr(cr, "_spawn_render", _fake_spawn_render)
    kills: list = []
    monkeypatch.setattr(cr, "_kill_render", kills.append)

    scheduled: list = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append(cfg_dict["coord"])
        d = _dpath_trial(tmp_path, cfg_dict)
        (d / "chkpts" / "in_progress").mkdir(parents=True)
        with open(d / "trial_metadata.json", "w") as f:
            # n_chkpts above the eval dir's index: the aggregations treat the trial as not-yet-final and
            # skip it (_chkpt_dpaths) -- only the render / re-plan interplay is in play here
            json.dump({"dataset": "cub", "complete": False, "killed": False, "n_chkpts": 2, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        if not scheduled[1:]:  # first trial only: a manifold cache (so the render spawns) + the mid-trial edit
            dpath_cache = d / "eval" / "all" / "1" / "viz" / "cache"
            dpath_cache.mkdir(parents=True)
            (dpath_cache / "projections.npz").touch()
            _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False,
                         datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=coords_after)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False,
                 datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=[{"loss.sim": ["cos"]}])
    return fake, kills, scheduled


def test_replan_spares_the_render_of_a_kept_trial(tmp_path, monkeypatch) -> None:
    # a plan edit that keeps the rendering trial (here: a coord added) must neither wait on nor kill its
    # in-flight render -- the prune touches nothing of a kept trial's tree, and the old unconditional drain
    # idled the GPUs for the render's duration (~1.5 h on leps), tripping the cluster's 1-hour
    # 0%-utilization cancellation
    fake, kills, scheduled = _setup_replan_with_render_inflight(
        tmp_path, monkeypatch, coords_after=[{"loss.sim": ["cos", "geo"]}])
    completed, render_proc = cr.run_study(_CAMP, "cmp_keep", None)

    assert completed is True
    assert scheduled == ["loss.sim--cos", "loss.sim--geo"]  # the added coord ran after the re-plan
    assert kills == [] and fake.waited is False  # the render rode through the re-plan untouched
    dpath_coords = tmp_path / _CAMP / "_study" / "cmp_keep" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert (dpath_coords / "loss.sim--cos").exists()


def test_replan_kills_the_render_of_a_pruned_trial(tmp_path, monkeypatch) -> None:
    # a plan edit that drops the rendering trial's coord kills the render before the prune instead of
    # waiting it out: its output is deleted with the dir anyway, and the blocking wait idled the GPUs past
    # the 1-hour watchdog
    fake, kills, scheduled = _setup_replan_with_render_inflight(
        tmp_path, monkeypatch, coords_after=[{"loss.sim": ["geo"]}])
    completed, render_proc = cr.run_study(_CAMP, "cmp_prune", None)

    assert completed is True
    assert scheduled == ["loss.sim--cos", "loss.sim--geo"]
    assert kills == [fake] and fake.waited is False  # killed, never block-waited
    dpath_coords = tmp_path / _CAMP / "_study" / "cmp_prune" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert not (dpath_coords / "loss.sim--cos").exists()  # the pruned coord's tree went with it
    assert (dpath_coords / "loss.sim--geo").exists()


def test_a_relaunch_leaves_its_own_inflight_render_to_finish(tmp_path, monkeypatch) -> None:
    # the queue relaunches a study with its last trial's render still in flight, handed in undrained (main). That
    # trial still reads as owing its render -- render_owed is cleared at the render's end -- but it is not a render
    # that was cut off: the skip pass must neither wait on it (the GPUs idle meanwhile) nor spawn it a second time
    _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: True)
    spawned = []

    def spawn_render(camp_name, study_name, phase, trial):
        fake = _FakeRender()
        fake.camp_name, fake.study_name, fake.phase, fake.trial = camp_name, study_name, phase, trial
        spawned.append(fake)
        return fake

    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    completed, render_proc = cr.run_study(_CAMP, "cmp_inflight", None)
    assert completed is True and spawned == [render_proc]

    completed, render_proc = cr.run_study(_CAMP, "cmp_inflight", render_proc)  # the relaunch
    assert completed is True and spawned == [render_proc]  # no second render of the trial...
    assert render_proc.waited is False  # ...and the one in flight was not waited out


@pytest.mark.parametrize("names", [("camp/a", "camp/b"), ("a/study", "b/study")], ids=["study_boundary", "campaign_boundary"])
def test_main_drains_the_carried_render_only_at_queue_end(tmp_path, monkeypatch, names) -> None:
    # one render in flight across the whole queue: it is carried over a study boundary and a campaign boundary alike
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, *names)
    _write_queue(dpath_config, list(dict.fromkeys(name.split("/")[0] for name in names)))

    fake = _FakeRender()
    carried = []

    def _fake_study_steps(camp_name: str, study_name: str, render_proc):
        carried.append((f"{camp_name}/{study_name}", render_proc, fake.waited))
        render_proc = yield fake  # its one trial has ended, the trial's render in flight
        return "complete", render_proc

    monkeypatch.setattr(cr, "_study_steps", _fake_study_steps)
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    settled = []
    monkeypatch.setattr(cr, "_settle_render", settled.append)
    cr.main()

    # the second study received the first one's still-undrained render; the drain came only once the queue ran dry
    assert carried == [(names[0], None, False), (names[1], fake, False)]
    assert fake.waited
    assert settled == [fake]  # ...and only then, the render over, was its phase's manifest brought up to date


def test_main_hands_the_render_into_its_own_studies_relaunch_undrained(tmp_path, monkeypatch) -> None:
    # relaunching the study that spawned the carried render no longer drains it at the queue level -- a
    # blocking drain idles the GPUs for the render's duration, past the 1-hour watchdog. The relaunch's plan
    # application settles it instead (_reconcile_render: killed only if the new plan prunes its trial).
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a"])

    fake = _FakeRender()
    calls = []
    changed = iter([True])  # relaunch 'a' once

    def _fake_study_steps(camp_name: str, study_name: str, render_proc):
        calls.append((camp_name, render_proc, fake.waited))
        render_proc = yield fake  # its one trial has ended, the trial's render in flight
        return "complete", render_proc

    monkeypatch.setattr(cr, "_study_steps", _fake_study_steps)
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: next(changed, False))
    monkeypatch.setattr(cr, "_settle_render", lambda render_proc: None)
    cr.main()

    # the relaunch of 'a' received its own render still running; the drain came only once the queue ran dry
    assert calls == [("a", None, False), ("a", fake, False)]
    assert fake.waited


def test_run_study_holds_a_campaign_to_its_gpus_unless_allow_mixed_gpus(tmp_path, monkeypatch) -> None:
    # through a launch: a campaign's GPUs -- their type and count -- go on record with its first launch, on the
    # campaign's file, the study's and the phase's, and a relaunch from an allocation with others is refused before
    # any trial runs. With allow-mixed-gpus on it goes ahead: the trials left are run on the GPUs at hand, which go
    # on each of the three records next to those already there
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    spec = dict(n_trials_refine=None, trainval=False, datasets=("cub",),
                ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, n_trials_screen=1, **spec)
    _set_gpus(monkeypatch, "gpu-a", 2)
    cr.run_study(_CAMP, "cmp_gpu", None)
    n_first = len(scheduled)
    dpath_study = tmp_path / _CAMP / "_study" / "cmp_gpu"
    on_record = lambda: [json.loads(fpath.read_text())["gpus"] for fpath in (
        tmp_path / _CAMP / "camp_metadata.json", dpath_study / "study_metadata.json", dpath_study / "_phase" / "screen" / "phase_metadata.json")]
    assert on_record() == [[["gpu-a", 2]]] * 3

    _set_allow_mixed_gpus(monkeypatch, False)
    _set_study(monkeypatch, n_trials_screen=2, **spec)  # a seed added: a trial is left to run
    for gpu, n_gpus in (("gpu-a", 1), ("gpu-b", 2)):  # another count, another type
        _set_gpus(monkeypatch, gpu, n_gpus)
        with pytest.raises(SystemExit, match=f"campaign '{_CAMP}' has run on 2 x gpu-a, and this session has {n_gpus} x {gpu}"):
            cr.run_study(_CAMP, "cmp_gpu", None)
    assert len(scheduled) == n_first and on_record() == [[["gpu-a", 2]]] * 3

    _set_allow_mixed_gpus(monkeypatch, True)
    _set_gpus(monkeypatch, "gpu-b", 1)
    cr.run_study(_CAMP, "cmp_gpu", None)
    assert len(scheduled) == n_first + 1 and on_record() == [[["gpu-a", 2], ["gpu-b", 1]]] * 3


def _study_table_fpaths(dpath_phase: Path, dataset: str, arm: str, regimes=_REGIMES_ON) -> list[Path]:
    dpath_dataset = dpath_phase / "_dataset" / dataset
    fpaths = []
    for regime in regimes:
        fpaths.append(regime_path(dpath_dataset / "_arm" / arm / "arm_summary" / "performance", regime, "scores", ".png"))
        fpaths.append(regime_path(dpath_dataset / "dataset_summary" / "performance", regime, "scores", ".png"))
        for kind in ("armcoords", "arms"):
            fpaths.append(fpath_workbook(dpath_phase, kind, regime))
    return fpaths


@pytest.mark.parametrize("interrupted", [False, True])
def test_run_study_renders_tables_at_exit(tmp_path, monkeypatch, interrupted: bool) -> None:
    # trials render each stats level only when a seed completes across that level's cycle, so the runner
    # renders every level once on the way out -- covering a study that ends mid-cycle, whether it ran
    # to the end (a trial that never succeeds) or was interrupted
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch, hardware={"max-retries": 0, "use-img-cache": False})

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        if interrupted:
            raise KeyboardInterrupt
        raise RuntimeError("trial died")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    completed, _ = cr.run_study(_CAMP, "cmp_render", None)

    # an interrupted run reports False so the campaign queue stops instead of launching the next entry
    assert completed is (not interrupted)
    # no trial ever completed, so the tables are empty -- the point is that they were written at all
    for fpath in _study_table_fpaths(tmp_path / _CAMP / "_study" / "cmp_render" / "_phase" / "screen", "cub", "sp"):
        assert fpath.exists(), fpath
    # ... and only for the eval regimes reporting.eval has in play
    for fpath in _study_table_fpaths(tmp_path / _CAMP / "_study" / "cmp_render" / "_phase" / "screen", "cub", "sp", regimes=_REGIMES_OFF):
        assert not fpath.exists(), fpath


def test_run_study_del_base_eval_cache_campaign_deletes_only_at_the_campaigns_creation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache", "root": tmp_path / "root"})
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del-base-eval-cache": "campaign"}})

    dpath_cache = tmp_path / "root" / "base_eval_cache"
    dpath_cache.mkdir(parents=True)
    (dpath_cache / "combo.pkl").touch()

    seen_at_launch = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        seen_at_launch.append(dpath_cache.exists())
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_delc", None)
    assert seen_at_launch == [False]  # the campaign's first launch: cache deleted before the trial ran

    # a relaunch of the existing study is not a new beginning: the cache survives it
    dpath_cache.mkdir(parents=True)
    (dpath_cache / "combo.pkl").touch()
    cr.run_study(_CAMP, "cmp_delc", None)
    assert (dpath_cache / "combo.pkl").exists()


def test_run_study_del_base_eval_cache_campaign_survives_the_campaigns_other_studies(tmp_path, monkeypatch) -> None:
    # 'campaign' fires once per CAMPAIGN -- at the first launch of its first study (no camp_metadata.json yet). The
    # first launch of another study of it is no new beginning: its trials find the cache the campaign's own trials
    # built. Another campaign's first launch is one
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache", "root": tmp_path / "root"})
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del-base-eval-cache": "campaign"}})

    dpath_cache = tmp_path / "root" / "base_eval_cache"
    dpath_cache.mkdir(parents=True)
    (dpath_cache / "combo.pkl").touch()

    seen_at_launch = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        # record whether the cache survived to this trial's launch, then rebuild it the way the
        # trial's base eval would
        seen_at_launch.append((cfg_dict["campaign"], cfg_dict["study"], dpath_cache.exists()))
        dpath_cache.mkdir(parents=True, exist_ok=True)
        (dpath_cache / "combo.pkl").touch()
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_delc_one", None)
    cr.run_study(_CAMP, "cmp_delc_two", None)
    cr.run_study("grp_other", "cmp_delc_one", None)

    assert seen_at_launch == [(_CAMP, "cmp_delc_one", False), (_CAMP, "cmp_delc_two", True), ("grp_other", "cmp_delc_one", False)]


def test_run_study_freezes_the_config_once_per_campaign(tmp_path, monkeypatch) -> None:
    # the config is frozen at the CAMPAIGN's launch -- the first launch of any of its studies -- into
    # CAMP/camp_baseline_config.json, which every study of the campaign cuts its own snapshot from from then on: one
    # launched (or added) after the live config yamls have moved on still trains under the campaign's
    # snapshot. Another campaign freezes its own
    real_loader = cr._load_or_build_campaign_config
    _setup_completing_study(tmp_path, monkeypatch)
    live = cr._load_or_build_campaign_config(_CAMP)  # the stand-in snapshot: here, what the live yamls hold
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", real_loader)
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})

    def _live_config(n_epochs: int) -> None:
        monkeypatch.setattr(cr, "load_train_config_dict", lambda: {**live["train"], "general": {"n-epochs": n_epochs}})
        for key, loader in (("hardware", "load_hardware_config_dict"), ("manifold_viz", "load_manifold_viz_config_dict"),
                            ("model_specific", "load_model_specific_config_dict"), ("dataset_specific", "load_dataset_specific_config_dict"),
                            ("reporting", "load_reporting_config_dict"),
                            ("dev", "load_dev_config_dict"), ("htargs", "load_htargs_config_dict"), ("aliases", "load_aliases_config_dict")):
            monkeypatch.setattr(cr, loader, lambda key=key: live[key])

    fake_ok, trained_under = cr._run_trial_subprocess, []

    def _record(cfg_dict: dict, spare_render_pid=None):
        trained_under.append((cfg_dict["campaign"], cfg_dict["study"], cfg_dict["general"]["n-epochs"]))
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _record)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)

    _live_config(n_epochs=5)
    cr.run_study(_CAMP, "cmp_frozen_one", None)
    _live_config(n_epochs=9)  # the live config moves on
    cr.run_study(_CAMP, "cmp_frozen_two", None)  # another study of the campaign, launched after that
    cr.run_study("grp_other", "cmp_frozen_one", None)

    assert trained_under == [(_CAMP, "cmp_frozen_one", 5), (_CAMP, "cmp_frozen_two", 5), ("grp_other", "cmp_frozen_one", 9)]
    assert json.loads((tmp_path / _CAMP / "camp_baseline_config.json").read_text())["frozen"]["train"]["general"]["n-epochs"] == 5
    assert json.loads((tmp_path / "grp_other" / "camp_baseline_config.json").read_text())["frozen"]["train"]["general"]["n-epochs"] == 9
    # each study's own snapshot is its campaign's, whatever the live yamls read when it was launched
    study_snapshots = {fpath.relative_to(tmp_path).parts[::2]: json.loads(fpath.read_text())["frozen"]["train"]["general"]["n-epochs"]
                       for fpath in tmp_path.glob("*/_study/*/study_baseline_config.json")}
    assert study_snapshots == {(_CAMP, "cmp_frozen_one"): 5, (_CAMP, "cmp_frozen_two"): 5, ("grp_other", "cmp_frozen_one"): 9}


def test_run_study_study_level_overrides_take_priority_over_the_campaigns(tmp_path, monkeypatch) -> None:
    # one param per override level, each also set by the campaign's baseline overrides (config/campaigns/CAMP/
    # _baseline_overrides.yaml): where a study sets the param too -- in its baseline-overrides, an arm or a coord --
    # the study's value is the trial's; the campaign's holds only where no study-level override reaches. The
    # campaign's overrides are frozen into CAMP/camp_baseline_config.json, the study's baseline-overrides on top of
    # them into STUDY/study_baseline_config.json; the arm's and coord's stay per trial (overrides.json)
    real_loader = cr._load_or_build_campaign_config
    _setup_completing_study(tmp_path, monkeypatch)
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", real_loader)
    levels = {level: f"general.p-{level}" for level in ("camp", "base", "arm", "coord")}  # level -> the param it sets
    get = lambda cfg, param: cfg["general"][param.removeprefix("general.")]
    _stub_config_files(monkeypatch, train={"general": {param.removeprefix("general."): "file" for param in levels.values()},
                                           "operational": {"dev": False, "del-base-eval-cache": None}},
                       hardware={"max-retries": 2, "use-img-cache": False}, htargs={})
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {param: "camp" for param in levels.values()})
    fake_ok, trained_under = cr._run_trial_subprocess, []

    def _record(cfg_dict: dict, spare_render_pid=None):
        trained_under.append({level: get(cfg_dict, param) for level, param in levels.items()})
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _record)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
               baseline_overrides=[{levels["base"]: "base"}], ablation_arms=[[{levels["arm"]: "arm", "name": "a"}]],
               hpo_coords=[{levels["coord"]: ["coord"]}])
    cr.run_study(_CAMP, "cmp_priority", None)

    assert trained_under == [{"camp": "camp", "base": "base", "arm": "arm", "coord": "coord"}]
    frozen = lambda fpath: {level: get(json.loads(fpath.read_text())["frozen"]["train"], param) for level, param in levels.items()}
    assert frozen(tmp_path / _CAMP / "camp_baseline_config.json") == {level: "camp" for level in levels}
    dpath_study = tmp_path / _CAMP / "_study" / "cmp_priority"
    assert frozen(dpath_study / "study_baseline_config.json") == {"camp": "camp", "base": "base", "arm": "camp", "coord": "camp"}
    record = lambda fpath: json.loads(fpath.read_text())["frozen"]["baseline_overrides"]  # the campaign's, the study's laid over them
    assert record(tmp_path / _CAMP / "camp_baseline_config.json") == {param: "camp" for param in levels.values()}
    assert record(dpath_study / "study_baseline_config.json") == {**{param: "camp" for param in levels.values()}, levels["base"]: "base"}
    (fpath_overrides,) = dpath_study.glob("_phase/screen/_dataset/cub/_arm/a/_coord/*/overrides.json")
    assert json.loads(fpath_overrides.read_text()) == {"arm": {levels["arm"]: "arm"}, "coord": {levels["coord"]: "coord"}}


def test_run_study_freezes_the_studys_baseline_overrides_at_its_first_launch(tmp_path, monkeypatch) -> None:
    # a study's baseline-overrides go into STUDY/study_baseline_config.json at its first launch, and every trial of
    # the study is built from that file: baseline-overrides edited in the yaml afterwards -- while it runs or before
    # a relaunch -- reach neither the trials added since nor the file. Another study of the campaign freezes its own
    _setup_completing_study(tmp_path, monkeypatch)
    fake_ok, trained_under = cr._run_trial_subprocess, []

    def _record(cfg_dict: dict, spare_render_pid=None):
        trained_under.append((cfg_dict["study"], cfg_dict["seed"], cfg_dict["loss"]["sim"]))
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _record)
    study = dict(n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)

    _set_study(monkeypatch, n_trials_screen=1, baseline_overrides=[{"loss.sim": "first"}], **study)
    cr.run_study(_CAMP, "cmp_base_one", None)
    _set_study(monkeypatch, n_trials_screen=2, baseline_overrides=[{"loss.sim": "edited"}], **study)  # a seed added, the baseline edited
    cr.run_study(_CAMP, "cmp_base_one", None)
    cr.run_study(_CAMP, "cmp_base_two", None)

    assert trained_under == [("cmp_base_one", 42, "first"), ("cmp_base_one", 43, "first"),
                             ("cmp_base_two", 42, "edited"), ("cmp_base_two", 43, "edited")]
    frozen = lambda study_name: json.loads((tmp_path / _CAMP / "_study" / study_name / "study_baseline_config.json").read_text())["frozen"]["train"]["loss"]["sim"]
    assert (frozen("cmp_base_one"), frozen("cmp_base_two")) == ("first", "edited")


def test_run_study_del_base_eval_cache_trial_deletes_before_each_trial(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache", "root": tmp_path / "root"})
    _stub_campaign_config(monkeypatch, train_extra={"operational": {"dev": False, "del-base-eval-cache": "trial"}})

    dpath_cache = tmp_path / "root" / "base_eval_cache"
    dpath_cache.mkdir(parents=True)
    (dpath_cache / "combo.pkl").touch()

    seen_at_launch = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        # record whether the cache survived to this trial's launch, then rebuild it the way the
        # trial's base eval would
        seen_at_launch.append(dpath_cache.exists())
        dpath_cache.mkdir(parents=True)
        (dpath_cache / "combo.pkl").touch()
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=2, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_delt", None)

    assert seen_at_launch == [False, False]  # deleted before every trial, not just the first
    assert (dpath_cache / "combo.pkl").exists()  # the last trial's rebuild is left in place


def test_run_study_retries_then_fails_trial_without_progress(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    dpath_trial = tmp_path / _CAMP / "_study" / "cmp_fail" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"

    # every attempt crashes without ever writing a checkpoint (no forward progress), so the runner retries
    # up to the no-progress cap and then gives up, leaving the trial incomplete with an error.log.
    # each attempt fails a different way (vram, ram, other) to exercise the crash classifier end-to-end
    crash_stderrs = [
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB",
        "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: Signal 9 (SIGKILL) received by PID 12345",
        "boom",
    ]
    calls = []
    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append((cfg_dict["arm"], cfg_dict["coord"], cfg_dict["dataset"], cfg_dict["seed"]))
        dpath_trial.mkdir(parents=True, exist_ok=True)
        with open(dpath_trial / "trial_metadata.json", "w") as f:
            json.dump({"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr=crash_stderrs[len(calls) - 1])

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_fail", None)

    # one initial attempt + max_retries (2, from the injected hardware config) no-progress resume attempts
    assert len(calls) == 2 + 1
    with open(dpath_trial / "trial_metadata.json") as f:
        assert json.load(f)["complete"] is False
    # the fatal error.log carries the aggregate failure= label (vram + ram + other crashes -> Mixed),
    # which the manifest surfaces on the Failed line
    assert "failure=Mixed" in (dpath_trial / "error.log").read_text()
    assert "--- Mixed" in (tmp_path / _CAMP / "_study" / "cmp_fail" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")
    # every crash (all three, at the same 200k checkpoint) also lands its own file under errors/
    assert sorted(p.name for p in (dpath_trial / "errors").iterdir()) == [
        "error-200000-0.log", "error-200000-1.log", "error-200000-2.log",
    ]
    # all three crashes are tallied at the study level, bucketed by cause (that file is never rewritten
    # by the mock); the mock rewrites trial_metadata fresh each attempt, so the trial-level counter
    # reflects only the last one (an 'other' crash)
    with open(tmp_path / _CAMP / "_study" / "cmp_fail" / "_phase" / "screen" / "phase_metadata.json") as f:
        assert json.load(f)["n_crashes"] == {"ram": 1, "vram": 1, "other": 1}
    with open(dpath_trial / "trial_metadata.json") as f:
        assert json.load(f)["n_crashes"] == {"ram": 0, "vram": 0, "other": 1}


def test_bump_crash_counts_reaches_coord_metadata(tmp_path) -> None:
    # the coord-level counter (coord_metadata.json, the trial dir's parent) is bumped alongside the trial's
    # and the study's, and only when it exists (a crash can precede the subprocess writing it)
    dpath_phase = tmp_path / _CAMP / "_study" / "cmp" / "_phase" / "screen"
    dpath_trial = dpath_phase / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    (dpath_phase / "phase_metadata.json").write_text(json.dumps({"n_crashes": {"ram": 0, "vram": 0, "other": 0}}))

    cr._bump_crash_counts(dpath_trial, dpath_phase, "vram")
    assert json.loads((dpath_phase / "phase_metadata.json").read_text())["n_crashes"] == {"ram": 0, "vram": 1, "other": 0}

    (dpath_trial.parents[1] / "coord_metadata.json").write_text(json.dumps({"n_crashes": {"ram": 0, "vram": 0, "other": 0}}))
    cr._bump_crash_counts(dpath_trial, dpath_phase, "ram")
    assert json.loads((dpath_trial.parents[1] / "coord_metadata.json").read_text())["n_crashes"] == {"ram": 1, "vram": 0, "other": 0}
    assert json.loads((dpath_phase / "phase_metadata.json").read_text())["n_crashes"] == {"ram": 1, "vram": 1, "other": 0}


def test_run_study_invalid_config_fails_at_kickoff(tmp_path, monkeypatch) -> None:
    # an arm x coord whose effective TrainConfig fails validation kills the study at kickoff, with the
    # failing combination named -- no trial is ever launched
    scheduled = _setup_completing_study(tmp_path, monkeypatch)

    def _fake_get_config_train(cfg_dict):
        if cfg_dict["arm"] == "bad":
            raise ValueError("general.batch-size (1024) must be an exact multiple of world_size (2) x hardware.loss-chunk-size (1024)")

    monkeypatch.setattr(cr, "get_config_train", _fake_get_config_train)

    with pytest.raises(ValueError, match="invalid config for arm 'bad' / coord 'base' on dataset 'cub'"):
        _set_study(
            monkeypatch,
            n_trials_screen=1, n_trials_refine=None, trainval=False,
            datasets=("cub",),
            ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "mp", "name": "bad"}]],
            hpo_coords=_BASE_COORD,
        )
        cr.run_study(_CAMP, "cmp_badcfg", None)
    assert scheduled == []


def test_classify_crash_buckets() -> None:
    def cpe(stderr):
        return subprocess.CalledProcessError(1, ["torchrun"], stderr=stderr)

    assert cr._classify_crash(cpe("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB")) == "vram"
    assert cr._classify_crash(cpe("Signal 9 (SIGKILL) received by PID 12345")) == "ram"
    assert cr._classify_crash(cpe("RuntimeError: DataLoader worker (pid 123) is killed by signal: Killed.")) == "ram"
    # a CUDA OOM's teardown can drag SIGKILL noise into stderr -- the root cause wins
    assert cr._classify_crash(cpe("CUDA out of memory\nSignal 9 (SIGKILL) received by PID 12345")) == "vram"
    assert cr._classify_crash(cpe("boom")) == "other"
    assert cr._classify_crash(RuntimeError("crashed before the subprocess produced stderr")) == "other"


def test_run_study_retries_recover_across_flakes_that_make_progress(tmp_path, monkeypatch) -> None:
    # a trial that flakes repeatedly but advances its checkpoint each time is resumed indefinitely: the
    # no-progress counter resets on every forward step, so more flakes than the cap still recover.
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    dpath_trial = tmp_path / _CAMP / "_study" / "cmp_flaky" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"
    dpath_chkpt = dpath_trial / "chkpts" / "in_progress"

    # flake on max_retries+1 attempts (more than the no-progress cap of 2 injected above), but advance the
    # checkpoint before each crash; succeed on the next. Each flake made progress, so none count as stalled.
    n_flakes = 2 + 1
    calls = {"n": 0}
    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls["n"] += 1
        _commit_gen(dpath_chkpt, calls["n"], n_examps_seen=calls["n"] * 1000)  # a newer checkpoint, further along = progress
        with open(dpath_trial / "trial_metadata.json", "w") as f:
            json.dump({"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        if calls["n"] <= n_flakes:
            raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_flaky", None)

    assert calls["n"] == n_flakes + 1  # every progressing flake was retried; final attempt completed
    with open(dpath_trial / "trial_metadata.json") as f:
        assert json.load(f)["complete"] is True
    assert not dpath_chkpt.exists()  # chkpts/in_progress removed on success
    assert not (dpath_trial / "error.log").exists()
    with open(tmp_path / _CAMP / "_study" / "cmp_flaky" / "_phase" / "screen" / "phase_metadata.json") as f:
        assert json.load(f)["n_crashes"] == {"ram": 0, "vram": 0, "other": n_flakes}  # each recovered flake is counted at the study level


_TRIAL_METADATA = {"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "3661.0"},
                   "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}


def _two_trial_study(tmp_path, monkeypatch, study_name) -> Path:
    """Wire a study of two trials, the same arm / coord / seed on cub then leps, over tmp_path; returns the
    FIRST trial's dir (cub)."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)
    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    return tmp_path / _CAMP / "_study" / study_name / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"


def _enospc(*args, **kwargs):
    raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


def test_run_study_records_completion_before_deleting_the_checkpoints(tmp_path, monkeypatch) -> None:
    # the order that makes the window between the two harmless: a trial is recorded complete FIRST and only then
    # loses its recovery checkpoints, so a run that dies in between leaves a completed trial with stale checkpoints
    # (cleared at the next launch) -- never an unfinished-looking one with nothing to resume from
    dpath_trial = _two_trial_study(tmp_path, monkeypatch, "cmp_order")

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        d = _dpath_trial(tmp_path, cfg_dict)
        _commit_gen(d / "chkpts" / "in_progress", 1, n_examps_seen=200_000)
        save_json(_TRIAL_METADATA, d / "trial_metadata.json")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    complete_at_deletion = []
    rmtree = cr.shutil.rmtree

    def _spying_rmtree(path, *args, **kwargs):
        if Path(path).name == "chkpts":
            complete_at_deletion.append(json.loads((Path(path).parent / "trial_metadata.json").read_text())["complete"])
        rmtree(path, *args, **kwargs)

    monkeypatch.setattr(cr.shutil, "rmtree", _spying_rmtree)
    cr.run_study(_CAMP, "cmp_order", None)

    assert complete_at_deletion == [True, True]
    assert not (dpath_trial / "chkpts").exists()


def test_run_study_failed_cleanup_does_not_restart_the_completed_trial(tmp_path, monkeypatch, capsys) -> None:
    # the checkpoints of a finished trial can't be deleted (storage trouble): the trial is complete all the same --
    # it is not retried, not failed, and the study goes on; the next launch skips it and retries the deletion
    dpath_trial = _two_trial_study(tmp_path, monkeypatch, "cmp_cleanup")
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        d = _dpath_trial(tmp_path, cfg_dict)
        _commit_gen(d / "chkpts" / "in_progress", 1, n_examps_seen=200_000)
        save_json(_TRIAL_METADATA, d / "trial_metadata.json")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    rmtree = cr.shutil.rmtree

    def _failing_rmtree(path, *args, **kwargs):
        if Path(path) == dpath_trial / "chkpts":
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cr.shutil, "rmtree", _failing_rmtree)
        completed, _ = cr.run_study(_CAMP, "cmp_cleanup", None)

    assert completed is True and calls == ["cub", "leps"]  # ran once, and the study moved on to the next trial
    assert json.loads((dpath_trial / "trial_metadata.json").read_text())["complete"] is True
    assert (dpath_trial / "chkpts").exists() and not (dpath_trial / "error.log").exists()
    assert "could not delete" in capsys.readouterr().out
    manifest = (tmp_path / _CAMP / "_study" / "cmp_cleanup" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")
    assert "\u2705 Completed:\ncub/sp/base/1" in manifest

    cr.run_study(_CAMP, "cmp_cleanup", None)  # the relaunch: storage is back

    assert calls == ["cub", "leps"]  # nothing rerun
    assert not (dpath_trial / "chkpts").exists()


@pytest.mark.parametrize("logging_fails", [False, True])
def test_run_study_halts_on_a_full_disk_without_retrying(tmp_path, monkeypatch, logging_fails) -> None:
    # the trial dies on a confirmed full disk (its storage marker on stderr): no retry -- none can succeed -- no
    # failure recorded against the trial, no further trial launched; the run ends with the storage exit code and
    # the trial's last committed checkpoint is still its resume point. All of it holds when the crash log can't be
    # written either, the disk being full for the runner too.
    dpath_trial = _two_trial_study(tmp_path, monkeypatch, "cmp_full")
    dpath_chkpt = dpath_trial / "chkpts" / "in_progress"
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        _commit_gen(dpath_chkpt, 1, n_examps_seen=200_000)
        save_json(_TRIAL_METADATA, dpath_trial / "trial_metadata.json")
        chkpt.dpath_gen(dpath_chkpt, 2).mkdir()  # the checkpoint the disk filled under
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr=(
            "Traceback (most recent call last):\nOSError: [Errno 28] No space left on device\n" + stop.MARKER_STORAGE + "\n"))

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    if logging_fails:
        monkeypatch.setattr(cr, "_log_crash", _enospc)

    with pytest.raises(SystemExit) as exc:
        cr.run_study(_CAMP, "cmp_full", None)

    assert exc.value.code == stop.EXIT_STORAGE
    assert calls == ["cub"]  # one attempt: not retried, and the leps trial never launched
    assert chkpt.resume_point(dpath_chkpt) == (dpath_chkpt / "gen-000001", 1)
    metadata = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert metadata["complete"] is False and not (dpath_trial / "error.log").exists()  # neither complete nor failed for good
    assert (dpath_trial / "errors").exists() is not logging_fails


def test_run_study_stops_retrying_when_logging_a_crash_hits_a_full_disk(tmp_path, monkeypatch) -> None:
    # an ordinary crash, but the disk is full by the time the runner logs it: the storage error leaves the retry
    # loop as it is (main turns it into the storage exit code) instead of being retried as one more trial crash
    _two_trial_study(tmp_path, monkeypatch, "cmp_full_log")
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    monkeypatch.setattr(cr, "_log_crash", _enospc)

    with pytest.raises(OSError) as exc:
        cr.run_study(_CAMP, "cmp_full_log", None)

    assert exc.value.errno == errno.ENOSPC and calls == ["cub"]


def test_main_exits_with_the_storage_code_on_a_full_disk_of_its_own(tmp_path, monkeypatch, capsys) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a"])
    monkeypatch.setattr(cr, "_study_steps", _enospc)

    with pytest.raises(SystemExit) as exc:
        cr.main()

    assert exc.value.code == stop.EXIT_STORAGE
    assert stop.MARKER_STORAGE in capsys.readouterr().err


def test_halt_code_reads_the_trial_markers() -> None:
    def cpe(stderr):
        return subprocess.CalledProcessError(1, ["torchrun"], stderr=stderr)

    assert cr._halt_code(cpe(f"...\n{stop.MARKER_STOPPED}\nChildFailedError: exitcode  : 75")) == stop.EXIT_STOPPED
    assert cr._halt_code(cpe(f"OSError: [Errno 122] Disk quota exceeded\n{stop.MARKER_STORAGE}\n")) == stop.EXIT_STORAGE
    assert cr._halt_code(OSError(errno.EDQUOT, os.strerror(errno.EDQUOT))) == stop.EXIT_STORAGE  # the runner's own, launching the trial
    # a crash is a crash: the words alone -- a traceback that merely mentions the disk -- confirm nothing
    assert cr._halt_code(cpe("OSError: [Errno 28] No space left on device")) is None
    assert cr._halt_code(cpe("boom")) is None
    assert cr._halt_code(cpe(None)) is None
    assert cr._halt_code(RuntimeError("crashed before the subprocess produced stderr")) is None


def test_run_study_checkpointed_stop_is_neither_completion_nor_failure(tmp_path, monkeypatch) -> None:
    # a requested stop (utils.stop): the trial checkpoints, says so (its stop marker) and exits. The run ends with
    # the stop exit code; the trial is not marked complete, not counted as crashed, not logged as failed and not
    # retried, its checkpoint stays for the next launch to resume, and no further trial is launched
    dpath_trial = _two_trial_study(tmp_path, monkeypatch, "cmp_stop")
    dpath_phase = tmp_path / _CAMP / "_study" / "cmp_stop" / "_phase" / "screen"
    dpath_chkpt = dpath_trial / "chkpts" / "in_progress"
    monkeypatch.setenv(stop.ENV_STOP_FILE, str(tmp_path / "stop"))
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        _commit_gen(dpath_chkpt, 1, n_examps_seen=200_000)
        save_json(_TRIAL_METADATA, dpath_trial / "trial_metadata.json")
        (tmp_path / "stop").touch()  # the request arrives mid-trial...
        _commit_gen(dpath_chkpt, 2, n_examps_seen=260_000)  # ...and the trial checkpoints where it is
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr=f"{stop.MARKER_STOPPED}\nChildFailedError: exitcode  : 75")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    with pytest.raises(SystemExit) as exc:
        cr.run_study(_CAMP, "cmp_stop", None)

    assert exc.value.code == stop.EXIT_STOPPED
    assert calls == ["cub"]
    metadata = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert metadata["complete"] is False and metadata["n_crashes"] == {"ram": 0, "vram": 0, "other": 0}
    assert not (dpath_trial / "error.log").exists() and not (dpath_trial / "errors").exists()
    assert json.loads((dpath_phase / "phase_metadata.json").read_text())["n_crashes"] == {"ram": 0, "vram": 0, "other": 0}
    assert chkpt.resume_point(dpath_chkpt) == (dpath_chkpt / "gen-000002", 2)
    assert (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8") == (
        "\u274c Failed:\n"
        "\n"
        "\u2705 Completed:\n"
        "\n"
        "\U0001f3a8 Post-Render:\n"
        "\n"
        "\U0001f3c3 In Progress:\n"
        "\n"
        "\u23f3 Queued:\n"
        "cub/sp/base/1\n"
        "leps/sp/base/1\n"
    )

    # the next launch (the request gone) resumes that trial, where a stop left it, and runs the study out
    (tmp_path / "stop").unlink()

    def _fake_resumed_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        _dpath_trial(tmp_path, cfg_dict).mkdir(parents=True, exist_ok=True)
        save_json(_TRIAL_METADATA, _dpath_trial(tmp_path, cfg_dict) / "trial_metadata.json")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_resumed_trial_subprocess)
    completed, _ = cr.run_study(_CAMP, "cmp_stop", None)

    assert completed is True and calls == ["cub", "cub", "leps"]
    assert json.loads((dpath_trial / "trial_metadata.json").read_text())["complete"] is True


def test_run_study_launches_nothing_once_a_stop_is_requested(tmp_path, monkeypatch) -> None:
    # requested between trials (here: before the first): nothing is running, so there is nothing to checkpoint --
    # and nothing more is launched. Any number of requests is one stop.
    _two_trial_study(tmp_path, monkeypatch, "cmp_stop_idle")
    monkeypatch.setenv(stop.ENV_STOP_FILE, str(tmp_path / "stop"))
    (tmp_path / "stop").touch()
    (tmp_path / "stop").touch()
    monkeypatch.setattr(stop, "_signaled", True)
    calls = []
    monkeypatch.setattr(cr, "_run_trial_subprocess", lambda cfg_dict, spare_render_pid=None: calls.append(cfg_dict["dataset"]))

    with pytest.raises(SystemExit) as exc:
        cr.run_study(_CAMP, "cmp_stop_idle", None)

    assert exc.value.code == stop.EXIT_STOPPED and calls == []


def test_run_study_ignores_the_stop_file_unless_opted_in(tmp_path, monkeypatch) -> None:
    # default behavior: without BC_STOP_FILE in the environment nothing reads as a stop request
    _two_trial_study(tmp_path, monkeypatch, "cmp_stop_off")
    monkeypatch.delenv(stop.ENV_STOP_FILE, raising=False)
    monkeypatch.setattr(stop, "_signaled", True)
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    completed, _ = cr.run_study(_CAMP, "cmp_stop_off", None)

    assert completed is True and calls == ["cub", "leps"]


def test_run_study_does_not_retry_a_crash_while_a_stop_is_pending(tmp_path, monkeypatch) -> None:
    # the trial crashes instead of checkpointing while a stop is requested: it is a crash -- logged and counted, the
    # exit code a failure's, not the stop's -- but it is not relaunched: the run was asked to end
    dpath_trial = _two_trial_study(tmp_path, monkeypatch, "cmp_stop_crash")
    monkeypatch.setenv(stop.ENV_STOP_FILE, str(tmp_path / "stop"))
    calls = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        calls.append(cfg_dict["dataset"])
        dpath_trial.mkdir(parents=True, exist_ok=True)
        save_json(_TRIAL_METADATA, dpath_trial / "trial_metadata.json")
        (tmp_path / "stop").touch()
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    with pytest.raises(SystemExit) as exc:
        cr.run_study(_CAMP, "cmp_stop_crash", None)

    assert exc.value.code == 1 and calls == ["cub"]
    metadata = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert metadata["complete"] is False and metadata["n_crashes"] == {"ram": 0, "vram": 0, "other": 1}
    assert [p.name for p in (dpath_trial / "errors").iterdir()] == ["error-200000-0.log"]
    assert not (dpath_trial / "error.log").exists()  # retries not exhausted: not failed for good


def test_main_refuses_a_stop_file_whose_directory_does_not_exist(tmp_path, monkeypatch) -> None:
    # found out before anything is launched, not when a signalled stop can't be passed on to the trial
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a"])
    launched = []
    monkeypatch.setattr(cr, "_study_steps", lambda *args: launched.append(args))
    monkeypatch.setenv(stop.ENV_STOP_FILE, str(tmp_path / "no_such_dir" / "stop"))

    with pytest.raises(SystemExit, match="its directory does not exist"):
        cr.main()
    assert launched == []


def _crash_bumper(dpath_trial, dpath_phase, kind, n) -> None:
    for _ in range(n):
        cr._bump_crash_counts(dpath_trial, dpath_phase, kind)


def _checkpoint_stamper(dpath_phase, n) -> None:
    ArtifactManager.dpath_phase = dpath_phase
    for i in range(n):
        ArtifactManager.update_campaign_time()
        ArtifactManager.update_campaign_memory({"ram": ((i + 1) << 30, 512 << 30), "vram": ((i + 1) << 30, 141 << 30)})


def _reselector(dpath_trial, n) -> None:
    for i in range(n):
        with update_json(dpath_trial / "trial_metadata.json") as metadata:
            metadata["chkpt"] = {"sel": i, "best": i}
        with update_json(dpath_trial.parents[1] / "coord_metadata.json") as metadata:
            metadata["sel_chkpt"] = {"idx": i, "n_trials": 1, "mean_score": "0.5000"}


def _plan_recorder(dpath_phase, n) -> None:
    for i in range(n):
        with update_json(dpath_phase / "phase_metadata.json") as metadata:
            metadata["seeds"] = [42, 43 + i]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only: flock, fork")
def test_shared_metadata_loses_no_update_to_concurrent_writers(tmp_path) -> None:
    # every writer of the shared metadata at once, each in its own process: the runner counting crashes (two of
    # them, different causes), a trial process stamping its checkpoints (duration, last-seen, peak memory), a
    # reselection writing the trial's and the coord's picks, the runner recording a plan. Each file's whole
    # read-modify-write is one critical section under one lock, so every count is exact and every field survives.
    dpath_phase = tmp_path / _CAMP / "_study" / "cmp" / "_phase" / "screen"
    dpath_trial = dpath_phase / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    zeros = {"ram": 0, "vram": 0, "other": 0}
    stamps = {"datetime_start": "2020-01-01 00:00:00 CT", "datetime_last_seen": "2020-01-01 00:00:00 CT", "gpus": []}
    save_json(stamps, tmp_path / _CAMP / "camp_metadata.json")
    save_json({**stamps, "runner": "campaign_runner"}, dpath_phase.parents[1] / "study_metadata.json")
    save_json({**stamps, "duration": "0-00:00:00", "memory": {"ram": None, "vram": None}, "n_crashes": dict(zeros),
               "seeds": [42], "matrix": {"cub": {"sp": ["base"]}}}, dpath_phase / "phase_metadata.json")
    save_pickle({"last_updated": {os.environ[cr.ENV_SESSION]: time.time() - 3661.0}, "elapsed": 0.0}, dpath_phase / "time.pkl")
    save_json({"n_crashes": dict(zeros), "horizon": {"examps_per_epoch": 1_000}, "sel_chkpt": {}}, dpath_trial.parents[1] / "coord_metadata.json")
    save_json({**_TRIAL_METADATA, "chkpt": {"sel": None, "best": None}}, dpath_trial / "trial_metadata.json")

    n = 100
    ctx = multiprocessing.get_context("fork")
    procs = [
        ctx.Process(target=_crash_bumper, args=(dpath_trial, dpath_phase, "ram", n)),
        ctx.Process(target=_crash_bumper, args=(dpath_trial, dpath_phase, "other", n)),
        ctx.Process(target=_checkpoint_stamper, args=(dpath_phase, n)),
        ctx.Process(target=_reselector, args=(dpath_trial, n)),
        ctx.Process(target=_plan_recorder, args=(dpath_phase, n)),
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    assert [proc.exitcode for proc in procs] == [0] * len(procs)

    counts = {"ram": n, "vram": 0, "other": n}
    phase = json.loads((dpath_phase / "phase_metadata.json").read_text())
    assert phase["n_crashes"] == counts
    assert phase["seeds"] == [42, 43 + n - 1] and phase["matrix"] == {"cub": {"sp": ["base"]}}
    assert phase["memory"] == {"ram": f"{n}.0/512.0 GB", "vram": f"{n}.0/141.0 GB"}  # the running max, every reading in
    assert phase["duration"].startswith("0-01:01:") and phase["datetime_last_seen"] != stamps["datetime_last_seen"]
    assert len(phase["gpus"]) == 1  # the stamping session's, once
    assert load_pickle(dpath_phase / "time.pkl")["elapsed"] >= 3661.0
    coord = json.loads((dpath_trial.parents[1] / "coord_metadata.json").read_text())
    assert coord == {"n_crashes": counts, "horizon": {"examps_per_epoch": 1_000},
                     "sel_chkpt": {"idx": n - 1, "n_trials": 1, "mean_score": "0.5000"}}
    trial = json.loads((dpath_trial / "trial_metadata.json").read_text())
    assert trial == {**_TRIAL_METADATA, "n_crashes": counts, "chkpt": {"sel": n - 1, "best": n - 1}}
    for fpath in (tmp_path / _CAMP / "camp_metadata.json", dpath_phase.parents[1] / "study_metadata.json"):
        metadata = json.loads(fpath.read_text())
        assert metadata["datetime_start"] == stamps["datetime_start"] and metadata["datetime_last_seen"] != stamps["datetime_last_seen"]
        assert metadata["gpus"] == phase["gpus"]


def test_expand_combo_groups_raises_on_duplicate_names() -> None:
    with pytest.raises(ValueError, match="Duplicate ablation-arms name"):
        cr._expand_combo_groups(
            [
                [
                    {"loss.loss1.targ": "sp", "name": "dup"},
                    {"loss.loss1.targ": "phylo", "name": "dup"},
                ]
            ],
            "ablation-arms",
        )


def test_expand_combo_groups_rejects_empty_list() -> None:
    # zero combo groups would expand to one nameless member (an empty Cartesian product), whose dir
    # name would vanish from the artifact path
    with pytest.raises(ValueError, match="ablation-arms must list at least one combo group"):
        cr._expand_combo_groups([], "ablation-arms")


def test_expand_hpo_coords_crosses_the_variables_into_a_full_grid() -> None:
    # hpo-coords is a flat list of sweep variables, each one key assigned its list of values: the coords are their
    # Cartesian product, the first-listed variable varying slowest, each named by its (aliased) 'key--value' pairs in
    # the yaml's order -- floats reading like the YAML that declared them (7e-06 -> '7.0e-6') -- and carrying its
    # overrides in that order too. A one-value variable is pinned: in every coord's name and overrides. The alias
    # tables are the test's own (config/harness/aliases.yaml is retuned freely): a key and a value with an entry go
    # by it, one without passes through verbatim
    aliases = {"config": {"param": {"lr.init": "Rate", "loss.logits.scalars.scale.init": "Gain", "general.batch-size": "Batch"},
                          "param-value": {"lr.init": {2.0e-4: "fast"}, "general.batch-size": {2048: "big"}},
                          "universal-value": {}}}
    coords = cr._expand_hpo_coords([{"lr.init": [7.0e-6, 2.0e-4]}, {"loss.logits.scalars.scale.init": [10.0, 100.0]}, {"general.batch-size": [2048]}], aliases)
    assert [name for name, _ in coords] == [
        "Rate--7.0e-6_Gain--10.0_Batch--big", "Rate--7.0e-6_Gain--100.0_Batch--big", "Rate--fast_Gain--10.0_Batch--big", "Rate--fast_Gain--100.0_Batch--big",
    ]
    assert list(dict(coords)["Rate--fast_Gain--100.0_Batch--big"].items()) == [("lr.init", 2.0e-4), ("loss.logits.scalars.scale.init", 100.0), ("general.batch-size", 2048)]
    assert cr._expand_hpo_coords([{"loss.sim": ["cos", "geo"]}], aliases) == [("loss.sim--cos", {"loss.sim": "cos"}), ("loss.sim--geo", {"loss.sim": "geo"})]


def test_expand_hpo_coords_empty_list_is_the_base_coord() -> None:
    # no sweep variable: the one coord 'base', with no overrides -- a named dir for the no-HPO study's trials
    assert cr._expand_hpo_coords(_BASE_COORD) == [("base", {})]


def test_expand_hpo_coords_raises_on_duplicate_names() -> None:
    # a value listed twice would give two coords one name -- one dir
    with pytest.raises(ValueError, match="Duplicate hpo-coords name: LR--2e-5_loss.sim--cos"):
        cr._expand_hpo_coords([{"lr.init": [2.0e-5, 2.0e-5]}, {"loss.sim": ["cos"]}])


def test_expand_combo_groups_single_combo_group_unchanged() -> None:
    # one combo group -> members expand unchanged: names are not joined and payloads carry through as-is
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "name": "hp"},
                {"loss.loss1.targ": "sp", "name": "sp"},
            ]
        ],
        "ablation-arms",
    )
    assert members == [
        ("hp", {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo"}),
        ("sp", {"loss.loss1.targ": "sp"}),
    ]


def test_expand_combo_groups_derives_name_from_overrides_when_omitted() -> None:
    # an item without a 'name' is named by its overrides: 'key--value' pairs joined by '_', with
    # keys/values mapped through the alias tables (here the tests' own: _ALIASES) when an alias exists
    # (e.g. loss.blend.lambda -> Lambda, mp -> MP) and anything unaliased passing through verbatim
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo"},
                {"loss.loss1.targ": "mp"},
                {"loss.loss1.targ": "sp", "name": "sp"},
                {"loss.sim": "geo"},
            ]
        ],
        "ablation-arms",
    )
    assert members == [
        ("Lambda--0.3_Targ2--hp", {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo"}),
        ("Targ--MP", {"loss.loss1.targ": "mp"}),
        ("sp", {"loss.loss1.targ": "sp"}),
        ("loss.sim--geo", {"loss.sim": "geo"}),
    ]


def test_expand_combo_groups_universal_value_aliases() -> None:
    # True/False/None values map through the universal-value table (key-independent) -> T/F/N;
    # numeric values equal to a bool (0.0 == False, 1.0 == True) must NOT alias -- the lookup is
    # identity-guarded against Python's bool/int equality
    members = cr._expand_combo_groups(
        [
            [
                {"ht.shuffle": True, "general.chain-floor": None},
                {"ht.shuffle": False},
                {"loss.blend.lambda": 0.0},
                {"loss.blend.lambda": 1.0},
            ]
        ],
        "ablation-arms",
        aliases={"config": {"param": {"loss.blend.lambda": "Lambda"}, "param-value": {},
                            "universal-value": {True: "T", False: "F", None: "N"}}},
    )
    assert [name for name, _ in members] == [
        "ht.shuffle--T_general.chain-floor--N",
        "ht.shuffle--F",
        "Lambda--0.0",
        "Lambda--1.0",
    ]


def test_expand_combo_groups_combo_list_expands_item_and_appends_to_name() -> None:
    # a list-valued override is a combo list: the item expands to one member per list value, the
    # (aliased) 'key--value' pair appended to the explicit 'name'
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": [1024, 2048], "name": "hp"},
                {"loss.loss1.targ": "mp", "general.batch-size": [1024, 2048], "name": "mp"},
            ]
        ],
        "ablation-arms",
    )
    assert members == [
        ("hp_BS--1k", {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 1024}),
        ("hp_BS--2k", {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 2048}),
        ("mp_BS--1k", {"loss.loss1.targ": "mp", "general.batch-size": 1024}),
        ("mp_BS--2k", {"loss.loss1.targ": "mp", "general.batch-size": 2048}),
    ]


def test_fmt_name_value_floats_read_like_yaml() -> None:
    # nonzero floats below 1e-2 render in scientific notation with the shortest mantissa (a decimal point
    # kept, the exponent unpadded) -- including the 1e-4 .. 1e-2 band Python itself renders as decimals
    # (0.0002 -> '0.0002'), so an LR sweep reads uniformly; larger floats, zero, ints and strings pass
    # through str()
    assert fmt_name_value(2.0e-4) == "2.0e-4"
    assert fmt_name_value(7e-06) == "7.0e-6"
    assert fmt_name_value(1.131e-4) == "1.131e-4"
    assert fmt_name_value(2.828e-5) == "2.828e-5"
    assert fmt_name_value(1.0e-3) == "1.0e-3"
    assert fmt_name_value(-2.0e-4) == "-2.0e-4"
    assert fmt_name_value(0.01) == "0.01"
    assert fmt_name_value(0.05) == "0.05"
    assert fmt_name_value(0.3) == "0.3"
    assert fmt_name_value(0.0) == "0.0"
    assert fmt_name_value(2048) == "2048"
    assert fmt_name_value("sp") == "sp"


def test_expand_combo_groups_multiple_combo_lists_cross_within_item() -> None:
    # several combo lists in one item cross with each other, the last-listed key varying fastest;
    # scientific-notation floats read like the YAML that declared them (7e-06 -> '7.0e-6', 2.0e-4 ->
    # '2.0e-4' rather than Python's '0.0002')
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "general.batch-size": [1024, 2048], "lr.init": [7.0e-6, 2.0e-4], "name": "hp"},
            ]
        ],
        "ablation-arms",
    )
    assert [name for name, _ in members] == [
        "hp_BS--1k_LR--7.0e-6",
        "hp_BS--1k_LR--2e-4",
        "hp_BS--2k_LR--7.0e-6",
        "hp_BS--2k_LR--2e-4",
    ]
    assert dict(members)["hp_BS--2k_LR--2e-4"] == {"loss.blend.lambda": 0.3, "general.batch-size": 2048, "lr.init": 2.0e-4}


def test_expand_combo_groups_combo_list_in_unnamed_item_folds_into_derived_name() -> None:
    # in an unnamed item the expanded value is named like any other override, in declared position
    members = cr._expand_combo_groups([[{"loss.loss1.targ": "mp", "general.batch-size": [1024, 2048]}]], "ablation-arms")
    assert members == [
        ("Targ--MP_BS--1k", {"loss.loss1.targ": "mp", "general.batch-size": 1024}),
        ("Targ--MP_BS--2k", {"loss.loss1.targ": "mp", "general.batch-size": 2048}),
    ]


def test_expand_combo_groups_derived_and_explicit_names_join_across_combo_groups() -> None:
    # derived names compose with explicit ones the same way in the cross-combo-group join
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "name": "hp"},
                {"loss.loss1.targ": "mp"},
            ],
            [
                {"general.batch-size": 2048, "name": "2k"},
                {"general.batch-size": 1024},
            ],
        ],
        "ablation-arms",
    )

    assert len(members) == 4
    assert dict(members) == {
        "hp_2k": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 2048},
        "hp_BS--1k": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 1024},
        "Targ--MP_2k": {"loss.loss1.targ": "mp", "general.batch-size": 2048},
        "Targ--MP_BS--1k": {"loss.loss1.targ": "mp", "general.batch-size": 1024},
    }


def test_expand_combo_groups_cartesian_product_merges_and_joins_names() -> None:
    # two combo groups -> every cross-combo-group combination; payloads merge, names join with '_' in combo-group order
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "name": "hp"},
                {"loss.loss1.targ": "mp", "name": "mp"},
            ],
            [
                {"general.batch-size": 2048, "name": "2k"},
                {"general.batch-size": 1024, "name": "1k"},
            ],
        ],
        "ablation-arms",
    )

    assert len(members) == 4
    assert dict(members) == {
        "hp_2k": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 2048},
        "hp_1k": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "general.batch-size": 1024},
        "mp_2k": {"loss.loss1.targ": "mp", "general.batch-size": 2048},
        "mp_1k": {"loss.loss1.targ": "mp", "general.batch-size": 1024},
    }


def test_expand_combo_groups_generalizes_to_three_combo_groups() -> None:
    members = cr._expand_combo_groups(
        [
            [{"a": 1, "name": "x"}, {"a": 2, "name": "y"}],
            [{"b": 1, "name": "p"}, {"b": 2, "name": "q"}],
            [{"c": 1, "name": "m"}, {"c": 2, "name": "n"}],
        ],
        "ablation-arms",
    )

    assert len(members) == 8
    assert {name for name, _ in members} == {
        "x_p_m", "x_p_n", "x_q_m", "x_q_n",
        "y_p_m", "y_p_n", "y_q_m", "y_q_n",
    }
    assert dict(members)["y_q_n"] == {"a": 2, "b": 2, "c": 2}


def test_expand_combo_groups_raises_on_cross_combo_group_key_collision() -> None:
    # the same override key appears in two combo groups -> two values would fight to define it when merged
    with pytest.raises(ValueError, match="ablation-arms key.*collide between combo groups"):
        cr._expand_combo_groups(
            [
                [
                    {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "name": "hp"},
                    {"loss.loss1.targ": "mp", "name": "mp"},
                ],
                [
                    {"loss.blend.lambda": 0.4, "loss.loss2.targ": "phylo", "name": "hp4"},
                    {"loss.loss1.targ": "mp", "name": "sw2"},
                ],
            ],
            "ablation-arms",
        )


def test_expand_matrix_raises_on_arm_coord_key_collision() -> None:
    # arms and coords are one override space: a key in an arm combo group that is also a coord variable collides
    # exactly like one shared between two combo groups of the arms' list
    with pytest.raises(ValueError, match=r"general\.batch-size.*appear in both ablation-arms and hpo-coords"):
        cr._expand_matrix(
            [[{"loss.loss1.targ": "mp", "general.batch-size": 2048, "name": "mp"}]],
            [{"general.batch-size": [1024, 2048]}],
        )
    arms, coords = cr._expand_matrix(
        [[{"loss.loss1.targ": "mp", "name": "mp"}, {"loss.loss1.targ": "sp", "name": "sp"}]],
        [{"general.batch-size": [1024, 2048]}],
    )
    assert arms == [("mp", {"loss.loss1.targ": "mp"}), ("sp", {"loss.loss1.targ": "sp"})]
    assert coords == [("BS--1k", {"general.batch-size": 1024}), ("BS--2k", {"general.batch-size": 2048})]


def test_expand_combo_groups_null_name_skips_component() -> None:
    # an item with an explicit `name: null` contributes no name component; the override still applies,
    # so the member is named by the other combo groups alone (e.g. 'hp' x null -> 'hp')
    members = cr._expand_combo_groups(
        [
            [
                {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "name": "hp"},
                {"loss.loss1.targ": "mp", "name": "mp"},
            ],
            [
                {"loss.wting.cls-imb.inv-freq-gamma": 0.5, "name": "if"},
                {"loss.wting.cls-imb.class-bal-beta": 0.9, "name": None},
            ],
        ],
        "ablation-arms",
    )
    assert dict(members) == {
        "hp_if": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "loss.wting.cls-imb.inv-freq-gamma": 0.5},
        "hp": {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo", "loss.wting.cls-imb.class-bal-beta": 0.9},
        "mp_if": {"loss.loss1.targ": "mp", "loss.wting.cls-imb.inv-freq-gamma": 0.5},
        "mp": {"loss.loss1.targ": "mp", "loss.wting.cls-imb.class-bal-beta": 0.9},
    }


def test_expand_combo_groups_raises_on_multiple_null_names_in_group() -> None:
    # two null-named items in one combo group would give two members the same joined name
    with pytest.raises(ValueError, match="at most one item per combo group may set"):
        cr._expand_combo_groups(
            [
                [
                    {"loss.loss1.targ": "mp", "name": "mp"},
                    {"loss.loss1.targ": "sp", "name": None},
                    {"loss.loss1.targ": "phylo", "name": None},
                ]
            ],
            "ablation-arms",
        )


def test_expand_combo_groups_raises_when_every_combo_group_has_null_name() -> None:
    # a null item in every combo group -> the all-null combination yields an empty name
    with pytest.raises(ValueError, match="at least one combo group must have"):
        cr._expand_combo_groups(
            [
                [
                    {"loss.loss1.targ": "mp", "name": "mp"},
                    {"loss.loss1.targ": "sp", "name": None},
                ],
                [
                    {"general.batch-size": 2048, "name": "2k"},
                    {"general.batch-size": 1024, "name": None},
                ],
            ],
            "ablation-arms",
        )


def test_run_study_crosses_arms_with_coords(tmp_path, monkeypatch) -> None:
    # the arms x coords product flows through run_study: each combination schedules with both sides'
    # overrides merged into its config, and its coord dir gets the two sides recorded separately
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    scheduled = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append((cfg_dict["arm"], cfg_dict["coord"], cfg_dict["loss"]["loss1"]["targ"], cfg_dict["loss"]["sim"]))
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]],
        hpo_coords=[{"loss.sim": ["cos", "l2"]}],
    )
    cr.run_study(_CAMP, "cmp_groups", None)

    assert set(scheduled) == {
        ("sp", "loss.sim--cos", "sp", "cos"),
        ("sp", "loss.sim--l2", "sp", "l2"),
        ("hp", "loss.sim--cos", "phylo", "cos"),
        ("hp", "loss.sim--l2", "phylo", "l2"),
    }

    with open(tmp_path / _CAMP / "_study" / "cmp_groups" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "loss.sim--l2" / "overrides.json") as f:
        data = json.load(f)
    assert data == {"arm": {"loss.loss1.targ": "phylo"}, "coord": {"loss.sim": "l2"}}


def test_run_study_allows_opt_override_values(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 9)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch, train_extra={
        "model": {"arch": {"model-type": "clip-vitb16", "clip": {"non-causal": False}}},
        "opt": {
            "lr": {"decay-factor": 1.0e-3},
            "wd": None,
            "beta1": 0.9,
            "beta2": None,
            "eps": 1.0e-6,
        },
    })

    scheduled = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append(cfg_dict)
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"opt.wd": 0.33, "name": "wd"}]],
        hpo_coords=[{"opt.beta2": [0.88]}],
    )
    cr.run_study(_CAMP, "cmp_opt", None)

    assert len(scheduled) == 1
    assert scheduled[0]["opt"]["wd"] == 0.33
    assert scheduled[0]["opt"]["beta2"] == 0.88


def test_log_trial_error_writes_to_trial_dir_with_stderr(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    dpath_trial = cr._dpath_study(_CAMP, "cmp_d") / "sp" / "base" / "cub" / "42"
    err = subprocess.CalledProcessError(
        returncode=1,
        cmd=["torchrun", "..."],
        stderr="line1\nline2\nline3",
    )

    cr._log_trial_error(
        dpath_trial=dpath_trial,
        idx_trial=3,
        n_trials=10,
        dataset="cub",
        arm="sp",
        coord="base",
        exc=err,
        failure="VRAM",
    )

    log_fpath = dpath_trial / "error.log"
    assert log_fpath.exists()

    text = log_fpath.read_text()

    assert "TRIAL FAILED" in text
    assert "arm=sp, coord=base, failure=VRAM" in text  # the marker PrintLog.manifest parses for the Failed section
    assert "stderr" in text
    assert "line3" in text


def test_log_trial_error_strips_precrash_noise(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    dpath_trial = cr._dpath_study(_CAMP, "cmp_d") / "sp" / "base" / "cub" / "42"
    stderr = (
        "W0626 21:53:01 site-packages/torch/distributed/run.py:766] warning spam\n"
        "Eval (val):  50%|#####     | 5/10 [00:01<00:01,  4.5it/s]\n"
        "Traceback (most recent call last):\n"
        '  File "campaign_trial_runner.py", line 23, in main\n'
        "ValueError: batch-size 32000 exceeds training set size 4096\n"
    )
    err = subprocess.CalledProcessError(returncode=1, cmd=["torchrun"], stderr=stderr)

    cr._log_trial_error(
        dpath_trial=dpath_trial,
        idx_trial=1,
        n_trials=1,
        dataset="cub",
        arm="sp",
        coord="base",
        exc=err,
        failure="Other",
    )

    text = (dpath_trial / "error.log").read_text()
    assert "Traceback (most recent call last):" in text
    assert "ValueError: batch-size 32000 exceeds training set size 4096" in text
    assert "warning spam" not in text
    assert "it/s" not in text


def test_log_crash_writes_per_crash_files_indexed_by_examples(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    dpath_trial = cr._dpath_study(_CAMP, "cmp_c") / "sp" / "base" / "cub" / "42"
    dpath_trial.mkdir(parents=True, exist_ok=True)

    # errors/ is created only once a crash occurs; before the first checkpoint there's no metadata, so
    # progress reads as 0
    assert not (dpath_trial / "errors").exists()
    cr._log_crash(dpath_trial, subprocess.CalledProcessError(1, ["torchrun"], stderr="boom-early"))
    assert (dpath_trial / "errors" / "error-0-0.log").exists()
    assert "boom-early" in (dpath_trial / "errors" / "error-0-0.log").read_text()

    # once a checkpoint advances progress, crashes are keyed by examples seen; repeated crashes at the same
    # example count get incrementing indices instead of clobbering
    with open(dpath_trial / "trial_metadata.json", "w") as f:
        json.dump({"progress": {"epoch": 3, "n_epochs": 35, "n_examps_seen": 1_058_816}}, f)
    cr._log_crash(dpath_trial, subprocess.CalledProcessError(1, ["torchrun"], stderr="boom-a"))
    cr._log_crash(dpath_trial, subprocess.CalledProcessError(1, ["torchrun"], stderr="boom-b"))

    assert "boom-a" in (dpath_trial / "errors" / "error-1058816-0.log").read_text()
    assert "boom-b" in (dpath_trial / "errors" / "error-1058816-1.log").read_text()


def test_manifest_buckets_and_formats(tmp_path) -> None:
    dpath_phase = Path(tmp_path) / "cmp_manifest"

    def _make_trial(dataset, arm, coord, seed, complete=None, failure=None, runtime=None, epoch=0, killed=False, render_owed=False):
        d = dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord / "_trial" / str(seed - 41)  # the seeds sweep [42]: trial 1
        d.mkdir(parents=True, exist_ok=True)
        if complete is not None:
            with open(d / "trial_metadata.json", "w") as f:
                json.dump({
                    "dataset": dataset,
                    "complete": complete,
                    "killed": killed,
                    **({"render_owed": render_owed} if complete else {}),  # on record with `complete` (_mark_trial_complete)
                    "runtime": {"trial": runtime},
                    "progress": {"epoch": epoch, "n_epochs": 35, "n_examps_seen": 0},
                }, f)
        if failure is not None:  # errored, with the failure= marker _log_trial_error writes
            (d / "error.log").write_text(f"TRIAL FAILED\n  trial={d.name}, dataset={dataset}, arm={arm}, coord={coord}, failure={failure}\nboom")

    _make_trial("cub", "hp", "c0", 42, complete=True, runtime="113723.9", epoch=35)  # completed
    _make_trial("cub", "mp", "c0", 42, complete=True, runtime="1234.5", epoch=3, killed=True)  # completed: killed
    _make_trial("cub", "sp", "c0", 42, complete=True, runtime="7325.0", epoch=35, render_owed=True)  # completed, its render still owed
    _make_trial("leps", "sp", "c0", 42, complete=True, runtime="59.9", epoch=2, killed=True, render_owed=True)  # the same, killed
    _make_trial("leps", "hp", "c0", 42, complete=False, failure="VRAM", runtime="3723.4", epoch=19)  # failed
    # ant/hp/c0/1 -> failed before ever writing metadata (e.g. crashed at startup): no runtime to show
    _make_trial("ant", "hp", "c0", 42, failure="Mixed")
    # bee/hp/c0/1 -> in progress: it's a resume-after-failure, so it carries a stale error.log; the
    # running trial (passed explicitly) must outrank that error.log and bucket as In Progress, not Failed
    _make_trial("bee", "hp", "c0", 42, failure="Other")
    # cub/hp/c1/1  -> queued (no dir at all)

    trials = [
        ("cub", "hp", "c0", 42),
        ("cub", "mp", "c0", 42),
        ("cub", "sp", "c0", 42),
        ("leps", "sp", "c0", 42),
        ("leps", "hp", "c0", 42),
        ("ant", "hp", "c0", 42),
        ("bee", "hp", "c0", 42),
        ("cub", "hp", "c1", 42),
    ]
    PrintLog.manifest(dpath_phase, trials, [42], in_progress=[("bee", "hp", "c0", 42)])

    # Completed/Post-Render/Failed entries carry the trial wall-clock, dash-padded per section (min 3 dashes at the
    # longest trial id) so the times line up; a killed trial (kill-thresh) is tagged
    text = (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")
    assert text == (
        "❌ Failed:\n"
        "leps/hp/c0/1 --- 0-01:02:03 --- 19/35 --- VRAM\n"
        "ant/hp/c0/1 ---- n/a --- Mixed\n"
        "\n"
        "✅ Completed:\n"
        "cub/hp/c0/1 --- 1-07:35:23\n"
        "cub/mp/c0/1 --- 0-00:20:34 --- ABANDON SHIP\n"
        "\n"
        "🎨 Post-Render:\n"
        "cub/sp/c0/1 ---- 0-02:02:05\n"
        "leps/sp/c0/1 --- 0-00:00:59 --- ABANDON SHIP\n"
        "\n"
        "🏃 In Progress:\n"
        "bee/hp/c0/1\n"
        "\n"
        "⏳ Queued:\n"
        "cub/hp/c1/1\n"
    )


def test_manifest_keeps_a_trial_under_post_render_until_its_render_is_done(tmp_path) -> None:
    # a trial is complete the moment its training is, but stands under Post-Render -- wall-clock and all, as a
    # Completed line -- for as long as its post-trial render is owed (render_owed: in flight, waiting its turn, or
    # cut off and to be redone); the render clears that at its end, and the trial moves up to Completed
    dpath_phase = Path(tmp_path) / "cmp_manifest_render"
    for dataset, render_owed in (("cub", True), ("leps", False)):
        d = dpath_phase / "_dataset" / dataset / "_arm" / "hp" / "_coord" / "c0" / "_trial" / "1"
        d.mkdir(parents=True)
        save_json({"dataset": dataset, "complete": True, "killed": False, "render_owed": render_owed, "runtime": {"trial": "45296.0"},
                   "progress": {"epoch": 35, "n_epochs": 35, "n_examps_seen": 4_000_000}}, d / "trial_metadata.json")
    trials = [("cub", "hp", "c0", 42), ("leps", "hp", "c0", 42), ("ant", "hp", "c0", 42)]

    PrintLog.manifest(dpath_phase, trials, [42], in_progress=[("ant", "hp", "c0", 42)])

    assert (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8") == (
        "❌ Failed:\n"
        "\n"
        "✅ Completed:\n"
        "leps/hp/c0/1 --- 0-12:34:56\n"
        "\n"
        "🎨 Post-Render:\n"
        "cub/hp/c0/1 --- 0-12:34:56\n"
        "\n"
        "🏃 In Progress:\n"
        "ant/hp/c0/1\n"
        "\n"
        "⏳ Queued:\n"
    )

    with update_json(dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0" / "_trial" / "1" / "trial_metadata.json") as metadata_trial:
        metadata_trial["render_owed"] = False  # the render got to its end (tools.regen_manifold_viz.render_trial's last step)
    PrintLog.manifest(dpath_phase, trials, [42], in_progress=[("ant", "hp", "c0", 42)])

    assert (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8") == (
        "❌ Failed:\n"
        "\n"
        "✅ Completed:\n"
        "cub/hp/c0/1 ---- 0-12:34:56\n"
        "leps/hp/c0/1 --- 0-12:34:56\n"
        "\n"
        "🎨 Post-Render:\n"
        "\n"
        "🏃 In Progress:\n"
        "ant/hp/c0/1\n"
        "\n"
        "⏳ Queued:\n"
    )


def test_manifest_completed_beats_stale_error_log(tmp_path) -> None:
    # a trial that failed once then succeeded on resume keeps its old error.log; complete=True wins
    dpath_phase = Path(tmp_path) / "cmp_manifest_resume"
    d = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0" / "_trial" / "1"
    d.mkdir(parents=True)
    with open(d / "trial_metadata.json", "w") as f:
        json.dump({
            "dataset": "cub",
            "complete": True,
            "killed": False,
            "render_owed": False,
            "runtime": {"trial": "45296.0"},
            "progress": {"epoch": 35, "n_epochs": 35, "n_examps_seen": 4_000_000},
        }, f)
    (d / "error.log").write_text("old failure")

    PrintLog.manifest(dpath_phase, [("cub", "hp", "c0", 42)], [42], in_progress=[])

    text = (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")
    assert text == (
        "❌ Failed:\n"
        "\n"
        "✅ Completed:\n"
        "cub/hp/c0/1 --- 0-12:34:56\n"
        "\n"
        "🎨 Post-Render:\n"
        "\n"
        "🏃 In Progress:\n"
        "\n"
        "⏳ Queued:\n"
    )


def test_manifest_shows_all_headers_at_kickoff(tmp_path) -> None:
    dpath_phase = Path(tmp_path) / "cmp_manifest_kickoff"
    dpath_phase.mkdir(parents=True)

    PrintLog.manifest(dpath_phase, [("cub", "hp", "c0", 42), ("leps", "hp", "c0", 42)], [42], in_progress=[])

    text = (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")
    assert text == (
        "❌ Failed:\n"
        "\n"
        "✅ Completed:\n"
        "\n"
        "🎨 Post-Render:\n"
        "\n"
        "🏃 In Progress:\n"
        "\n"
        "⏳ Queued:\n"
        "cub/hp/c0/1\n"
        "leps/hp/c0/1\n"
    )


def test_study_manifest_lists_each_phases_progress_under_the_studys_name(tmp_path) -> None:
    dpath_study = Path(tmp_path) / "cmp_study_manifest"
    dpath_study.mkdir()
    read = lambda: (dpath_study / "study_manifest.log").read_text(encoding="utf-8")

    # one dash-aligned line per phase the yaml names, in phase order: [complete/planned]
    PrintLog.study_manifest(dpath_study, {"screen": (8, 8), "refine": (5, 6), "trainval": (0, 6)}, active=True)
    assert read() == (
        "cmp_study_manifest\n"
        "\n"
        "Screen ----- [8/8]\n"
        "Refine ----- [5/6]\n"
        "TrainVal --- [0/6]\n"
    )

    # a study switched off says so in its header
    PrintLog.study_manifest(dpath_study, {"screen": (3, 12), "refine": (0, 6)}, active=False)
    assert read() == (
        "cmp_study_manifest --- INACTIVE\n"
        "\n"
        "Screen --- [3/12]\n"
        "Refine --- [0/6]\n"
    )

    # a yaml that doesn't load has no progress to show: the header alone
    PrintLog.study_manifest(dpath_study, None, active=True)
    assert read() == "cmp_study_manifest\n"
    PrintLog.study_manifest(dpath_study, None, active=False)
    assert read() == "cmp_study_manifest --- INACTIVE\n"


def test_camp_manifest_lists_each_studys_progress_under_the_campaigns_name(tmp_path) -> None:
    dpath_campaign = Path(tmp_path) / "cmp_camp_manifest"
    dpath_campaign.mkdir()
    read = lambda: (dpath_campaign / "camp_manifest.log").read_text(encoding="utf-8")

    # one dash-aligned line per study, in the order given: [complete/planned] across its phases, [n/a] for a yaml that
    # doesn't load, a study switched off marked
    PrintLog.camp_manifest(dpath_campaign, [("a", (9, 16), True), ("broken", None, True), ("draft", None, False), ("off", (0, 8), False)])
    assert read() == (
        "cmp_camp_manifest\n"
        "\n"
        "a -------- [9/16]\n"
        "broken --- [n/a]\n"
        "draft ---- [n/a] --- INACTIVE\n"
        "off ------ [0/8] --- INACTIVE\n"
    )

    PrintLog.camp_manifest(dpath_campaign, [])  # a config dir with no study yaml in it
    assert read() == "cmp_camp_manifest\n"


def test_run_study_writes_manifest_tracking_outcomes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    # keep the post-trial render off the real subprocess path
    class _FakeProc:
        pid = 1234
        def poll(self): return 0
        def wait(self): return 0
        def terminate(self): pass
    monkeypatch.setattr(cr, "_spawn_render", lambda *a, **k: _FakeProc())

    dpath_phase = Path(tmp_path) / _CAMP / "_study" / "cmp_manifest_run" / "_phase" / "screen"

    # snapshot the manifest mid-trial (the start write marks the running trial In Progress); assert after
    # the run so an AssertionError here can't be swallowed by run_study's per-trial except Exception.
    in_progress_snapshots = []

    # cub completes cleanly; leps crashes without progress on every attempt (retried up to the cap)
    def _fake_run_trial_subprocess(cfg_dict, spare_render_pid=None):
        cur = f"{cfg_dict['dataset']}/{cfg_dict['arm']}/{cfg_dict['coord']}/{cfg_dict['idx-seed'] + 1}"
        in_progress_snapshots.append((cur, (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")))
        d = _dpath_trial(tmp_path, cfg_dict)
        (d / "chkpts" / "in_progress").mkdir(parents=True, exist_ok=True)
        with open(d / "trial_metadata.json", "w") as f:
            json.dump({"dataset": cfg_dict["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        if cfg_dict["dataset"] == "leps":
            raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_manifest_run", None)

    # each trial showed under In Progress while it was running (leps appears once per retry; collapse them)
    order = [cur for cur, _ in in_progress_snapshots]
    distinct_order = [cur for i, cur in enumerate(order) if i == 0 or cur != order[i - 1]]
    assert distinct_order == ["cub/sp/base/1", "leps/sp/base/1"]
    for cur, snapshot in in_progress_snapshots:
        assert f"🏃 In Progress:\n{cur}\n" in snapshot

    text = (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")
    assert text == (
        "❌ Failed:\n"
        "leps/sp/base/1 --- 0-01:01:01 --- 1/35 --- Other\n"
        "\n"
        "✅ Completed:\n"
        "cub/sp/base/1 --- 0-01:01:01\n"
        "\n"
        "🎨 Post-Render:\n"
        "\n"
        "🏃 In Progress:\n"
        "\n"
        "⏳ Queued:\n"
    )


def test_run_study_clears_in_progress_on_interrupt(tmp_path, monkeypatch) -> None:
    # a study abort (Ctrl-C / SIGTERM / scancel) must not leave the killed trial frozen as In Progress
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)

    dpath_phase = Path(tmp_path) / _CAMP / "_study" / "cmp_manifest_interrupt" / "_phase" / "screen"

    # the trial gets killed mid-run: leaves chkpts/in_progress + incomplete metadata, no error.log
    def _fake_run_trial_subprocess(cfg_dict, spare_render_pid=None):
        d = _dpath_trial(tmp_path, cfg_dict)
        (d / "chkpts" / "in_progress").mkdir(parents=True)
        with open(d / "trial_metadata.json", "w") as f:
            json.dump({"dataset": cfg_dict["dataset"], "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        raise KeyboardInterrupt

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_manifest_interrupt", None)

    text = (dpath_phase / "phase_manifest.log").read_text(encoding="utf-8")
    assert text == (
        "❌ Failed:\n"
        "\n"
        "✅ Completed:\n"
        "\n"
        "🎨 Post-Render:\n"
        "\n"
        "🏃 In Progress:\n"
        "\n"
        "⏳ Queued:\n"
        "cub/sp/base/1\n"
        "leps/sp/base/1\n"
    )


def test_run_study_persists_and_grows_matrix(tmp_path, monkeypatch) -> None:
    scheduled = _setup_completing_study(tmp_path, monkeypatch)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=[{"loss.sim": ["cos"]}],
    )
    cr.run_study(_CAMP, "cmp_grow", None)

    with open(tmp_path / _CAMP / "_study" / "cmp_grow" / "_phase" / "screen" / "phase_metadata.json") as f:
        meta = json.load(f)
    assert meta["seeds"] == [42]
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--cos"]}}  # the screening phase plans every coord under every arm
    assert meta["coords"] == {"loss.sim--cos": {"loss.sim": "cos"}}
    assert scheduled == [("sp", "loss.sim--cos", "cub", 42)]

    # relaunch with added arms, coords, datasets, and seeds -> matrix grows, no error
    n_before = len(scheduled)
    _set_study(
        monkeypatch,
        n_trials_screen=2, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[
            {"loss.loss1.targ": "sp", "name": "sp"},
            {"loss.loss1.targ": "phylo", "name": "hp"},
        ]],
        hpo_coords=[{"loss.sim": ["cos", "geo"]}],
    )
    cr.run_study(_CAMP, "cmp_grow", None)

    with open(tmp_path / _CAMP / "_study" / "cmp_grow" / "_phase" / "screen" / "phase_metadata.json") as f:
        meta = json.load(f)
    assert meta["seeds"] == [42, 43]
    assert meta["matrix"] == {d: {a: ["loss.sim--cos", "loss.sim--geo"] for a in ("sp", "hp")} for d in ("cub", "leps")}
    assert meta["coords"] == {"loss.sim--cos": {"loss.sim": "cos"}, "loss.sim--geo": {"loss.sim": "geo"}}  # the plan's, as it reads now

    # the already-completed cub/sp/loss.sim--cos/42 trial is skipped; only the 15 newly-added trials run
    relaunch_calls = scheduled[n_before:]
    assert ("sp", "loss.sim--cos", "cub", 42) not in relaunch_calls
    assert len(relaunch_calls) == 2 * 2 * 2 * 2 - 1


def test_run_study_records_commit_hash_on_first_launch(tmp_path, monkeypatch) -> None:
    _setup_completing_study(tmp_path, monkeypatch)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_commit", None)

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(cr.__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # the commit is on record at every level the runner writes: the campaign's camp_metadata.json, the study's and
    # the phase's metadata (a trial's is its own process's to write: utils.train.ArtifactManager.save_metadata_trial)
    assert json.loads((tmp_path / _CAMP / "camp_metadata.json").read_text())["commit"] == head
    assert json.loads((tmp_path / _CAMP / "_study" / "cmp_commit" / "study_metadata.json").read_text())["commit"] == head
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_commit" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["commit"] == head
    # the dirty flag sits right under the commit it is relative to; the test's study yaml (config/campaigns/grp/cmp_commit.yaml) is no tracked file, so
    # the run can't be exactly the commit's code whatever the checkout's state
    keys = list(meta)
    assert keys[keys.index("commit") + 1] == "dirty"
    assert meta["dirty"] is True


def test_run_study_records_campaign_study_and_phase_datetimes(tmp_path, monkeypatch) -> None:
    # the study gets its own metadata file at the top of its artifacts dir -- as does its campaign, at the top
    # of its own, the same two stamps, the commit it runs at and no runner -- and every phase's metadata
    # leads with the same pair: datetime_start frozen at first launch, datetime_last_seen refreshed from
    # there on by each trial's checkpoint write (utils.train.ArtifactManager.update_campaign_time)
    _setup_completing_study(tmp_path, monkeypatch)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_dt", None)

    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    fpath_study = tmp_path / _CAMP / "_study" / "cmp_dt" / "study_metadata.json"
    fpath_phase = tmp_path / _CAMP / "_study" / "cmp_dt" / "_phase" / "screen" / "phase_metadata.json"
    meta_study = json.loads(fpath_study.read_text())
    assert list(meta_study) == ["datetime_start", "datetime_last_seen", "runner", "commit", "gpus"] and meta_study["runner"] == "campaign_runner"
    assert meta_study["datetime_start"] == meta_study["datetime_last_seen"]
    # the metadata files' stamp format: the US Central wall clock, to the second, marked CT
    stamp = datetime.strptime(meta_study["datetime_start"], "%Y-%m-%d %H:%M:%S CT")
    assert abs(datetime.now(cr.TZ_CENTRAL).replace(tzinfo=None) - stamp).total_seconds() < 300
    assert json.loads(fpath_camp.read_text()) == {"datetime_start": meta_study["datetime_start"], "datetime_last_seen": meta_study["datetime_last_seen"],
                                                  "commit": cr.commit_hash(), "gpus": [cr.get_gpus()]}
    assert list(json.loads(fpath_phase.read_text()))[:2] == ["datetime_start", "datetime_last_seen"]

    # a relaunch keeps the recorded starts -- they mark the first launch, not the latest one
    for fpath in (fpath_camp, fpath_study, fpath_phase):
        meta = json.loads(fpath.read_text())
        meta["datetime_start"] = "2020-01-01 00:00:00 CT"
        fpath.write_text(json.dumps(meta))
    cr.run_study(_CAMP, "cmp_dt", None)
    for fpath in (fpath_camp, fpath_study, fpath_phase):
        assert json.loads(fpath.read_text())["datetime_start"] == "2020-01-01 00:00:00 CT"


def test_study_metadata_second_study_keeps_the_campaigns_start(tmp_path, monkeypatch) -> None:
    # camp_metadata.json is created by the first study of the campaign to be launched: a second one finds it
    # there and leaves it as it is -- the campaign's start is its first study's -- and gets a file of its own
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    cr._study_metadata(_CAMP, "one", "campaign_runner")
    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    meta_camp = {"datetime_start": "2020-01-01 00:00:00 CT", "datetime_last_seen": "2020-01-02 00:00:00 CT", "commit": cr.commit_hash(), "gpus": [cr.get_gpus()]}
    assert list(json.loads(fpath_camp.read_text())) == list(meta_camp)  # no runner: that is each study's own
    save_json(meta_camp, fpath_camp)  # the campaign's first launch was a while ago

    cr._study_metadata(_CAMP, "two", "campaign_runner")

    assert json.loads(fpath_camp.read_text()) == meta_camp
    meta_two = json.loads((tmp_path / _CAMP / "_study" / "two" / "study_metadata.json").read_text())
    assert list(meta_two) == ["datetime_start", "datetime_last_seen", "runner", "commit", "gpus"]
    assert meta_two["datetime_start"] > meta_camp["datetime_start"]  # its own start, not the campaign's


def test_study_metadata_refuses_a_relaunch_by_the_other_runner(tmp_path, monkeypatch) -> None:
    # a study is picked up only by the runner that started it. The runner is on record per study, not per
    # campaign: another study of the same campaign may be started by the other one
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    cr._study_metadata(_CAMP, "one", "campaign_runner")
    cr._study_metadata(_CAMP, "one", "campaign_runner")  # its own relaunch

    with pytest.raises(SystemExit, match=f"study '{_CAMP}/one' was started with python -m campaign_runner"):
        cr._study_metadata(_CAMP, "one", "job_chain_runner")

    cr._study_metadata(_CAMP, "two", "job_chain_runner")
    runner = lambda study_name: json.loads((tmp_path / _CAMP / "_study" / study_name / "study_metadata.json").read_text())["runner"]
    assert (runner("one"), runner("two")) == ("campaign_runner", "job_chain_runner")


_COMMIT_A, _COMMIT_B = "a" * 40, "b" * 40  # two HEADs of the repo (cr.commit_hash)


def _set_allow_commit_change(monkeypatch, allow: bool) -> None:
    """Set `operational.allow-commit-change` in the config a campaign reads as its own: laid over the stand-in
    installed as cr._load_or_build_campaign_config (_stub_campaign_config, _setup_completing_study), the way a
    re-read of the live param off its config file would."""
    loader = cr._load_or_build_campaign_config

    def _load(camp_name: str) -> dict:
        cfg_snapshot = loader(camp_name)
        operational = {**cfg_snapshot["train"]["operational"], "allow-commit-change": allow}
        return {**cfg_snapshot, "train": {**cfg_snapshot["train"], "operational": operational}}

    monkeypatch.setattr(cr, "_load_or_build_campaign_config", _load)


def _commit_on_record(tmp_path, *parts: str) -> str:
    """The `commit` of a metadata file of the campaign's tree, by its path under artifacts/CAMP/."""
    return json.loads(tmp_path.joinpath(_CAMP, *parts).read_text())["commit"]


def test_study_metadata_holds_a_campaign_to_the_commit_it_runs_at(tmp_path, monkeypatch) -> None:
    # the first launch of any study of a campaign puts the repo's HEAD on record in camp_metadata.json; from there on
    # every launch of a study of it -- a relaunch, or a study it didn't have yet -- has to be at that commit, and is
    # refused, both commits named, before anything of the study is written. The record is per campaign: another
    # campaign starts at whatever HEAD is by then
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    _stub_campaign_config(monkeypatch)
    _set_allow_commit_change(monkeypatch, False)
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)
    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    assert cr._check_commit(_CAMP) == _COMMIT_A and not fpath_camp.exists()  # a campaign not started yet: nothing to hold it to

    cr._study_metadata(_CAMP, "one", "campaign_runner")
    meta_camp = json.loads(fpath_camp.read_text())
    assert list(meta_camp) == ["datetime_start", "datetime_last_seen", "commit", "gpus"] and meta_camp["commit"] == _COMMIT_A
    cr._study_metadata(_CAMP, "one", "campaign_runner")  # a relaunch at the same commit
    cr._study_metadata(_CAMP, "two", "campaign_runner")  # ...and another study of it

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_B)  # the repo has moved on
    refusal = f"campaign '{_CAMP}' runs at commit {_COMMIT_A}, and the repo is now at {_COMMIT_B}: a campaign is not resumed under a different commit"
    for study_name in ("one", "three"):  # a relaunch, and a study launched for the first time
        with pytest.raises(SystemExit, match=refusal):
            cr._study_metadata(_CAMP, study_name, "campaign_runner")
    with pytest.raises(SystemExit, match=refusal):
        cr._check_commit(_CAMP)
    assert not (tmp_path / _CAMP / "_study" / "three").exists()  # refused before anything of it was written
    assert json.loads(fpath_camp.read_text()) == meta_camp  # the campaign's record stands
    assert _commit_on_record(tmp_path, "_study", "one", "study_metadata.json") == _COMMIT_A  # ...and the study's

    cr._study_metadata("grp_other", "one", "campaign_runner")  # another campaign is not held to it
    assert json.loads((tmp_path / "grp_other" / "camp_metadata.json").read_text())["commit"] == _COMMIT_B
    assert cr._check_commit("grp_other") == _COMMIT_B


def test_allow_commit_change_moves_a_campaign_to_the_commit_it_is_launched_at(tmp_path, monkeypatch, capsys) -> None:
    # the campaign's operational.allow-commit-change, as its config reads at the launch: switched on, a campaign that
    # runs at one commit is launched at another, and moves to it -- the launch says so, once, and puts the new commit
    # on the campaign's record (its start and the rest kept), so the launches after it are at the campaign's commit
    # again: nothing to say, and nothing left to allow. A study's own record is the commit of ITS last launch
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    _stub_campaign_config(monkeypatch)
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)
    for study_name in ("one", "two"):
        cr._study_metadata(_CAMP, study_name, "campaign_runner")
    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    meta_camp = json.loads(fpath_camp.read_text())
    study_commit = lambda study_name: _commit_on_record(tmp_path, "_study", study_name, "study_metadata.json")

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_B)  # the repo has moved on
    _set_allow_commit_change(monkeypatch, True)
    assert cr._check_commit(_CAMP) == _COMMIT_B
    assert capsys.readouterr().out == "" and json.loads(fpath_camp.read_text()) == meta_camp  # the check alone says and records nothing: the launch does
    cr._study_metadata(_CAMP, "one", "campaign_runner")
    assert capsys.readouterr().out.count(f"campaign '{_CAMP}' ran at commit {_COMMIT_A}, and the repo is now at {_COMMIT_B}: it moves "
                                         f"to the new commit with the launch of '{_CAMP}/one' (allow-commit-change)") == 1
    assert json.loads(fpath_camp.read_text()) == {**meta_camp, "commit": _COMMIT_B}
    assert (study_commit("one"), study_commit("two")) == (_COMMIT_B, _COMMIT_A)

    _set_allow_commit_change(monkeypatch, False)  # the campaign runs at the new commit now: its launches need no leave
    for study_name in ("two", "three"):  # a relaunch, and a study launched for the first time
        cr._study_metadata(_CAMP, study_name, "campaign_runner")
    assert capsys.readouterr().out == ""
    assert (study_commit("one"), study_commit("two"), study_commit("three")) == (_COMMIT_B,) * 3

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)  # the commit it was started at is another one to it now
    with pytest.raises(SystemExit, match=f"campaign '{_CAMP}' runs at commit {_COMMIT_B}, and the repo is now at {_COMMIT_A}"):
        cr._study_metadata(_CAMP, "one", "campaign_runner")


def test_study_metadata_holds_a_campaign_to_the_gpus_it_runs_on(tmp_path, monkeypatch) -> None:
    # the first launch of any study of a campaign puts its session's GPUs on record in camp_metadata.json -- their
    # type and their count; from there on every launch of a study of it -- a relaunch, or a study it didn't have yet
    # -- has to be on the same, and with allow-mixed-gpus off is refused, both named, before anything of the study is
    # written. The record is per campaign: another campaign starts on whatever GPUs the session has
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    _stub_campaign_config(monkeypatch)
    _set_allow_mixed_gpus(monkeypatch, False)
    _set_gpus(monkeypatch, "gpu-a", 2)
    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    assert cr._check_gpus(_CAMP) == ["gpu-a", 2] and not fpath_camp.exists()  # a campaign not started yet: nothing to hold it to

    cr._study_metadata(_CAMP, "one", "campaign_runner")
    meta_camp = json.loads(fpath_camp.read_text())
    assert meta_camp["gpus"] == [["gpu-a", 2]]
    cr._study_metadata(_CAMP, "one", "campaign_runner")  # a relaunch on the same GPUs
    cr._study_metadata(_CAMP, "two", "campaign_runner")  # ...and another study of it
    assert json.loads(fpath_camp.read_text()) == meta_camp

    for gpu, n_gpus in (("gpu-a", 1), ("gpu-b", 2)):  # another count, another type
        _set_gpus(monkeypatch, gpu, n_gpus)
        refusal = (f"campaign '{_CAMP}' has run on 2 x gpu-a, and this session has {n_gpus} x {gpu}: a campaign is not run on "
                   f"more than one GPU type or count")
        for study_name in ("one", "three"):  # a relaunch, and a study launched for the first time
            with pytest.raises(SystemExit, match=refusal):
                cr._study_metadata(_CAMP, study_name, "campaign_runner")
        with pytest.raises(SystemExit, match=refusal):
            cr._check_gpus(_CAMP)
    assert not (tmp_path / _CAMP / "_study" / "three").exists()  # refused before anything of it was written
    assert json.loads(fpath_camp.read_text()) == meta_camp  # the campaign's record stands
    assert json.loads((tmp_path / _CAMP / "_study" / "one" / "study_metadata.json").read_text())["gpus"] == [["gpu-a", 2]]  # ...and the study's

    cr._study_metadata("grp_other", "one", "campaign_runner")  # another campaign is not held to it
    assert json.loads((tmp_path / "grp_other" / "camp_metadata.json").read_text())["gpus"] == [["gpu-b", 2]]


def test_allow_mixed_gpus_lets_a_campaign_run_on_other_gpus_and_puts_them_on_record(tmp_path, monkeypatch, capsys) -> None:
    # allow-mixed-gpus, as the campaign's config reads at the launch: switched on, a campaign that has run on one GPU
    # type and count is launched on another -- the launch says so, once, and adds those GPUs to the campaign's record
    # (its start and the rest kept) and to the launched study's own. Each record lists what it was worked on with
    # once, in order of first use, so a launch on GPUs already listed has nothing to say or add. Switched off again,
    # a campaign on record with more than one kind is not launched on any
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config"})
    _stub_campaign_config(monkeypatch)
    _set_gpus(monkeypatch, "gpu-a", 2)
    for study_name in ("one", "two"):
        cr._study_metadata(_CAMP, study_name, "campaign_runner")
    fpath_camp = tmp_path / _CAMP / "camp_metadata.json"
    meta_camp = json.loads(fpath_camp.read_text())
    study_gpus = lambda study_name: json.loads((tmp_path / _CAMP / "_study" / study_name / "study_metadata.json").read_text())["gpus"]

    _set_gpus(monkeypatch, "gpu-b", 1)
    _set_allow_mixed_gpus(monkeypatch, True)
    assert cr._check_gpus(_CAMP) == ["gpu-b", 1]
    assert capsys.readouterr().out == "" and json.loads(fpath_camp.read_text()) == meta_camp  # the check alone says and records nothing: the launch does
    cr._study_metadata(_CAMP, "one", "campaign_runner")
    assert capsys.readouterr().out.count(f"campaign '{_CAMP}' has run on 2 x gpu-a, and this session has 1 x gpu-b: they go on "
                                         f"its record with the launch of '{_CAMP}/one' (allow-mixed-gpus)") == 1
    assert json.loads(fpath_camp.read_text()) == {**meta_camp, "gpus": [["gpu-a", 2], ["gpu-b", 1]]}
    assert (study_gpus("one"), study_gpus("two")) == ([["gpu-a", 2], ["gpu-b", 1]], [["gpu-a", 2]])

    for gpus in (("gpu-b", 1), ("gpu-a", 2)):  # GPUs the campaign has run on already
        _set_gpus(monkeypatch, *gpus)
        cr._study_metadata(_CAMP, "one", "campaign_runner")
    assert capsys.readouterr().out == ""
    assert json.loads(fpath_camp.read_text())["gpus"] == study_gpus("one") == [["gpu-a", 2], ["gpu-b", 1]]

    _set_allow_mixed_gpus(monkeypatch, False)
    for gpus in (("gpu-a", 2), ("gpu-b", 1)):
        _set_gpus(monkeypatch, *gpus)
        with pytest.raises(SystemExit, match=f"campaign '{_CAMP}' has run on 2 x gpu-a and 1 x gpu-b, and this session has"):
            cr._study_metadata(_CAMP, "one", "campaign_runner")


def test_run_study_moves_a_campaign_to_another_commit_with_allow_commit_change(tmp_path, monkeypatch, capsys) -> None:
    # through a launch: with the switch on, a study of a campaign that runs at another commit runs its trials, and
    # every level the launch touches records the new commit -- the campaign, the study, its phase -- while the study
    # that was not launched since keeps the commit of its own last launch
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)
    cr.run_study(_CAMP, "cmp_commit_one", None)
    capsys.readouterr()

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_B)
    _set_allow_commit_change(monkeypatch, True)
    assert cr.run_study(_CAMP, "cmp_commit_two", None)[0]
    assert scheduled == [("sp", "base", "cub", 42)] * 2
    assert capsys.readouterr().out.count(f"it moves to the new commit with the launch of '{_CAMP}/cmp_commit_two' (allow-commit-change)") == 1
    assert _commit_on_record(tmp_path, "camp_metadata.json") == _COMMIT_B
    for study_name, commit in (("cmp_commit_one", _COMMIT_A), ("cmp_commit_two", _COMMIT_B)):
        assert _commit_on_record(tmp_path, "_study", study_name, "study_metadata.json") == commit
        assert _commit_on_record(tmp_path, "_study", study_name, "_phase", "screen", "phase_metadata.json") == commit

    cr.run_study(_CAMP, "cmp_commit_one", None)  # a relaunch of the other: its own records move to the campaign's commit
    assert "allow-commit-change" not in capsys.readouterr().out
    assert _commit_on_record(tmp_path, "_study", "cmp_commit_one", "study_metadata.json") == _COMMIT_B
    assert _commit_on_record(tmp_path, "_study", "cmp_commit_one", "_phase", "screen", "phase_metadata.json") == _COMMIT_B


def test_run_study_refuses_a_campaign_that_runs_at_another_commit(tmp_path, monkeypatch) -> None:
    # through a launch: a study of a campaign that runs at another commit is turned down before a trial of it
    # runs or a file of it is written -- one the campaign has run before and one it hasn't alike
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_allow_commit_change(monkeypatch, False)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub", "leps"),
                 ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)
    run_trial = cr._run_trial_subprocess

    def _fail_leps(cfg_dict, spare_render_pid=None):  # leaves the study a trial to resume
        if cfg_dict["dataset"] == "leps":
            raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")
        run_trial(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fail_leps)
    cr.run_study(_CAMP, "cmp_commit_one", None)
    assert scheduled == [("sp", "base", "cub", 42)]

    monkeypatch.setattr(cr, "_run_trial_subprocess", run_trial)
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_B)
    for study_name in ("cmp_commit_one", "cmp_commit_two"):
        with pytest.raises(SystemExit, match=f"runs at commit {_COMMIT_A}, and the repo is now at {_COMMIT_B}"):
            cr.run_study(_CAMP, study_name, None)
    assert scheduled == [("sp", "base", "cub", 42)] and not (tmp_path / _CAMP / "_study" / "cmp_commit_two").exists()

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)  # the campaign's commit checked out again: it is resumed
    assert cr.run_study(_CAMP, "cmp_commit_one", None)[0]
    assert scheduled == [("sp", "base", "cub", 42), ("sp", "base", "leps", 42)]


def _real_campaign_config(tmp_path, monkeypatch):
    """_setup_completing_study, with the campaign's config built for real (cr._load_or_build_campaign_config) from
    stand-in config files rather than stubbed whole. Returns (scheduled, edit): edit(general=None, **operational)
    rewrites the files -- general.yaml's params, operational.yaml's switches -- as they read from there on."""
    real_loader = cr._load_or_build_campaign_config
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    stub = cr._load_or_build_campaign_config(_CAMP)
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", real_loader)
    monkeypatch.setattr(cr, "load_camp_baseline_overrides", lambda camp_name, aliases: {})

    def edit(general: dict | None = None, **operational) -> None:
        train = {**stub["train"], "general": general or {}, "operational": {**stub["train"]["operational"], **operational}}
        _stub_config_files(monkeypatch, train=train, hardware=stub["hardware"], htargs=stub["htargs"], manifold_viz=stub["manifold_viz"])

    edit()
    return scheduled, edit


def test_allow_commit_change_reaches_a_launched_campaign_only_as_a_live_param(tmp_path, monkeypatch) -> None:
    # the switch is a param of the campaign's config like any other: frozen with it at the campaign's first launch
    # unless config/harness/live.yaml listed it then. Switched on in operational.yaml once the repo has moved on, it
    # lets through the campaign that reads it live -- whose snapshot shows the value in force -- and not the one
    # that froze it
    _, edit = _real_campaign_config(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
               ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    edit(**{"allow-commit-change": False})
    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_A)
    _set_live_params(monkeypatch, "operational.allow-commit-change")
    cr.run_study("grp_live", "s", None)
    _set_live_params(monkeypatch)
    cr.run_study("grp_frozen", "s", None)

    monkeypatch.setattr(cr, "commit_hash", lambda: _COMMIT_B)  # the repo moves on, and the switch is flipped
    edit(**{"allow-commit-change": True})
    with pytest.raises(SystemExit, match="a campaign is not resumed under a different commit"):
        cr.run_study("grp_frozen", "s", None)
    assert cr.run_study("grp_live", "s", None)[0]

    commit = lambda camp_name: json.loads((tmp_path / camp_name / "camp_metadata.json").read_text())["commit"]
    assert (commit("grp_live"), commit("grp_frozen")) == (_COMMIT_B, _COMMIT_A)
    snapshot = lambda camp_name: json.loads((tmp_path / camp_name / "camp_baseline_config.json").read_text())
    assert snapshot("grp_live")["live"] == {"train": {"operational": {"allow-commit-change": True}}}
    assert snapshot("grp_frozen")["live"] == {} and snapshot("grp_frozen")["frozen"]["train"]["operational"]["allow-commit-change"] is False


def test_allow_mixed_gpus_reaches_a_launched_campaign_only_as_a_live_param(tmp_path, monkeypatch) -> None:
    # the switch is a param of the campaign's config like any other -- hardware.yaml's, in the section of the cluster
    # the campaign runs on: frozen with the rest at the campaign's first launch unless config/harness/live.yaml
    # listed it then. Switched on in the file afterwards, it lets through the campaign that reads it live -- whose
    # snapshot shows the value in force -- and not the one that froze it
    _real_campaign_config(tmp_path, monkeypatch)
    _a_cluster(monkeypatch)
    hardware = cr.load_hardware_config_dict()
    switch = lambda allow: monkeypatch.setattr(cr, "load_hardware_config_dict", lambda: {**hardware, "sec-a": {"allow-mixed-gpus": allow}})
    spec = dict(n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, n_trials_screen=1, **spec)
    switch(False)
    _set_gpus(monkeypatch, "gpu-a", 2)
    _set_live_params(monkeypatch, "hw.sec-a.allow-mixed-gpus")
    cr.run_study("grp_live", "s", None)
    _set_live_params(monkeypatch)
    cr.run_study("grp_frozen", "s", None)

    _set_gpus(monkeypatch, "gpu-b", 1)  # another allocation, and the switch is flipped
    switch(True)
    with pytest.raises(SystemExit, match="a campaign is not run on more than one GPU type or count"):
        cr.run_study("grp_frozen", "s", None)
    assert cr.run_study("grp_live", "s", None)[0]

    gpus = lambda camp_name: json.loads((tmp_path / camp_name / "camp_metadata.json").read_text())["gpus"]
    assert (gpus("grp_live"), gpus("grp_frozen")) == ([["gpu-a", 2], ["gpu-b", 1]], [["gpu-a", 2]])
    snapshot = lambda camp_name: json.loads((tmp_path / camp_name / "camp_baseline_config.json").read_text())
    assert snapshot("grp_live")["live"] == {"hardware": {"sec-a": {"allow-mixed-gpus": True}}}
    assert snapshot("grp_frozen")["live"] == {} and snapshot("grp_frozen")["frozen"]["hardware"]["sec-a"]["allow-mixed-gpus"] is False


def test_run_study_re_reads_the_live_params_before_every_trial(tmp_path, monkeypatch, capsys) -> None:
    # a study's live params are re-read off the config files before each of its trials: an edit made while one trial
    # runs is the next trial's config -- a frozen param edited with it is not -- and the study's snapshot shows the
    # value in force. An edit the study's config can't be built with is said and left out: the trials go on under
    # the value in force
    _, edit = _real_campaign_config(tmp_path, monkeypatch)
    _set_live_params(monkeypatch, "general.n-epochs")
    edit({"n-epochs": 1, "batch-size": 2})

    def _build(cfg_dict: dict) -> None:
        if cfg_dict["general"]["n-epochs"] < 0:
            raise ValueError("general.n-epochs must be positive")

    monkeypatch.setattr(cr, "get_config_train", _build)
    fake_ok, trained_under = cr._run_trial_subprocess, []
    edits = iter([{"n-epochs": 7, "batch-size": 64}, {"n-epochs": -1, "batch-size": 64}])

    def _trial(cfg_dict: dict, spare_render_pid=None):
        trained_under.append((cfg_dict["general"]["n-epochs"], cfg_dict["general"]["batch-size"]))
        if (general := next(edits, None)) is not None:
            edit(general)  # the files are edited while the first trial runs, and again while the second does
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _trial)
    _set_study(monkeypatch, n_trials_screen=3, n_trials_refine=None, trainval=False, datasets=("cub",),
               ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_live", None)

    assert trained_under == [(1, 2), (7, 2), (7, 2)]
    out = capsys.readouterr().out
    assert out.count("live config params (cmp_live/study_baseline_config.json): re-read") == 1
    assert "live config params (cmp_live/study_baseline_config.json): not re-read -- keeping the values in force" in out
    on_disk = json.loads((tmp_path / _CAMP / "_study" / "cmp_live" / "study_baseline_config.json").read_text())
    assert on_disk["live"] == {"train": {"general": {"n-epochs": 7}}} and on_disk["frozen"]["train"]["general"] == {"batch-size": 2}


def test_run_study_raises_on_duplicate_name_before_side_effects(tmp_path, monkeypatch) -> None:
    # the dup-name check is hoisted to the top of run_study, so it must fire before any filesystem
    # side effect -- no campaign dir / camp_metadata.json / study dir / study_metadata.json / time.pkl / phase_metadata.json is created
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})

    with pytest.raises(ValueError, match="Duplicate ablation-arms name"):
        _set_study(
            monkeypatch,
            n_trials_screen=1, n_trials_refine=None, trainval=False,
            datasets=("cub",),
            ablation_arms=[[
                {"loss.loss1.targ": "sp", "name": "dup"},
                {"loss.loss1.targ": "phylo", "name": "dup"},
            ]],
            hpo_coords=_BASE_COORD,
        )
        cr.run_study(_CAMP, "cmp_dup", None)

    assert not (tmp_path / _CAMP).exists()


def test_run_study_relaunch_survives_duration_only_metadata_rewrite(tmp_path, monkeypatch) -> None:
    # mirrors production: between launches a trial (utils/train.py update_campaign_time) rewrites
    # phase_metadata.json with only 'duration' / 'datetime_last_seen' changed; the matrix keys must survive
    # for the relaunch's reconcile to read them, and the trial-written duration must survive the relaunch
    _setup_completing_study(tmp_path, monkeypatch)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_roundtrip", None)

    fpath_meta = tmp_path / _CAMP / "_study" / "cmp_roundtrip" / "_phase" / "screen" / "phase_metadata.json"
    meta = json.loads(fpath_meta.read_text())
    meta["duration"] = "0-01:23:45"  # the whole-dict rewrite update_campaign_time does
    fpath_meta.write_text(json.dumps(meta))

    # additive relaunch must not error and must preserve the trial-written duration
    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub", "leps"),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_roundtrip", None)

    meta = json.loads(fpath_meta.read_text())
    assert meta["duration"] == "0-01:23:45"
    assert list(meta["matrix"]) == ["cub", "leps"]


def test_run_study_prunes_removed_arm(tmp_path, monkeypatch) -> None:
    # a relaunch whose config drops an arm deletes the arm's dir (trials and stats) from the phase tree and records
    # the shrunk matrix; the kept arm's trials are untouched, nothing new runs, and the manifest drops the arm
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_rm_arm", None)
    dpath_arms = tmp_path / _CAMP / "_study" / "cmp_rm_arm" / "_phase" / "screen" / "_dataset" / "cub" / "_arm"
    assert (dpath_arms / "hp" / "_coord" / "base" / "_trial" / "1" / "trial_metadata.json").exists()

    del scheduled[:]
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_rm_arm", None)

    assert scheduled == []
    assert not (dpath_arms / "hp").exists()
    assert (dpath_arms / "sp" / "_coord" / "base" / "_trial" / "1" / "trial_metadata.json").exists()
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_rm_arm" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["base"]}}
    text = (tmp_path / _CAMP / "_study" / "cmp_rm_arm" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")
    assert "cub/hp/" not in text and "cub/sp/base/1 ---" in text


def test_run_study_prunes_removed_coord(tmp_path, monkeypatch) -> None:
    # a coord removed from a combo list: its dir goes from every arm on every dataset, the sibling coord stays
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=[{"loss.sim": ["cos", "geo"]}])
    cr.run_study(_CAMP, "cmp_rm_coord", None)

    del scheduled[:]
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=[{"loss.sim": ["cos"]}])
    cr.run_study(_CAMP, "cmp_rm_coord", None)

    assert scheduled == []
    dpath_coords = tmp_path / _CAMP / "_study" / "cmp_rm_coord" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert not (dpath_coords / "loss.sim--geo").exists()
    assert (dpath_coords / "loss.sim--cos" / "_trial" / "1" / "trial_metadata.json").exists()
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_rm_coord" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--cos"]}}


def test_run_study_prunes_removed_dataset(tmp_path, monkeypatch) -> None:
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub", "leps"),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_rm_dataset", None)

    del scheduled[:]
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    cr.run_study(_CAMP, "cmp_rm_dataset", None)

    assert scheduled == []
    dpath_datasets = tmp_path / _CAMP / "_study" / "cmp_rm_dataset" / "_phase" / "screen" / "_dataset"
    assert not (dpath_datasets / "leps").exists()
    assert (dpath_datasets / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1" / "trial_metadata.json").exists()
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_rm_dataset" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["base"]}}


def test_run_study_prunes_removed_seed(tmp_path, monkeypatch) -> None:
    # a relaunch whose config lowers n-trials-screen deletes the dropped seed's trial dir from every coord, records
    # the shrunk seed list, reselects each coord that lost a trial (its checkpoint selection and coord_summary aggregate
    # over its completed trials, and nothing new runs to redo them at) and drops the seed from the manifest
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    study = dict(n_trials_refine=None, trainval=False, datasets=("cub",),
                   ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, n_trials_screen=2, **study)
    cr.run_study(_CAMP, "cmp_rm_seed", None)
    dpath_arms = tmp_path / _CAMP / "_study" / "cmp_rm_seed" / "_phase" / "screen" / "_dataset" / "cub" / "_arm"
    assert (dpath_arms / "hp" / "_coord" / "base" / "_trial" / "2" / "trial_metadata.json").exists()

    reselected = []
    monkeypatch.setattr(cr, "update_chkpt_selection", lambda regimes, cfg_stats: reselected.append(("select", cr.ArtifactManager.dpath_coord)))
    monkeypatch.setattr(cr, "update_metric_stats", lambda regimes, cfg_stats: reselected.append(("stats", cr.ArtifactManager.dpath_coord)))
    del scheduled[:]
    _set_study(monkeypatch, n_trials_screen=1, **study)
    cr.run_study(_CAMP, "cmp_rm_seed", None)

    assert scheduled == []
    for arm in ("sp", "hp"):
        assert not (dpath_arms / arm / "_coord" / "base" / "_trial" / "2").exists()
        assert (dpath_arms / arm / "_coord" / "base" / "_trial" / "1" / "trial_metadata.json").exists()
    assert reselected == [(step, dpath_arms / arm / "_coord" / "base") for arm in ("sp", "hp") for step in ("select", "stats")]
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_rm_seed" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["seeds"] == [42] and meta["matrix"] == {"cub": {"sp": ["base"], "hp": ["base"]}}
    text = (tmp_path / _CAMP / "_study" / "cmp_rm_seed" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")
    assert "cub/sp/base/1 ---" in text and "cub/hp/base/1 ---" in text and "base/2" not in text


def test_run_study_drops_a_best_coord_mirror_when_a_coord_is_added(tmp_path, monkeypatch) -> None:
    # _arm/ARM/arm_summary/best_coord/ stands for an arm with every planned trial in: a coord added to it leaves the arm short
    # of its plan, so the mirror an earlier completion left is dropped as the new plan is applied -- before the added
    # coord's trial launches, not at the arm's next completed trial (report.update_best_coord rebuilds it once
    # the arm is whole again; these fake trials write no evals, so nothing here does)
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    study = dict(n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                   ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]])
    _set_study(monkeypatch, **study, hpo_coords=[{"loss.sim": ["cos"]}])
    cr.run_study(_CAMP, "cmp_best_coord", None)
    dpath_best = tmp_path / _CAMP / "_study" / "cmp_best_coord" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "arm_summary" / "best_coord"
    (dpath_best / "42" / "learning_curves").mkdir(parents=True)

    del scheduled[:]
    fake_trial, at_launch = cr._run_trial_subprocess, []
    monkeypatch.setattr(cr, "_run_trial_subprocess", lambda cfg_dict, spare_render_pid=None: (
        at_launch.append(dpath_best.exists()), fake_trial(cfg_dict, spare_render_pid)))
    _set_study(monkeypatch, **study, hpo_coords=[{"loss.sim": ["cos", "geo"]}])
    cr.run_study(_CAMP, "cmp_best_coord", None)

    assert scheduled == [("sp", "loss.sim--geo", "cub", 42)]  # only the added coord's trial ran
    assert at_launch == [False]  # the mirror was already gone when it launched
    assert not dpath_best.exists()


def _stub_img_cache_study(tmp_path, monkeypatch, use_img_cache: bool) -> None:
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {"leps": None, "cub": None}, "img_cache": tmp_path / "img_cache"})
    monkeypatch.setattr(cr, "_load_or_build_campaign_config", lambda camp_name: {
        "train": {"campaign": "c", "study": "s", "arm": "a", "coord": "c", "seed": 0, "dataset": "cub", "split": {"split": "main7", "train-pt": "train"}, "loss": {"crit": "bce", "sim": "cos", "loss1": {"targ": "sp"}}, "operational": {"dev": False, "del-base-eval-cache": None}},
        "hardware": {"max-retries": 2, "use-img-cache": use_img_cache},
        "manifold_viz": {},
        "model_specific": {},
        "reporting": {"eval": _EVAL_TOGGLES},
        "dev": {},
        "htargs": {"kernel": "bm", "exp": {"beta": 1.0}, "shuffle": False},
        "aliases": _ALIASES,
        "dataset_specific": {},
        "baseline_overrides": {},
        "live": {},
    })
    monkeypatch.setattr(cr, "_spawn_render", lambda *a, **k: None)


def test_run_study_use_img_cache_missing_pack_errors_before_trials(tmp_path, monkeypatch) -> None:
    _stub_img_cache_study(tmp_path, monkeypatch, use_img_cache=True)
    launched = []
    monkeypatch.setattr(cr, "_run_trial_subprocess", lambda *a, **k: launched.append(1))

    with pytest.raises(FileNotFoundError, match="cub"):
        _set_study(
            monkeypatch,
            n_trials_screen=1, n_trials_refine=None, trainval=False,
            datasets=("cub",),
            ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
            hpo_coords=_BASE_COORD,
        )
        cr.run_study(_CAMP, "cmp_ic_missing", None)
    assert launched == []


def test_run_study_use_img_cache_records_staging_runtime(tmp_path, monkeypatch) -> None:
    _stub_img_cache_study(tmp_path, monkeypatch, use_img_cache=True)
    (tmp_path / "img_cache" / "cub").mkdir(parents=True)
    (tmp_path / "img_cache" / "cub" / "meta.json").write_text("{}")
    monkeypatch.setattr(cr, "stage_img_cache", lambda ds: 1.2345)
    monkeypatch.setattr(cr, "_run_trial_subprocess", lambda cfg_dict, spare_render_pid=None: _leave_completed_trial(tmp_path, cfg_dict))

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False,
        datasets=("cub",),
        ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]],
        hpo_coords=_BASE_COORD,
    )
    cr.run_study(_CAMP, "cmp_ic_rt", None)

    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_ic_rt" / "_phase" / "screen" / "phase_metadata.json").read_text())
    # staged dataset gets round(seconds, 2); datasets not in this study stay null
    assert meta["runtime_img_cache"] == {"leps": None, "cub": 1.23}


@pytest.mark.parametrize("side", ["arm", "coord"])
def test_run_study_use_img_cache_override_checked_at_startup(tmp_path, monkeypatch, side: str) -> None:
    # baseline use_img_cache=False, but one arm (or one coord) enables it via hw.* override: the
    # missing-pack error must still fire at startup, before any trial launches
    _stub_img_cache_study(tmp_path, monkeypatch, use_img_cache=False)
    launched = []
    monkeypatch.setattr(cr, "_run_trial_subprocess", lambda *a, **k: launched.append(1))

    with pytest.raises(FileNotFoundError, match="cub"):
        _set_study(
            monkeypatch,
            n_trials_screen=1, n_trials_refine=None, trainval=False,
            datasets=("cub",),
            ablation_arms=[[{"hw.use-img-cache": True, "name": "ic"}]] if side == "arm" else [[{"loss.loss1.targ": "sp", "name": "sp"}]],
            hpo_coords=[{"hw.use-img-cache": [True]}] if side == "coord" else _BASE_COORD,
        )
        cr.run_study(_CAMP, "cmp_ic_override", None)
    assert launched == []


def _wire_queue(tmp_path, monkeypatch) -> Path:
    """Point the runner at a real config dir (campaign_queue.yaml + camps/ live under it) and an empty artifacts dir,
    resume studies by name and neutralize pytest's own argv; returns the config dir."""
    dpath_config = tmp_path / "config"
    (dpath_config / "campaigns").mkdir(parents=True)
    monkeypatch.setattr(cr, "paths", {"config": dpath_config, "artifacts": tmp_path / "artifacts"})
    monkeypatch.setattr(cr.sys, "argv", ["campaign_runner"])
    return dpath_config


def _write_queue(dpath_config: Path, entries: list[str]) -> None:
    (dpath_config / "campaign_queue.yaml").write_text(yaml.safe_dump({"campaigns": entries}))


_VALID_STUDY_YAML = ("active: true\nn-trials-screen: 1\nn-trials-refine: null\ntrainval: false\ndatasets: [cub]\n"
                       "baseline-overrides: []\nablation-arms: [[{name: s}]]\nhpo-coords: []\n")
_OFF_STUDY_YAML = _VALID_STUDY_YAML.replace("active: true", "active: false")  # the same study, switched off
# a switched-off draft: `active: false` on top of a file that is no valid StudyConfig (most fields missing)
_DRAFT_STUDY_YAML = "active: false\nn-trials-screen: 1\n"


def _add_study_config(dpath_config: Path, *names: str, text: str = _VALID_STUDY_YAML) -> None:
    """Write the study yaml config/campaigns/CAMP/STUDY.yaml of each of `names`, given as 'CAMP/STUDY'."""
    for name in names:
        fpath = dpath_config / "campaigns" / f"{name}.yaml"
        fpath.parent.mkdir(exist_ok=True)
        fpath.write_text(text)


def _stub_runs(monkeypatch, on_run=None, plan_changed=lambda camp_name, study_name: False, n_trials=1) -> list[tuple[str, str]]:
    """Stub cr._study_steps with steps that just record the (campaign, study) of every trial they 'run' -- `n_trials`
    per launch (an int, or {(campaign, study): n}), control handed back after each as the real steps do, the study
    then over ('complete') -- and cr._plan_changed with `plan_changed(camp_name, study_name)` (nothing changed, by
    default); `on_run(camp_name, study_name)`, called while each such trial 'runs', can rewrite campaign_queue.yaml
    or the study yamls to simulate live edits. Returns the record list: one entry per trial, in the order run."""
    ran = []

    def _fake_study_steps(camp_name: str, study_name: str, render_proc):
        for _ in range(n_trials if isinstance(n_trials, int) else n_trials[(camp_name, study_name)]):
            ran.append((camp_name, study_name))
            if on_run is not None:
                on_run(camp_name, study_name)
            render_proc = yield render_proc
        return "complete", render_proc

    monkeypatch.setattr(cr, "_study_steps", _fake_study_steps)
    monkeypatch.setattr(cr, "_plan_changed", plan_changed)
    return ran


def test_queue_entries_leave_out_the_campaigns_baseline_overrides(tmp_path, monkeypatch) -> None:
    # config/campaigns/CAMP/_baseline_overrides.yaml sits among the study yamls but is the campaign's own: it is no
    # queue entry, and is not offered as a study
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/one", "a/two")
    _add_study_config(dpath_config, "a/_baseline_overrides", text="baseline-overrides: []\n")
    _write_queue(dpath_config, ["a"])

    assert cr._queue_entries() == [("a", "one"), ("a", "two")]
    with pytest.raises(SystemExit, match="Available studies of 'a': one, two$"):
        cr._load_study_config("a", "gone")


def test_main_runs_queue_in_order_and_picks_up_added_entries(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", "b/study", "c/study")
    _write_queue(dpath_config, ["a", "b"])

    # c is appended while a runs -- the re-read before each trial picks it up
    def _append_during_a(camp_name: str, study_name: str) -> None:
        if camp_name == "a":
            _write_queue(dpath_config, ["a", "b", "c"])

    ran = _stub_runs(monkeypatch, on_run=_append_during_a)
    cr.main()
    assert ran == [("a", "study"), ("b", "study"), ("c", "study")]


def test_main_picks_up_entries_inserted_at_any_position(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", "b/study", "c/study", "d/study")
    _write_queue(dpath_config, ["a", "b"])

    # while a's first trial runs, c is inserted at the front and d in the middle: the queue is read again before
    # every trial, and the trial goes to the earliest entry with one to run -- so c runs next, ahead of a's second
    # trial, a goes on from where it was once c is over, and d runs ahead of b
    def _insert_during_a(camp_name: str, study_name: str) -> None:
        if camp_name == "a":
            _write_queue(dpath_config, ["c", "a", "d", "b"])

    ran = _stub_runs(monkeypatch, on_run=_insert_during_a, n_trials=2)
    cr.main()
    assert [camp_name for camp_name, _ in ran] == ["a", "c", "c", "a", "d", "d", "b", "b"]


def test_main_duplicate_entry_queues_a_second_run(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a", "a"])

    ran = _stub_runs(monkeypatch)
    cr.main()
    assert ran == [("a", "study"), ("a", "study")]


def test_main_runs_a_campaigns_active_studies_in_name_order(tmp_path, monkeypatch, capsys) -> None:
    # a queued campaign stands for the studies under its config dir, in name order, less those switched off
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/c", "camp/a")
    _add_study_config(dpath_config, "camp/b", text=_OFF_STUDY_YAML)
    _write_queue(dpath_config, ["camp"])

    ran = _stub_runs(monkeypatch)
    cr.main()
    assert ran == [("camp", "a"), ("camp", "c")]
    out = capsys.readouterr().out
    assert "campaign_queue: launching 'camp/a'" in out and "campaign_queue: launching 'camp/c'" in out and "camp/b" not in out
    assert "campaign_queue: drained -- 2 studies run" in out


def test_main_picks_up_a_study_yaml_added_while_another_runs(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/b", "camp/d")
    _write_queue(dpath_config, ["camp"])

    # while b's first trial runs, a and c are saved into the campaign's config dir: the re-read before the next trial
    # finds them, each at its place by name -- so a, ahead of the study under way, gets that trial and runs to its
    # end before b goes on, and c runs between b and d
    def _add_during_b(camp_name: str, study_name: str) -> None:
        if study_name == "b":
            _add_study_config(dpath_config, "camp/a", "camp/c")

    ran = _stub_runs(monkeypatch, on_run=_add_during_b, n_trials=2)
    cr.main()
    assert [study_name for _, study_name in ran] == ["b", "a", "a", "b", "c", "c", "d", "d"]


def test_main_picks_up_a_study_switched_on_while_another_runs(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a")
    _add_study_config(dpath_config, "camp/b", text=_OFF_STUDY_YAML)
    _write_queue(dpath_config, ["camp"])

    def _switch_b_on_during_a(camp_name: str, study_name: str) -> None:
        if study_name == "a":
            _add_study_config(dpath_config, "camp/b")

    ran = _stub_runs(monkeypatch, on_run=_switch_b_on_during_a)
    cr.main()
    assert ran == [("camp", "a"), ("camp", "b")]


def test_main_turns_to_an_earlier_study_switched_on_and_resumes_one_switched_off_where_it_was(tmp_path, monkeypatch, capsys) -> None:
    # the next trial always goes to the earliest study in the queue with one to run: a, switched on while b (after it
    # by name) is under way, gets the trial after b's current one. Switched off again it is no entry, and b goes on --
    # but it is not forgotten: its steps stay where they are, so switched back on (while c runs) it goes on from its
    # second trial, launched once in all, and c resumes when a is over
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", text=_OFF_STUDY_YAML)
    _add_study_config(dpath_config, "camp/b", "camp/c")
    _write_queue(dpath_config, ["camp"])

    def _switch_a(camp_name: str, study_name: str) -> None:
        nth = (study_name, ran.count((camp_name, study_name)))  # the trial under way: the study's nth
        if nth in (("b", 1), ("c", 1)):  # on while b's first trial runs, and again while c's does...
            _add_study_config(dpath_config, "camp/a")
        elif nth == ("a", 1):  # ...off in between, a trial into its run
            _add_study_config(dpath_config, "camp/a", text=_OFF_STUDY_YAML)

    ran = _stub_runs(monkeypatch, on_run=_switch_a, n_trials=2)
    cr.main()
    assert [study_name for _, study_name in ran] == ["b", "a", "b", "c", "a", "c"]
    out = capsys.readouterr().out
    assert out.count("campaign_queue: launching 'camp/a'") == 1 and "relaunching" not in out
    assert "campaign_queue: drained -- 3 studies run" in out


def test_main_turns_to_a_study_of_an_earlier_campaign_switched_on(tmp_path, monkeypatch, capsys) -> None:
    # the order is the queue's: its campaigns as listed, then each one's studies by name. With c2's study under way,
    # a study of c1 -- listed first, whatever its name -- that is switched on gets the next trial; switched off, it
    # leaves the turn to c2's; switched back on, it goes on from where it was
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c1/z", text=_OFF_STUDY_YAML)
    _add_study_config(dpath_config, "c2/a")
    _write_queue(dpath_config, ["c1", "c2"])

    def _switch_z(camp_name: str, study_name: str) -> None:
        nth = (camp_name, ran.count((camp_name, study_name)))
        if nth in (("c2", 1), ("c2", 2)):
            _add_study_config(dpath_config, "c1/z")
        elif nth == ("c1", 1):
            _add_study_config(dpath_config, "c1/z", text=_OFF_STUDY_YAML)

    ran = _stub_runs(monkeypatch, on_run=_switch_z, n_trials={("c1", "z"): 2, ("c2", "a"): 3})
    cr.main()
    assert ran == [("c2", "a"), ("c1", "z"), ("c2", "a"), ("c1", "z"), ("c2", "a")]
    out = capsys.readouterr().out
    assert out.count("campaign_queue: launching 'c1/z'") == 1 and out.count("campaign_queue: launching 'c2/a'") == 1
    assert "campaign_queue: drained -- 2 studies run" in out


def test_main_launches_a_study_again_that_its_own_read_caught_switched_off(tmp_path, monkeypatch, capsys) -> None:
    # the one way a study is forgotten as a run: its steps end 'inactive' -- its own read of the yaml caught the
    # switch (_phase_steps) before the queue's did. Still (or again) an entry afterwards, it is launched anew
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a")
    _write_queue(dpath_config, ["camp"])
    outcomes = iter(["inactive", "complete"])
    launched = []

    def _fake_study_steps(camp_name: str, study_name: str, render_proc):
        launched.append((camp_name, study_name))
        render_proc = yield render_proc
        return next(outcomes), render_proc

    monkeypatch.setattr(cr, "_study_steps", _fake_study_steps)
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    cr.main()
    assert launched == [("camp", "a"), ("camp", "a")]
    assert "campaign_queue: drained -- 2 studies run" in capsys.readouterr().out


def test_main_campaign_queued_twice_runs_each_of_its_studies_twice(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", "camp/b")
    _write_queue(dpath_config, ["camp", "camp"])

    ran = _stub_runs(monkeypatch)
    cr.main()
    assert ran == [("camp", "a"), ("camp", "b"), ("camp", "a"), ("camp", "b")]


@pytest.mark.parametrize("interrupt", ["returns_interrupted", "raises"])
def test_main_interrupted_study_stops_the_queue(tmp_path, monkeypatch, capsys, interrupt: str) -> None:
    # both interrupt shapes stop the queue: the steps' caught-interrupt outcome 'interrupted', and a raw
    # KeyboardInterrupt from an unguarded window (e.g. between trials)
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", "b/study")
    _write_queue(dpath_config, ["a", "b"])

    ran = []

    def _fake_study_steps(camp_name: str, study_name: str, render_proc):
        ran.append(camp_name)
        render_proc = yield render_proc  # its first trial runs to its end; the interrupt comes during the second
        if interrupt == "raises":
            raise KeyboardInterrupt
        return "interrupted", render_proc

    monkeypatch.setattr(cr, "_study_steps", _fake_study_steps)
    cr.main()
    assert ran == ["a"]
    out = capsys.readouterr().out
    assert "campaign_queue: 'a/study' interrupted -- exiting queue" in out and "drained" not in out


def test_main_empty_queue_exits_immediately(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    (dpath_config / "campaign_queue.yaml").write_text("campaigns:\n")  # blank list parses to None

    ran = _stub_runs(monkeypatch)
    cr.main()
    assert ran == []


def test_main_relaunches_a_run_study_whose_plan_changed_before_the_next_entry(tmp_path, monkeypatch, capsys) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", "b/study", "c/study")
    _write_queue(dpath_config, ["a", "b", "c"])

    # a's yaml is edited, changing its plan, while b's first trial runs: a -- over, but ahead of b in the queue -- is
    # relaunched at the next trial boundary, before b's second trial, and c is launched once both are over
    edited = set()

    def _on_run(camp_name: str, study_name: str) -> None:
        if camp_name == "b" and ran.count(("b", "study")) == 1:
            _add_study_config(dpath_config, "a/study", text=_VALID_STUDY_YAML.replace("n-trials-screen: 1", "n-trials-screen: 2"))
            edited.add("a")

    def _plan_changed(camp_name, study_name) -> bool:
        if camp_name not in edited:
            return False
        edited.remove(camp_name)
        return True

    ran = _stub_runs(monkeypatch, on_run=_on_run, plan_changed=_plan_changed, n_trials={("a", "study"): 1, ("b", "study"): 2, ("c", "study"): 1})
    cr.main()
    assert ran == [("a", "study"), ("b", "study"), ("a", "study"), ("b", "study"), ("c", "study")]
    out = capsys.readouterr().out
    assert out.count("campaign_queue: relaunching 'a/study' -- its plan changed since it ran") == 1
    assert "campaign_queue: drained -- 3 studies run" in out  # a relaunch is no further study


_PLAN_SPEC = dict(
    n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
    ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=[{"loss.sim": ["cos"]}],
)


@pytest.mark.parametrize("edit, expected", [
    ({}, False),
    ({"hpo_coords": [{"loss.sim": ["cos", "geo"]}]}, True),
    ({"n_trials_screen": 2}, True),
    ({"datasets": ("cub", "leps")}, True),
    ({"ablation_arms": [[{"loss.loss1.targ": "sp", "name": "sp"}]]}, True),
    ({"n_trials_refine": 1}, True),
], ids=["unchanged", "coord_added", "seed_added", "dataset_added", "arm_removed", "refine_switched_on"])
def test_plan_changed_compares_the_yaml_to_the_recorded_plans(tmp_path, monkeypatch, edit, expected) -> None:
    """Once a study has run, an edit of its yaml that changes a reachable phase's plan -- an item or a seed added or
    removed, a phase switched on (no record yet) -- reads as changed; the unedited yaml doesn't."""
    _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, **_PLAN_SPEC)
    cr.run_study(_CAMP, "cmp_plan", None)
    # the refine plan picks each arm's screening best (report.pick_best_coords reads real stats)
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "loss.sim--cos", ("hp", "cub"): "loss.sim--cos"})

    _set_study(monkeypatch, **{**_PLAN_SPEC, **edit})
    assert cr._plan_changed(_CAMP, "cmp_plan") is expected


def test_plan_changed_on_a_removed_seed(tmp_path, monkeypatch) -> None:
    # a lowered seed count reads as a changed plan like any removal: the queue relaunches the study to prune it
    _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, **{**_PLAN_SPEC, "n_trials_screen": 2})
    cr.run_study(_CAMP, "cmp_plan_rm_seed", None)

    _set_study(monkeypatch, **{**_PLAN_SPEC, "n_trials_screen": 1})
    assert cr._plan_changed(_CAMP, "cmp_plan_rm_seed") is True


def test_plan_changed_tolerates_an_invalid_yaml(tmp_path, monkeypatch, capsys) -> None:
    _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, **_PLAN_SPEC)
    cr.run_study(_CAMP, "cmp_plan_bad", None)

    # an invalid yaml (here an arm added under a duplicate name) is refused as at a launch: reported, and the
    # study not relaunched
    _set_study(monkeypatch, **{**_PLAN_SPEC, "ablation_arms": [[*_PLAN_SPEC["ablation_arms"][0], {"loss.loss1.targ": "phylo", "name": "hp"}]]})
    capsys.readouterr()
    assert cr._plan_changed(_CAMP, "cmp_plan_bad") is False
    assert f"campaign_queue: '{_CAMP}/cmp_plan_bad' config invalid -- not relaunched until it is fixed" in capsys.readouterr().out


def test_plan_changed_stops_at_an_incomplete_earlier_phase(tmp_path, monkeypatch) -> None:
    """A study stuck at a screening trial that failed for good is relaunched for a screening addition, not for a
    refine phase it can't reach yet -- else the queue would relaunch it over and over."""
    _setup_completing_study(tmp_path, monkeypatch)
    run_trial = cr._run_trial_subprocess

    def _fail_hp(cfg_dict, spare_render_pid=None):
        if cfg_dict["arm"] != "hp":
            return run_trial(cfg_dict, spare_render_pid)
        d = _dpath_trial(tmp_path, cfg_dict)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "trial_metadata.json", "w") as f:
            json.dump({"dataset": "cub", "complete": False, "killed": False, "runtime": {"trial": "3661.0"}, "progress": {"epoch": 1, "n_epochs": 35, "n_examps_seen": 200_000}, "n_crashes": {"ram": 0, "vram": 0, "other": 0}}, f)
        raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fail_hp)
    _set_study(monkeypatch, **_PLAN_SPEC)
    cr.run_study(_CAMP, "cmp_plan_fail", None)
    assert cr._plan_changed(_CAMP, "cmp_plan_fail") is False

    monkeypatch.setattr(cr, "pick_best_coords", lambda: pytest.fail("no pick from an incomplete screening phase"))
    _set_study(monkeypatch, **{**_PLAN_SPEC, "n_trials_refine": 1})
    assert cr._plan_changed(_CAMP, "cmp_plan_fail") is False

    _set_study(monkeypatch, **{**_PLAN_SPEC, "hpo_coords": [{"loss.sim": ["cos", "geo"]}]})
    assert cr._plan_changed(_CAMP, "cmp_plan_fail") is True


def _study_yaml(arm: str, **spec) -> str:
    """The text of a study yaml the runner can run for real (_setup_completing_study): one arm, named `arm`, on the
    base coord over cub, one screening trial and no refine phase -- with `spec` (StudyConfig's fields) laid over it."""
    return yaml.safe_dump(yaml_keys({"active": True, "baseline_overrides": [], "n_trials_screen": 1, "n_trials_refine": None, "trainval": False,
                                     "datasets": ["cub"], "ablation_arms": [[{"loss.loss1.targ": "sp", "name": arm}]], "hpo_coords": _BASE_COORD, **spec}))


def _wire_real_queue(tmp_path, monkeypatch) -> tuple[Path, list]:
    """_wire_queue + _setup_completing_study: main() run end to end over real study yamls -- the real steps
    (_study_steps), fake trials that complete cleanly -- with the artifacts under tmp_path itself. Returns (the config
    dir, the list of (arm, coord, dataset, seed) tuples each launched trial was invoked with)."""
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    monkeypatch.setattr(cr, "paths", {**cr.paths, "config": dpath_config})
    monkeypatch.setattr(cr, "_clock_phase", None)  # a session's own: no trial launched yet
    return dpath_config, scheduled


def _refuse_configs(monkeypatch, refused) -> None:
    """Have the config construction a study is validated by (get_config_train) refuse every trial config that
    `refused(cfg_dict)` picks out."""
    def _get_config_train(cfg_dict):
        if refused(cfg_dict):
            raise ValueError("refused")
    monkeypatch.setattr(cr, "get_config_train", _get_config_train)


def test_a_campaigns_first_launch_validates_every_study_switched_on_before_anything_is_written(tmp_path, monkeypatch) -> None:
    # a campaign's first launch builds every arm x coord's config of EVERY study of it that is switched on -- not only
    # the one being launched -- before anything of the campaign is written: with one of them invalid nothing is
    # launched and nothing frozen, the study at fault is named, and one switched off (a draft) is not looked at.
    # The yaml fixed, the campaign launches, and freezes its config and the launched study's
    dpath_config, scheduled = _wire_real_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/one", text=_study_yaml("ok"))
    _add_study_config(dpath_config, "a/two", text=_study_yaml("bad"))
    _add_study_config(dpath_config, "a/off", text=_study_yaml("bad", active=False))
    _add_study_config(dpath_config, "a/draft", text=_DRAFT_STUDY_YAML)
    _refuse_configs(monkeypatch, lambda cfg_dict: cfg_dict["arm"] == "bad")

    with pytest.raises(ValueError, match=r"campaign 'a' is not launched -- 1 of its studies.*\n  two: invalid config for arm 'bad'"):
        cr.run_study("a", "one", None)
    assert scheduled == [] and not (tmp_path / "a").exists()

    _add_study_config(dpath_config, "a/two", text=_study_yaml("fixed"))
    assert cr.run_study("a", "one", None)[0] and scheduled == [("ok", "base", "cub", 42)]
    assert (tmp_path / "a" / "camp_baseline_config.json").exists() and (tmp_path / "a" / "_study" / "one" / "study_baseline_config.json").exists()
    assert not (tmp_path / "a" / "_study" / "two").exists()  # validated with the campaign, launched in its own turn


def test_a_study_that_does_not_validate_at_its_first_launch_is_not_frozen(tmp_path, monkeypatch) -> None:
    # a study launched into a campaign already frozen (switched on, or added, since) is validated before its own
    # config is: one whose baseline-overrides build no config leaves nothing of itself behind -- so the yaml is
    # fixed and the study launched again, under the baseline-overrides it reads then
    _setup_completing_study(tmp_path, monkeypatch)
    fake_ok, trained_under = cr._run_trial_subprocess, []

    def _record(cfg_dict: dict, spare_render_pid=None):
        trained_under.append((cfg_dict["study"], cfg_dict["loss"]["sim"]))
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _record)
    study = dict(n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, **study)
    cr.run_study(_CAMP, "cmp_first", None)  # the campaign's first launch: its config is frozen
    _refuse_configs(monkeypatch, lambda cfg_dict: cfg_dict["loss"]["sim"] == "no-such-sim")

    _set_study(monkeypatch, baseline_overrides=[{"loss.sim": "no-such-sim"}], **study)
    with pytest.raises(ValueError, match="invalid config for arm 'sp'"):
        cr.run_study(_CAMP, "cmp_late", None)
    assert not (tmp_path / _CAMP / "_study" / "cmp_late").exists()

    _set_study(monkeypatch, baseline_overrides=[{"loss.sim": "geo"}], **study)
    cr.run_study(_CAMP, "cmp_late", None)
    assert trained_under == [("cmp_first", "cos"), ("cmp_late", "geo")]
    assert json.loads((tmp_path / _CAMP / "_study" / "cmp_late" / "study_baseline_config.json").read_text())["frozen"]["train"]["loss"]["sim"] == "geo"


def test_main_runs_the_trials_added_to_a_finished_study_ahead_of_the_running_ones_next_trial(tmp_path, monkeypatch) -> None:
    """End to end: a runs, then b's first trial; while that runs, a's yaml gains a coord. a -- over, but ahead of b in
    the queue -- is relaunched for the added trial at the next trial boundary -- its recorded matrix grows -- then b
    runs its second trial and the queue drains."""
    dpath_config, scheduled = _wire_real_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", text=_study_yaml("sp_a", hpo_coords=[{"loss.sim": ["cos"]}]))
    _add_study_config(dpath_config, "b/study", text=_study_yaml("sp_b", n_trials_screen=2))
    _write_queue(dpath_config, ["a", "b"])
    run_trial = cr._run_trial_subprocess

    def _edit_a_during_b(cfg_dict, spare_render_pid=None):
        run_trial(cfg_dict, spare_render_pid)
        if (cfg_dict["campaign"], cfg_dict["seed"]) == ("b", 42):
            _add_study_config(dpath_config, "a/study", text=_study_yaml("sp_a", hpo_coords=[{"loss.sim": ["cos", "geo"]}]))

    monkeypatch.setattr(cr, "_run_trial_subprocess", _edit_a_during_b)
    cr.main()
    assert scheduled == [("sp_a", "loss.sim--cos", "cub", 42), ("sp_b", "base", "cub", 42), ("sp_a", "loss.sim--geo", "cub", 42), ("sp_b", "base", "cub", 43)]
    with open(tmp_path / "a" / "_study" / "study" / "_phase" / "screen" / "phase_metadata.json") as f:
        assert json.load(f)["matrix"] == {"cub": {"sp_a": ["loss.sim--cos", "loss.sim--geo"]}}


def test_main_carries_the_inflight_render_across_a_campaign_boundary(tmp_path, monkeypatch) -> None:
    # end to end over two queued campaigns: the render that the last trial of c1's study spawns is not drained as c1
    # ends -- it is handed, still running, into c2's first study, exactly as across a study boundary: that study's plan
    # application leaves another study's render alone (_reconcile_render), its trial launches with the render in
    # flight (spared: _run_trial_subprocess's spare_render_pid), and the one drain comes when the queue has run dry
    dpath_config, _ = _wire_real_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c1/study", text=_study_yaml("sp_1"))
    _add_study_config(dpath_config, "c2/study", text=_study_yaml("sp_2"))
    _write_queue(dpath_config, ["c1", "c2"])
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: dpath_trial.relative_to(tmp_path).parts[0] == "c1")  # c1's trial has viz to render
    spawned, waits, kills = [], [], []

    def spawn_render(camp_name, study_name, phase, trial):
        spawned.append(_TimedRender(camp_name, study_name, phase, trial, waits))
        return spawned[-1]

    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    monkeypatch.setattr(cr, "_kill_render", kills.append)
    run_trial, at_launch = cr._run_trial_subprocess, []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        at_launch.append((cfg_dict["campaign"], spare_render_pid, [render.running for render in spawned], list(waits)))
        run_trial(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    cr.main()

    assert [(render.camp_name, render.study_name, render.phase, render.trial) for render in spawned] == [("c1", "study", "screen", ("cub", "sp_1", "base", 42))]
    # c2's trial launched with c1's render handed in: in flight, spared, and neither waited on nor killed
    assert at_launch == [("c1", None, [], []), ("c2", _TimedRender.pid, [True], [])]
    assert kills == []
    assert waits == [(("cub", "sp_1", "base", 42), None)]  # the one drain, at the queue's end


@pytest.mark.parametrize("ends", ["while_the_next_study_runs", "at_the_drain"])
def test_main_rewrites_the_phase_manifest_once_the_carried_render_has_ended(tmp_path, monkeypatch, ends: str) -> None:
    # a trial stands under Post-Render in its phase's manifest until its render is over, and that manifest is otherwise
    # rewritten only at its own phase's trial starts and ends. A render that outlives its phase's last trial -- carried
    # into the next study, or drained as the queue ends -- would leave the trial there for good: the queue rewrites the
    # phase's manifest itself once the render has ended (_settle_render), once
    dpath_config, _ = _wire_real_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c1/study", text=_study_yaml("sp_1"))
    _add_study_config(dpath_config, "c2/study", text=_study_yaml("sp_2", n_trials_screen=2))
    _write_queue(dpath_config, ["c1", "c2"])
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: dpath_trial.relative_to(tmp_path).parts[0] == "c1")  # c1's trial has viz to render
    fpath_manifest = tmp_path / "c1" / "_study" / "study" / "_phase" / "screen" / "phase_manifest.log"
    spawned, waits = [], []

    class _Render(_TimedRender):
        def end(self):  # the render's last step (tools.regen_manifold_viz.render_trial): its trial owes it no more
            rel = cr._render_trial_rel(self.camp_name, self.study_name, self.phase, self.trial)
            with update_json(tmp_path / rel / "trial_metadata.json") as metadata_trial:
                metadata_trial["render_owed"] = False
            self.running = False

        def wait(self, timeout=None):
            if self.running:
                self.end()
            return super().wait(timeout)

    def spawn_render(camp_name, study_name, phase, trial):
        spawned.append(_Render(camp_name, study_name, phase, trial, waits))
        return spawned[-1]

    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    settle, settled = cr._settle_render, []
    monkeypatch.setattr(cr, "_settle_render", lambda render_proc: (settled.append(render_proc), settle(render_proc)))
    run_trial, manifests = cr._run_trial_subprocess, {}

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        if cfg_dict["campaign"] == "c2":
            manifests[cfg_dict["seed"]] = fpath_manifest.read_text(encoding="utf-8")  # c1's, as each trial of c2 launches
            if cfg_dict["seed"] == 42 and ends == "while_the_next_study_runs":
                spawned[0].end()
        run_trial(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    cr.main()

    owed = "🎨 Post-Render:\ncub/sp_1/base/1 --- 0-01:01:01\n"
    done = "✅ Completed:\ncub/sp_1/base/1 --- 0-01:01:01\n\n🎨 Post-Render:\n\n"
    assert owed in manifests[42]  # c1 is over, its trial's render in flight
    # a render over by c2's second trial has had c1's manifest rewritten on the spot -- no trial of c1 is left to do it
    assert (done if ends == "while_the_next_study_runs" else owed) in manifests[43]
    assert done in fpath_manifest.read_text(encoding="utf-8")  # either way, once the queue has drained
    assert len(spawned) == 1 and settled == spawned  # once: not again at the drain


def test_start_clock_starts_the_sessions_own_clock_and_keeps_the_elapsed_time(tmp_path, monkeypatch) -> None:
    # a phase's duration adds up over its launches and its sessions: time.pkl is created at zero at the phase's first
    # launch, and every start from then on sets the starting session's own clock to now -- the accumulated time kept,
    # and the other sessions' clocks: the time between a session's launches is not the phase's, and no session's
    # start takes anything off another's
    dpath_phase = tmp_path / "screen"
    dpath_phase.mkdir()
    monkeypatch.setenv(cr.ENV_SESSION, "me")

    time_before = time.time()
    cr._start_clock(dpath_phase)  # the phase's first launch
    clock = load_pickle(dpath_phase / "time.pkl")
    assert clock["elapsed"] == 0.0 and list(clock["last_updated"]) == ["me"]
    assert time_before <= clock["last_updated"]["me"] <= time.time()

    # as checkpoint stamps left it, long ago: this session's and another's
    save_pickle({"last_updated": {"me": 1_000.0, "other": 2_000.0}, "elapsed": 77.0}, dpath_phase / "time.pkl")
    time_before = time.time()
    cr._start_clock(dpath_phase)
    clock = load_pickle(dpath_phase / "time.pkl")
    assert clock["elapsed"] == 77.0 and clock["last_updated"]["other"] == 2_000.0
    assert time_before <= clock["last_updated"]["me"] <= time.time()

    monkeypatch.setenv(cr.ENV_SESSION, "new")  # a relaunch: a session of its own
    cr._start_clock(dpath_phase)
    assert load_pickle(dpath_phase / "time.pkl") == {"elapsed": 77.0, "last_updated": {**clock["last_updated"], "new": pytest.approx(time.time(), abs=60)}}


def test_clock_in_restarts_the_clock_of_a_phase_the_last_trial_was_not_of(tmp_path, monkeypatch) -> None:
    # a phase's duration is accumulated by its trials' checkpoint stamps, each adding the time since the session's
    # last (time.pkl's last_updated) -- right while its trials run back to back. A trial launched after another
    # phase's has the session's clock on its phase restarted from now, so the time spent elsewhere is not added, and
    # the elapsed time kept; consecutive trials of one phase leave the clock alone, as does a session's first trial
    monkeypatch.setattr(cr, "_clock_phase", None)
    monkeypatch.setenv(cr.ENV_SESSION, "me")
    dpath_a, dpath_b = tmp_path / "a", tmp_path / "b"
    stamped = {"last_updated": {"me": 1_000.0}, "elapsed": 77.0}  # as a trial's last checkpoint stamp left it, long ago
    for dpath_phase in (dpath_a, dpath_b):
        dpath_phase.mkdir()
        save_pickle(stamped, dpath_phase / "time.pkl")
    clock = lambda dpath_phase: load_pickle(dpath_phase / "time.pkl")

    cr._clock_in(dpath_a)  # the session's first trial
    cr._clock_in(dpath_a)  # ...and the next, of the same phase
    assert clock(dpath_a) == stamped

    time_before = time.time()
    cr._clock_in(dpath_b)  # another phase's trial: b's first
    assert clock(dpath_b)["elapsed"] == 77.0 and time_before <= clock(dpath_b)["last_updated"]["me"] <= time.time()
    assert clock(dpath_a) == stamped  # the phase turned away from is not touched

    cr._clock_in(dpath_a)  # back to a
    assert clock(dpath_a)["elapsed"] == 77.0 and time_before <= clock(dpath_a)["last_updated"]["me"] <= time.time()


def test_main_restarts_a_phases_clock_when_the_queue_turns_back_to_its_study(tmp_path, monkeypatch) -> None:
    # end to end: a, ahead of b in the queue, is switched on while b's second trial runs and gets the next trial. The
    # time that took is not b's: as b's third trial launches, b's clock is restarted from now, its elapsed time kept
    # (_clock_in) -- whereas between b's first two trials, run back to back, it was left as the first's stamps had it
    dpath_config, scheduled = _wire_real_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", text=_study_yaml("sp_a", active=False))
    _add_study_config(dpath_config, "camp/b", text=_study_yaml("sp_b", n_trials_screen=3))
    _write_queue(dpath_config, ["camp"])
    monkeypatch.setenv(cr.ENV_SESSION, "me")
    stamped = {"last_updated": {"me": 1_000.0}, "elapsed": 77.0}  # as a trial's last checkpoint stamp leaves its phase's clock -- here: long ago
    run_trial, clocks = cr._run_trial_subprocess, []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        fpath_clock = tmp_path / "camp" / "_study" / cfg_dict["study"] / "_phase" / "screen" / "time.pkl"
        clocks.append(load_pickle(fpath_clock))  # the phase's clock as the trial launches
        run_trial(cfg_dict, spare_render_pid)
        save_pickle(stamped, fpath_clock)
        if (cfg_dict["study"], cfg_dict["seed"]) == ("b", 43):
            _add_study_config(dpath_config, "camp/a", text=_study_yaml("sp_a"))

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    time_before = time.time()
    cr.main()

    assert scheduled == [("sp_b", "base", "cub", 42), ("sp_b", "base", "cub", 43), ("sp_a", "base", "cub", 42), ("sp_b", "base", "cub", 44)]
    assert clocks[1] == stamped  # b's second trial follows its first
    assert clocks[3]["elapsed"] == 77.0 and clocks[3]["last_updated"]["me"] >= time_before  # b's third follows a's


def test_main_keeps_the_summary_manifests_up_to_date_with_every_trial(tmp_path, monkeypatch) -> None:
    # end to end, a study with a refine phase: its study_manifest.log and its campaign's camp_manifest.log are there
    # from the study's first plan application on (_apply_plan), before a trial of it has run, and are rewritten after
    # every trial (main) -- so they read right as each trial launches and once the queue has drained. The refine
    # pick's screening trial, copied into the refine tree, is in refine's own count and once in the campaign's
    dpath_config, scheduled = _wire_real_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "loss.sim--geo"})
    _add_study_config(dpath_config, "camp/run", text=_study_yaml("sp", n_trials_refine=2, hpo_coords=_COORDS_SIM))
    _add_study_config(dpath_config, "camp/draft", text=_DRAFT_STUDY_YAML)
    _write_queue(dpath_config, ["camp"])
    fpath_study, fpath_camp = tmp_path / "camp" / "_study" / "run" / "study_manifest.log", tmp_path / "camp" / "camp_manifest.log"
    read = lambda: (fpath_study.read_text(encoding="utf-8"), fpath_camp.read_text(encoding="utf-8"))
    run_trial, at_launch = cr._run_trial_subprocess, []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        at_launch.append(read())
        run_trial(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    cr.main()

    def summary(screen: int, refine: int, total: int) -> tuple[str, str]:
        return (f"run\n\nScreen --- [{screen}/2]\nRefine --- [{refine}/2]\n",
                f"camp\n\ndraft --- [n/a] --- INACTIVE\nrun ----- [{total}/3]\n")

    assert scheduled == [("sp", "loss.sim--cos", "cub", 42), ("sp", "loss.sim--geo", "cub", 42), ("sp", "loss.sim--geo", "cub", 43)]
    assert at_launch == [summary(0, 0, 0), summary(1, 0, 1), summary(2, 1, 2)]
    assert read() == summary(2, 2, 3)
    assert not (tmp_path / "camp" / "_study" / "draft").exists()  # nothing is created for a study never launched


def test_main_rejects_arguments(tmp_path, monkeypatch) -> None:
    _wire_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(cr.sys, "argv", ["campaign_runner", "--dev"])
    with pytest.raises(SystemExit, match="campaign_queue"):
        cr.main()


def test_main_invalid_next_entry_fails_before_running_anything(tmp_path, monkeypatch) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _write_queue(dpath_config, ["missing"])

    ran = _stub_runs(monkeypatch)
    with pytest.raises(SystemExit, match="Campaign config dir not found"):
        cr.main()
    assert ran == []


def test_main_invalid_pending_entry_is_reported_once_and_passed_over(tmp_path, monkeypatch, capsys) -> None:
    # a bad entry behind a valid one never takes the running queue down: it is reported -- once, not before every
    # trial -- and passed over; left unfixed, the queue drains without it
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a", "missing"])

    ran = _stub_runs(monkeypatch, n_trials=3)
    cr.main()
    assert ran == [("a", "study")] * 3
    out = capsys.readouterr().out
    assert out.count("campaign_queue: entry 'missing' is invalid -- passed over until it is fixed: Campaign config dir not found") == 1
    assert "campaign_queue: drained -- 1 study run" in out


def test_main_picks_up_an_invalid_entry_added_ahead_of_the_running_study_once_it_is_fixed(tmp_path, monkeypatch, capsys) -> None:
    # a bad addition at the very head of a queue that is running is passed over like any other -- only a session's
    # launch fails on the entry about to run -- and, once fixed in place, is an entry like any other: ahead of the
    # study under way, it gets the next trial
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _write_queue(dpath_config, ["a"])

    def _edit(camp_name: str, study_name: str) -> None:
        nth = (camp_name, ran.count((camp_name, study_name)))
        if nth == ("a", 1):  # queued ahead of a while a's first trial runs, with no config dir yet...
            _write_queue(dpath_config, ["missing", "a"])
        elif nth == ("a", 3):  # ...which it is given two trials later
            _add_study_config(dpath_config, "missing/study")

    ran = _stub_runs(monkeypatch, on_run=_edit, n_trials={("a", "study"): 4, ("missing", "study"): 2})
    cr.main()
    assert [camp_name for camp_name, _ in ran] == ["a", "a", "a", "missing", "missing", "a"]
    out = capsys.readouterr().out
    assert out.count("campaign_queue: entry 'missing' is invalid -- passed over until it is fixed") == 1
    assert "campaign_queue: launching 'missing/study'" in out and "campaign_queue: drained -- 2 studies run" in out


def test_main_runs_on_while_the_queue_file_is_caught_mid_edit(tmp_path, monkeypatch, capsys) -> None:
    # campaign_queue.yaml is read before every trial: saved half-typed, it is reported once and the queue goes on as
    # last read, until the file reads again
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study", "b/study")
    _write_queue(dpath_config, ["a"])

    def _edit(camp_name: str, study_name: str) -> None:
        nth = (camp_name, ran.count((camp_name, study_name)))
        if nth == ("a", 1):  # b is being appended while a's first trial runs...
            (dpath_config / "campaign_queue.yaml").write_text("campaigns: [a, b\n")
        elif nth == ("a", 3):  # ...and the edit is completed two trials later
            _write_queue(dpath_config, ["a", "b"])

    ran = _stub_runs(monkeypatch, on_run=_edit, n_trials={("a", "study"): 3, ("b", "study"): 1})
    cr.main()
    assert ran == [("a", "study")] * 3 + [("b", "study")]
    out = capsys.readouterr().out
    assert out.count("campaign_queue: config/campaign_queue.yaml doesn't read -- keeping the last good read until it is fixed") == 1


def test_load_study_config_rejects_screen_exceeding_refine(tmp_path, monkeypatch, capsys) -> None:
    # the config layer (StudyConfig) refuses n-trials-screen > n-trials-refine: a hard failure for the entry a session
    # would launch first, only a report -- the entry passed over -- while it sits further down the queue
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "a/study")
    _add_study_config(dpath_config, "bad/study", text=_VALID_STUDY_YAML.replace("n-trials-screen: 1", "n-trials-screen: 3").replace("n-trials-refine: null", "n-trials-refine: 2"))
    with pytest.raises(ValueError, match="n-trials-screen"):
        cr._load_study_config("bad", "study")
    assert cr._load_study_config("a", "study").n_trials_refine is None

    _write_queue(dpath_config, ["bad", "a"])
    ran = _stub_runs(monkeypatch)
    with pytest.raises(ValueError, match="n-trials-screen"):
        cr.main()
    assert ran == []

    _write_queue(dpath_config, ["a", "bad"])
    cr.main()
    assert ran == [("a", "study")]
    assert "campaign_queue: entry 'bad/study' is invalid -- passed over until it is fixed: n-trials-screen" in capsys.readouterr().out


def test_load_study_config_reads_alias_keys_under_its_campaigns_aliases(tmp_path, monkeypatch) -> None:
    # an override key written as a config.param alias stands for the param the CAMPAIGN's alias tables give it:
    # aliases.yaml as it reads now until the campaign has launched, its frozen copy from then on -- so an edit of the
    # file never changes what a launched campaign's yaml says -- and a caller holding a config snapshot reads the
    # yaml under that one's
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/study", text=_VALID_STUDY_YAML.replace("hpo-coords: []", "hpo-coords: [{Rate: [1, 2]}]"))

    def _aliases(param):
        return {"config": {"param": param, "param-value": {}, "universal-value": {}}}

    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: _aliases({"lr.init": "Rate"}))
    assert cr._load_study_config("camp", "study").hpo_coords == [{"lr.init": [1, 2]}]

    cr._freeze_snapshot({"aliases": cr._camp_aliases("camp"), "live": {}}, cr._fpath_camp_config("camp"))  # the campaign launches
    monkeypatch.setattr(cr, "load_aliases_config_dict", lambda: _aliases({"opt.wd": "Rate"}))  # the file moves on
    assert cr._load_study_config("camp", "study").hpo_coords == [{"lr.init": [1, 2]}]
    assert cr._load_study_config("camp", "study", _aliases({"opt.beta2": "Rate"})).hpo_coords == [{"opt.beta2": [1, 2]}]


def test_load_study_config_exits_on_a_missing_config_dir_or_yaml(tmp_path, monkeypatch) -> None:
    # a campaign with no config dir and a study with no yaml under it: each exit names what is missing and what
    # there is to choose from
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", "camp/b")

    with pytest.raises(SystemExit, match=r"Campaign config dir not found: .*nodir\nAvailable campaigns: camp$"):
        cr._load_study_config("nodir", "a")
    with pytest.raises(SystemExit, match=r"Study config not found: .*gone\.yaml\nAvailable studies of 'camp': a, b$"):
        cr._load_study_config("camp", "gone")


def test_switched_off_reads_the_raw_yaml(tmp_path, monkeypatch) -> None:
    # off is `active: false`, or no yaml at all -- read off the raw file, short of validating it: a switched-off draft
    # is off whatever the rest of it says, while a file that doesn't parse is not taken for one switched off
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/on")
    _add_study_config(dpath_config, "camp/off", text=_OFF_STUDY_YAML)
    _add_study_config(dpath_config, "camp/draft", text=_DRAFT_STUDY_YAML)
    _add_study_config(dpath_config, "camp/unparseable", text="active: false\nablation-arms: [[{name: s}]\n")

    assert cr._switched_off("camp", "on") is False
    assert cr._switched_off("camp", "off") is True
    assert cr._switched_off("camp", "draft") is True
    assert cr._switched_off("camp", "gone") is True
    assert cr._switched_off("camp", "unparseable") is False


def test_queue_entries_expands_campaigns_to_their_active_studies(tmp_path, monkeypatch) -> None:
    # the queue's campaigns in queue order, each one's studies in name order, the switched-off ones left out; a
    # queued campaign with no config dir stands in the list as (CAMP, None)
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c2/b", "c2/a", "c1/z", "c1/m", "unqueued/a")
    _add_study_config(dpath_config, "c2/off", "c1/n", text=_OFF_STUDY_YAML)
    _add_study_config(dpath_config, "c1/draft", text=_DRAFT_STUDY_YAML)
    _write_queue(dpath_config, ["c2", "nodir", "c1"])

    assert cr._queue_entries() == [("c2", "a"), ("c2", "b"), ("nodir", None), ("c1", "m"), ("c1", "z")]


_STEPS = object()  # stands in, in _Queue.runs, for the steps (_study_steps) of a study under way


def test_queue_next_run_keeps_one_run_per_occurrence_of_an_entry(tmp_path, monkeypatch) -> None:
    # the first entry with work left; a run is on record per occurrence of its entry -- (campaign, study, k) -- so a
    # campaign queued twice has each of its studies to launch again, the second run once the first is over
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", "camp/b")
    _write_queue(dpath_config, ["camp", "camp"])
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    queue = cr._Queue()

    picks = []
    while (picked := queue.next_run()) is not None:
        picks.append(picked)
        queue.runs[picked[0]] = ""  # launched, and run to its end (main)
    assert picks == [((camp_name, study_name, k), "launch") for k in (1, 2) for camp_name, study_name in (("camp", "a"), ("camp", "b"))]

    queue.runs[("camp", "gone", 1)] = _STEPS  # a run of an entry the queue no longer has is not turned to
    assert queue.next_run() is None


def test_queue_next_run_picks_the_earliest_entry_with_work_left(tmp_path, monkeypatch) -> None:
    # the queue's order -- its campaigns as listed, each one's studies by name -- decides whose trial is next,
    # everything read as it is at the call: a study under way goes on ('resume') ahead of launching a later one; one
    # switched on ahead of it is launched first; one switched off is no entry, and is not turned to, but its steps stay
    # on record and it goes on from them once switched back on
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c1/a", text=_OFF_STUDY_YAML)
    _add_study_config(dpath_config, "c1/b", "c2/a")
    _write_queue(dpath_config, ["c1", "c2"])
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    queue = cr._Queue()
    a, b, later = ("c1", "a", 1), ("c1", "b", 1), ("c2", "a", 1)

    assert queue.next_run() == (b, "launch")
    queue.runs[b] = _STEPS
    assert queue.next_run() == (b, "resume")  # its next trial, ahead of c2's study's first

    _add_study_config(dpath_config, "c1/a")  # switched on: ahead of the one under way
    assert queue.next_run() == (a, "launch")
    queue.runs[a] = _STEPS
    assert queue.next_run() == (a, "resume")

    _add_study_config(dpath_config, "c1/a", text=_OFF_STUDY_YAML)  # switched off again, a trial into its run
    assert queue.next_run() == (b, "resume") and queue.runs[a] is _STEPS
    queue.runs[b] = ""  # b has run to its end
    assert queue.next_run() == (later, "launch")
    queue.runs[later] = _STEPS

    _add_study_config(dpath_config, "c1/a")  # switched back on while c2's study runs: it goes on from where it was
    assert queue.next_run() == (a, "resume")
    queue.runs[a] = ""
    assert queue.next_run() == (later, "resume")
    queue.runs[later] = ""
    assert queue.next_run() is None


def test_queue_next_run_raises_for_an_invalid_entry_at_the_sessions_launch_and_passes_it_over_from_then_on(tmp_path, monkeypatch, capsys) -> None:
    # at the session's launch the entry about to run has to load: a hard failure. Behind the entry about to launch, or
    # once anything has been launched, an entry that doesn't load is reported -- once per reading of it, not at every
    # trial -- and passed over, however far up the queue it stands; fixed, it is an entry like any other
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    bad = _VALID_STUDY_YAML.replace("n-trials-screen: 1", "n-trials-screen: 3").replace("n-trials-refine: null", "n-trials-refine: 2")
    _add_study_config(dpath_config, "camp/a")
    _add_study_config(dpath_config, "camp/bad", text=bad)
    _write_queue(dpath_config, ["camp"])
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    a, report = ("camp", "a", 1), "campaign_queue: entry 'camp/bad' is invalid -- passed over until it is fixed: n-trials-screen"

    queue = cr._Queue()
    assert [queue.next_run() for _ in range(3)] == [(a, "launch")] * 3  # behind the entry about to launch
    assert capsys.readouterr().out.count(report) == 1
    queue.runs[a] = ""  # a launched, and over: the bad entry is all the queue has left
    assert [queue.next_run() for _ in range(3)] == [None] * 3  # passed over, not raised for: a running queue is never taken down
    assert capsys.readouterr().out == ""  # ...nor reported again, as long as it reads the same

    _add_study_config(dpath_config, "camp/bad", text=bad.replace("n-trials-refine: 2", "n-trials-refine: 1"))  # edited, and still invalid
    assert [queue.next_run() for _ in range(3)] == [None] * 3
    assert capsys.readouterr().out.count(report) == 1
    _add_study_config(dpath_config, "camp/bad")  # fixed
    assert queue.next_run() == (("camp", "bad", 1), "launch")
    assert capsys.readouterr().out == ""

    _add_study_config(dpath_config, "camp/a", text=bad)
    with pytest.raises(ValueError, match="n-trials-screen"):
        cr._Queue().next_run()  # a session that would launch it first


def test_queue_next_run_takes_a_campaign_without_a_config_dir_for_an_invalid_entry(tmp_path, monkeypatch, capsys) -> None:
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a")
    _write_queue(dpath_config, ["nodir", "camp"])
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    report = "campaign_queue: entry 'nodir' is invalid -- passed over until it is fixed: Campaign config dir not found"

    with pytest.raises(SystemExit, match="Campaign config dir not found"):
        cr._Queue().next_run()  # at the head of the queue as the session launches

    _write_queue(dpath_config, ["camp", "nodir"])
    queue = cr._Queue()
    assert queue.next_run() == (("camp", "a", 1), "launch")  # behind the entry about to launch, it is only reported
    queue.runs[("camp", "a", 1)] = ""
    _write_queue(dpath_config, ["nodir", "camp"])  # at the head again, but of a queue that is running
    assert [queue.next_run() for _ in range(3)] == [None] * 3
    assert capsys.readouterr().out.count(report) == 1  # once over the four readings

    _add_study_config(dpath_config, "nodir/study")  # given its config dir, and a study in it
    assert queue.next_run() == (("nodir", "study", 1), "launch")


def test_queue_next_run_never_validates_a_switched_off_study(tmp_path, monkeypatch, capsys) -> None:
    # a switched-off study is no entry: its yaml may read as anything (a draft, no valid StudyConfig) without
    # failing the queue or drawing a report -- at the head of its campaign by name, or further down
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/b")
    _add_study_config(dpath_config, "camp/a", "camp/c", text=_DRAFT_STUDY_YAML)
    _write_queue(dpath_config, ["camp"])
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: False)
    queue = cr._Queue()

    assert queue.next_run() == (("camp", "b", 1), "launch")
    queue.runs[("camp", "b", 1)] = ""  # launched, and run to its end
    assert queue.next_run() is None
    assert capsys.readouterr().out == ""


def test_queue_next_run_relaunches_a_finished_study_only_for_an_edit_that_changes_its_plan(tmp_path, monkeypatch) -> None:
    # a study that has run to its end is watched for an edit: its plan is looked into (_plan_changed -- its yaml
    # expanded and validated, every phase planned again) once as it ends and from then on only when its yaml reads
    # differently from when that was last done -- not before every trial of the queue -- and it is relaunched only
    # if the edit did change the plan
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a")
    _write_queue(dpath_config, ["camp"])
    a, looked, changed = ("camp", "a", 1), [], [False]

    def _plan_changed(camp_name: str, study_name: str) -> bool:
        looked.append((camp_name, study_name))
        return changed[0]

    monkeypatch.setattr(cr, "_plan_changed", _plan_changed)
    queue = cr._Queue()
    queue.runs[a] = ""  # launched, and just run to its end (main)

    assert [queue.next_run() for _ in range(5)] == [None] * 5
    assert looked == [("camp", "a")]  # once, as it ended -- not at each of the five rounds

    _add_study_config(dpath_config, "camp/a", text=_VALID_STUDY_YAML + "# a note\n")  # an edit that leaves its plan as it is
    assert [queue.next_run() for _ in range(5)] == [None] * 5
    assert len(looked) == 2

    changed[0] = True  # nothing short of an edit has its plan looked into again
    assert queue.next_run() is None and len(looked) == 2

    _add_study_config(dpath_config, "camp/a", text=_VALID_STUDY_YAML.replace("n-trials-screen: 1", "n-trials-screen: 2"))  # a seed added
    assert queue.next_run() == (a, "relaunch")
    assert len(looked) == 3


def test_queue_next_run_works_a_waiting_relaunch_out_once(tmp_path, monkeypatch) -> None:
    # a finished study whose edit changed its plan may have to wait its turn behind an earlier study under way: the
    # change is worked out once (_plan_changed validates the whole yaml), not again before every trial of the wait --
    # until its yaml is edited again, or its turn comes: once relaunched and over, its plan is looked into afresh
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/a", "camp/b")
    _write_queue(dpath_config, ["camp"])
    a, b, looked = ("camp", "a", 1), ("camp", "b", 1), []
    monkeypatch.setattr(cr, "_plan_changed", lambda camp_name, study_name: looked.append(study_name) or True)
    queue = cr._Queue()
    queue.runs[a] = (step for step in ())  # under way: its steps
    queue.runs[b] = ""  # run to its end

    assert [queue.next_run() for _ in range(4)] == [(a, "resume")] * 4  # the earlier study holds the turn
    assert looked == ["b"]

    _add_study_config(dpath_config, "camp/b", text=_VALID_STUDY_YAML + "# edited again\n")
    assert queue.next_run() == (a, "resume") and looked == ["b", "b"]

    queue.runs[a] = ""  # a is over (it was just looked into: its plan, the stub says, changed too)
    assert queue.next_run() == (a, "relaunch") and looked == ["b", "b", "a"]
    queue.runs[a] = ""  # relaunched, and over again: looked into afresh -- b's turn has still not come, and costs nothing
    assert queue.next_run() == (a, "relaunch") and looked == ["b", "b", "a", "a"]


@pytest.mark.parametrize("broken, error", [
    ("campaigns: [c1, c2\n", yaml.YAMLError),
    ("", TypeError),
    ("camps: [c1, c2]\n", KeyError),
], ids=["unparseable", "blank", "no_campaigns_list"])
def test_queue_read_keeps_the_last_good_entries_while_the_queue_file_does_not_read(tmp_path, monkeypatch, capsys, broken, error) -> None:
    # the queue file is read before every trial, so one caught mid-edit must not take the session down: the entries
    # stay as last read and the trouble is reported once, until the file reads again. The session's first read has
    # nothing to fall back on, and raises
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "c1/a", "c2/a")
    fpath_queue = dpath_config / "campaign_queue.yaml"

    fpath_queue.write_text(broken)
    with pytest.raises(error):
        cr._Queue().read()

    _write_queue(dpath_config, ["c1"])
    queue = cr._Queue()
    assert queue.entries is None
    assert queue.read() == [("c1", "a")] and queue.entries == [("c1", "a")]

    fpath_queue.write_text(broken)  # c2 is being appended
    assert [queue.read() for _ in range(3)] == [[("c1", "a")]] * 3
    assert capsys.readouterr().out.count("campaign_queue: config/campaign_queue.yaml doesn't read -- keeping the last good read until it is fixed: ") == 1

    _write_queue(dpath_config, ["c1", "c2"])  # the edit completed
    assert queue.read() == [("c1", "a"), ("c2", "a")]
    assert capsys.readouterr().out == ""


_PROGRESS_SPEC = {"active": True, "baseline_overrides": [], "n_trials_screen": 2, "n_trials_refine": 3, "trainval": True, "datasets": ["cub"],
                  "ablation_arms": [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]],
                  "hpo_coords": [{"loss.sim": ["cos", "geo"]}]}  # 2 arms x 2 coords on cub: 8 screening trials, 2 picks x 3 seeds in refine and in trainval


def _add_progress_study(dpath_config: Path, name: str, **edit) -> None:
    """Write (or rewrite: an edit) the study yaml of `name` ('CAMP/STUDY') as _PROGRESS_SPEC with `edit` laid over it."""
    _add_study_config(dpath_config, name, text=yaml.safe_dump(yaml_keys({**_PROGRESS_SPEC, **edit})))


def _leave_trials(dpath_phase: Path, arm: str, coord: str, idxs, complete: bool = True) -> None:
    """Leave the trials `idxs` (TRIAL_IDX) of (cub, arm, coord) under a phase dir, complete or not."""
    for idx in idxs:
        dpath_trial = dpath_phase / "_dataset" / "cub" / "_arm" / arm / "_coord" / coord / "_trial" / str(idx)
        dpath_trial.mkdir(parents=True, exist_ok=True)
        save_json({"complete": complete}, dpath_trial / "trial_metadata.json")


def test_study_progress_plans_under_the_yaml_as_it_reads_now(tmp_path, monkeypatch) -> None:
    # planned: every arm x coord on every dataset over n-trials-screen seeds, then each arm's pick per dataset over
    # n-trials-refine seeds in refine and again in trainval -- the first n-trials-screen of refine's being screening
    # trials copied over, which the total counts once. All of it off the yaml as it reads at the call: an edit shows
    # at once, before anything of it has reached the study's tree (here: nothing has run at all)
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    arms = _PROGRESS_SPEC["ablation_arms"][0]

    _add_progress_study(dpath_config, "camp/s")
    assert cr._study_progress("camp", "s") == ({"screen": (0, 8), "refine": (0, 6), "trainval": (0, 6)}, (0, 8 + 2 * (3 - 2) + 6))

    _add_progress_study(dpath_config, "camp/s", ablation_arms=[[*arms, {"loss.loss1.targ": "mp", "name": "mp"}]])  # an arm added
    assert cr._study_progress("camp", "s") == ({"screen": (0, 12), "refine": (0, 9), "trainval": (0, 9)}, (0, 24))

    _add_progress_study(dpath_config, "camp/s", ablation_arms=[arms[:1]])  # one dropped
    assert cr._study_progress("camp", "s") == ({"screen": (0, 4), "refine": (0, 3), "trainval": (0, 3)}, (0, 8))

    # only the phases the yaml names
    _add_progress_study(dpath_config, "camp/s", trainval=False)
    assert cr._study_progress("camp", "s") == ({"screen": (0, 8), "refine": (0, 6)}, (0, 10))
    _add_progress_study(dpath_config, "camp/s", trainval=False, n_trials_refine=None)
    assert cr._study_progress("camp", "s") == ({"screen": (0, 8)}, (0, 8))


def test_study_progress_counts_a_copied_screening_trial_once_across_phases(tmp_path, monkeypatch) -> None:
    # complete: the planned trials that are complete on disk -- in refine and trainval, of the picks their trees record
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_progress_study(dpath_config, "camp/s")
    dpath_phases = tmp_path / "artifacts" / "camp" / "_study" / "s" / "_phase"
    picks = {"matrix": {"cub": {"sp": ["loss.sim--cos"], "hp": ["loss.sim--geo"]}}}

    for arm in ("sp", "hp"):
        for coord in ("loss.sim--cos", "loss.sim--geo"):
            _leave_trials(dpath_phases / "screen", arm, coord, (1, 2))
    _leave_trials(dpath_phases / "screen", "sp", "loss.sim--cos", (3,))  # beyond the yaml's seeds: not planned, not counted
    assert cr._study_progress("camp", "s") == ({"screen": (8, 8), "refine": (0, 6), "trainval": (0, 6)}, (8, 16))  # no pick on record yet

    # refine: each pick's two screening trials copied over, then sp's own third trial run and hp's left unfinished
    _leave_trials(dpath_phases / "refine", "sp", "loss.sim--cos", (1, 2, 3))
    _leave_trials(dpath_phases / "refine", "hp", "loss.sim--geo", (1, 2))
    _leave_trials(dpath_phases / "refine", "hp", "loss.sim--geo", (3,), complete=False)
    save_json(picks, dpath_phases / "refine" / "phase_metadata.json")
    # refine's own count holds the copies, as its tree and its manifest do; the total holds each of them once, as the
    # screening trial it is
    assert cr._study_progress("camp", "s") == ({"screen": (8, 8), "refine": (5, 6), "trainval": (0, 6)}, (8 + 1, 16))

    _leave_trials(dpath_phases / "trainval", "sp", "loss.sim--cos", (1, 2))
    save_json(picks, dpath_phases / "trainval" / "phase_metadata.json")
    assert cr._study_progress("camp", "s") == ({"screen": (8, 8), "refine": (5, 6), "trainval": (2, 6)}, (8 + 1 + 2, 16))

    # an arm dropped from the yaml goes from every count at once -- planned and complete -- with its trials still on disk
    _add_progress_study(dpath_config, "camp/s", ablation_arms=[_PROGRESS_SPEC["ablation_arms"][0][:1]])
    assert cr._study_progress("camp", "s") == ({"screen": (4, 4), "refine": (3, 3), "trainval": (2, 3)}, (4 + 1 + 2, 8))


def test_study_progress_is_none_for_a_yaml_that_does_not_load(tmp_path, monkeypatch) -> None:
    # a draft switched off, a file caught mid-edit, a matrix that doesn't expand (a duplicate arm name), no yaml at all
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_study_config(dpath_config, "camp/draft", text=_DRAFT_STUDY_YAML)
    _add_study_config(dpath_config, "camp/unparseable", text="active: true\nablation-arms: [[{name: s}]\n")
    _add_progress_study(dpath_config, "camp/dup", ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "sp"}]])

    for study_name in ("draft", "unparseable", "dup", "gone"):
        assert cr._study_progress("camp", study_name) is None, study_name
    assert cr._study_progress("nodir", "s") is None


def test_write_manifests_summarizes_a_campaign_and_its_launched_studies(tmp_path, monkeypatch) -> None:
    # camp_manifest.log: one line per study in the campaign's config dir, by name -- launched or not, switched on or
    # off (--- INACTIVE), a yaml that doesn't load as [n/a]. Each study that has been launched (it has an artifacts
    # dir) gets its own study_manifest.log, a line per phase, its header marked while it is switched off; nothing is
    # written -- or created -- for a study never launched
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_progress_study(dpath_config, "camp/run")  # launched, and on
    _add_progress_study(dpath_config, "camp/later", active=False, n_trials_refine=None, trainval=False)  # never launched, off
    _add_study_config(dpath_config, "camp/draft", text=_DRAFT_STUDY_YAML)  # never launched, off, and no valid StudyConfig
    _add_progress_study(dpath_config, "camp/paused", active=False, trainval=False)  # launched, then switched off
    dpath_campaign = tmp_path / "artifacts" / "camp"
    dpath_run, dpath_paused = dpath_campaign / "_study" / "run", dpath_campaign / "_study" / "paused"

    for arm in ("sp", "hp"):
        for coord in ("loss.sim--cos", "loss.sim--geo"):
            _leave_trials(dpath_run / "_phase" / "screen", arm, coord, (1, 2))
        _leave_trials(dpath_run / "_phase" / "refine", arm, "loss.sim--cos", (1, 2))  # the pick's two screening trials, copied over
    _leave_trials(dpath_run / "_phase" / "refine", "sp", "loss.sim--cos", (3,))
    save_json({"matrix": {"cub": {"sp": ["loss.sim--cos"], "hp": ["loss.sim--cos"]}}}, dpath_run / "_phase" / "refine" / "phase_metadata.json")
    _leave_trials(dpath_paused / "_phase" / "screen", "sp", "loss.sim--cos", (1, 2))

    cr._write_manifests(["camp"])

    assert (dpath_campaign / "camp_manifest.log").read_text(encoding="utf-8") == (
        "camp\n"
        "\n"
        "draft ---- [n/a] --- INACTIVE\n"
        "later ---- [0/8] --- INACTIVE\n"
        "paused --- [2/10] --- INACTIVE\n"
        "run ------ [9/16]\n"
    )
    assert (dpath_run / "study_manifest.log").read_text(encoding="utf-8") == (
        "run\n"
        "\n"
        "Screen ----- [8/8]\n"
        "Refine ----- [5/6]\n"
        "TrainVal --- [0/6]\n"
    )
    assert (dpath_paused / "study_manifest.log").read_text(encoding="utf-8") == (
        "paused --- INACTIVE\n"
        "\n"
        "Screen --- [2/8]\n"
        "Refine --- [0/6]\n"
    )
    assert sorted(dpath.name for dpath in (dpath_campaign / "_study").iterdir()) == ["paused", "run"]  # nothing of the two never launched

    # an edit shows at the next call, whichever study it is of: run switched off, later given a third seed and switched on
    _add_progress_study(dpath_config, "camp/run", active=False)
    _add_progress_study(dpath_config, "camp/later", n_trials_screen=3, n_trials_refine=None, trainval=False)
    cr._write_manifests(["camp"])

    assert (dpath_campaign / "camp_manifest.log").read_text(encoding="utf-8") == (
        "camp\n"
        "\n"
        "draft ---- [n/a] --- INACTIVE\n"
        "later ---- [0/12]\n"
        "paused --- [2/10] --- INACTIVE\n"
        "run ------ [9/16] --- INACTIVE\n"
    )
    assert (dpath_run / "study_manifest.log").read_text(encoding="utf-8").startswith("run --- INACTIVE\n\nScreen ----- [8/8]\n")
    assert not (dpath_campaign / "_study" / "later").exists()


def test_write_manifests_skips_a_campaign_without_an_artifacts_or_a_config_dir(tmp_path, monkeypatch) -> None:
    # a queued campaign none of whose studies has been launched has no artifacts dir to write into, and is not given
    # one; one whose config dir is gone has no studies to list
    dpath_config = _wire_queue(tmp_path, monkeypatch)
    _add_progress_study(dpath_config, "queued/s")
    _add_progress_study(dpath_config, "camp/s")
    (tmp_path / "artifacts" / "camp" / "_study" / "s").mkdir(parents=True)
    (tmp_path / "artifacts" / "unconfigured" / "_study" / "s").mkdir(parents=True)

    cr._write_manifests(["queued", "camp", "unconfigured", "nowhere", "camp"])  # as main names them: once per queue entry

    assert sorted(dpath.name for dpath in (tmp_path / "artifacts").iterdir()) == ["camp", "unconfigured"]
    assert (tmp_path / "artifacts" / "camp" / "camp_manifest.log").read_text(encoding="utf-8") == "camp\n\ns --- [0/16]\n"
    assert [fpath.name for fpath in (tmp_path / "artifacts" / "unconfigured").iterdir()] == ["_study"]
    assert [fpath.name for fpath in (tmp_path / "artifacts" / "unconfigured" / "_study" / "s").iterdir()] == []


def _setup_phased_study(tmp_path, monkeypatch, picks: dict) -> list:
    """Wire run_study for a screening + refine run without real subprocesses/renders: fake trials complete
    cleanly (as _setup_completing_study), and the refine selection (report.pick_best_coords, which reads real
    eval files) is stubbed to return `picks` ({(arm, dataset): coord}). Returns the list of
    (phase, dataset, arm, coord, seed) tuples each launched trial was invoked with."""
    monkeypatch.setattr(cr, "SEED0", 42)
    monkeypatch.setattr(cr, "paths", {"artifacts": tmp_path, "config": tmp_path / "config", "imgs": {}, "img_cache": tmp_path / "img_cache"})
    _stub_campaign_config(monkeypatch)
    monkeypatch.setattr(cr, "pick_best_coords", lambda: dict(picks))

    scheduled: list = []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        scheduled.append((cfg_dict["phase"], cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["seed"]))
        _leave_completed_trial(tmp_path, cfg_dict)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    return scheduled


_ARMS_SP_HP = [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]]
_COORDS_SIM = [{"loss.sim": ["cos", "geo"]}]  # -> loss.sim--cos, loss.sim--geo


def test_run_study_refine_copies_picks_and_tops_up_seeds(tmp_path, monkeypatch) -> None:
    # after the screening matrix (2 arms x 2 coords x 1 seed) the refine phase takes each arm's pick, copies its
    # screening coord dir wholesale into refine/ (the seed-42 trial arrives complete, with overrides.json) and runs
    # the remaining seeds 43, 44 there -- seed-major, arms in study order -- so the refine tree reads as if
    # n-trials-refine = 3 trials had run for each pick; the unpicked coords never appear in refine/, and the
    # screening tree is left untouched. The refine phase records its own matrix/coords/seeds.
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo", ("hp", "cub"): "loss.sim--cos"})

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=3, trainval=False, datasets=("cub",),
                           ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_refine", None)[0]

    assert scheduled[:4] == [("screen", "cub", "sp", "loss.sim--cos", 42), ("screen", "cub", "sp", "loss.sim--geo", 42),
                             ("screen", "cub", "hp", "loss.sim--cos", 42), ("screen", "cub", "hp", "loss.sim--geo", 42)]
    assert scheduled[4:] == [("refine", "cub", "sp", "loss.sim--geo", 43), ("refine", "cub", "hp", "loss.sim--cos", 43),
                             ("refine", "cub", "sp", "loss.sim--geo", 44), ("refine", "cub", "hp", "loss.sim--cos", 44)]

    dpath_refine = tmp_path / _CAMP / "_study" / "cmp_refine" / "_phase" / "refine"
    dpath_pick = dpath_refine / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo"
    assert json.loads((dpath_pick / "_trial" / "1" / "trial_metadata.json").read_text())["complete"] is True  # the copied screening trial
    assert not (dpath_pick / "_trial" / "1" / "chkpts").exists()
    for trial in ("2", "3"):
        assert json.loads((dpath_pick / "_trial" / trial / "trial_metadata.json").read_text())["complete"] is True
    assert json.loads((dpath_pick / "overrides.json").read_text()) == {"arm": {"loss.loss1.targ": "sp"}, "coord": {"loss.sim": "geo"}}
    assert not (dpath_refine / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--cos").exists()
    assert (dpath_refine / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "loss.sim--cos" / "_trial" / "3").exists()
    assert not (dpath_refine / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "loss.sim--geo").exists()
    meta = json.loads((dpath_refine / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--geo"], "hp": ["loss.sim--cos"]}}
    assert meta["seeds"] == [42, 43, 44]
    # the refine manifest: the copied trial counts as completed there, the unpicked coords are not planned
    text = (dpath_refine / "phase_manifest.log").read_text(encoding="utf-8")
    assert "cub/sp/loss.sim--geo/1 ---" in text and "cub/sp/loss.sim--cos" not in text
    # the refine phase's own stats tree renders on the way out (phase_summary workbooks and dataset_summary
    # pngs): the arms/ workbooks only -- each arm has its single pick there, so no armcoords/
    assert fpath_workbook(dpath_refine, "arms", "native").exists()
    assert (dpath_refine / "_dataset" / "cub" / "dataset_summary" / "performance").exists()
    assert not (dpath_refine / "phase_summary" / "armcoords").exists()
    # screening: both coords, still just seed 42
    dpath_screen = tmp_path / _CAMP / "_study" / "cmp_refine" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert (dpath_screen / "loss.sim--cos" / "_trial" / "1").exists() and (dpath_screen / "loss.sim--geo" / "_trial" / "1").exists()
    assert not (dpath_screen / "loss.sim--geo" / "_trial" / "2").exists()
    assert json.loads((tmp_path / _CAMP / "_study" / "cmp_refine" / "_phase" / "screen" / "phase_metadata.json").read_text())["seeds"] == [42]


def _setup_trainval_study(tmp_path, monkeypatch, picks: dict) -> list:
    """_setup_phased_study for a run through the trainval phase: the trainval phase's first seed is a stand-in (700),
    and each pick's refine-selected checkpoint (_trainval_stops, which reads the refine coords' real
    coord_metadata.json) is stubbed to checkpoint 1."""
    scheduled = _setup_phased_study(tmp_path, monkeypatch, picks)
    monkeypatch.setattr(cr, "SEED0_TRAINVAL", 700)
    monkeypatch.setattr(cr, "_trainval_stops", lambda camp_name, study_name, matrix: {
        (dataset, arm, coord): 1 for dataset, arms in matrix.items() for arm, coords in arms.items() for coord in coords})
    return scheduled


def test_run_study_trainval_runs_each_pick_over_a_seed_set_of_its_own(tmp_path, monkeypatch) -> None:
    # the trainval phase runs each refine pick over as many seeds as the refine phase's (n-trials-refine = 2) but its
    # own -- counted up from the trainval phase's first seed, so none of them is a screening or refine seed --
    # seed-major, its trials numbered from 1 as in any phase and its seeds recorded as its own; a relaunch finds
    # every one of them complete
    scheduled = _setup_trainval_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo", ("hp", "cub"): "loss.sim--cos"})
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=True, datasets=("cub",),
               ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM)
    assert cr.run_study(_CAMP, "cmp_trainval", None)[0]

    assert [trial for trial in scheduled if trial[0] == "refine"] == [("refine", "cub", "sp", "loss.sim--geo", 43),
                                                                      ("refine", "cub", "hp", "loss.sim--cos", 43)]
    assert [trial for trial in scheduled if trial[0] == "trainval"] == [
        ("trainval", "cub", "sp", "loss.sim--geo", 700), ("trainval", "cub", "hp", "loss.sim--cos", 700),
        ("trainval", "cub", "sp", "loss.sim--geo", 701), ("trainval", "cub", "hp", "loss.sim--cos", 701)]
    dpath_phases = tmp_path / _CAMP / "_study" / "cmp_trainval" / "_phase"
    assert json.loads((dpath_phases / "trainval" / "phase_metadata.json").read_text())["seeds"] == [700, 701]
    assert json.loads((dpath_phases / "refine" / "phase_metadata.json").read_text())["seeds"] == [42, 43]
    dpath_trials = dpath_phases / "trainval" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo" / "_trial"
    assert sorted(dpath.name for dpath in dpath_trials.iterdir()) == ["1", "2"]
    assert all(json.loads((dpath_trials / n / "trial_metadata.json").read_text())["complete"] is True for n in ("1", "2"))

    n_scheduled = len(scheduled)
    assert cr.run_study(_CAMP, "cmp_trainval", None)[0]
    assert len(scheduled) == n_scheduled


def test_run_study_lowered_seed_count_drops_the_trainval_trial_and_its_test_scores(tmp_path, monkeypatch) -> None:
    # n-trials-refine lowered between launches drops the last seed of the refine phase and of the trainval phase, each
    # phase's own: the trainval trial of the trainval phase's dropped seed goes, and with it that trial's dir in the
    # test tree (test.py's scores of the trainval models, one trial dir per trainval trial); the trials of the seeds
    # kept stay in every tree
    scheduled = _setup_trainval_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    study = dict(n_trials_screen=1, trainval=True, datasets=("cub",), ablation_arms=_ARM_SP, hpo_coords=_COORDS_SIM)
    _set_study(monkeypatch, n_trials_refine=2, **study)
    assert cr.run_study(_CAMP, "cmp_tv_shrink", None)[0]
    dpath_phases = tmp_path / _CAMP / "_study" / "cmp_tv_shrink" / "_phase"
    rel = Path("_dataset") / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo" / "_trial"
    for n in ("1", "2"):  # as test.py leaves them
        (dpath_phases / "test" / rel / n / "eval" / "sel").mkdir(parents=True)

    del scheduled[:]
    _set_study(monkeypatch, n_trials_refine=1, **study)
    assert cr.run_study(_CAMP, "cmp_tv_shrink", None)[0]

    assert scheduled == []
    for phase in ("refine", "trainval", "test"):
        assert sorted(dpath.name for dpath in (dpath_phases / phase / rel).iterdir()) == ["1"]
    assert json.loads((dpath_phases / "trainval" / "phase_metadata.json").read_text())["seeds"] == [700]


def test_run_study_writes_the_summary_manifests_at_every_plan_application(tmp_path, monkeypatch) -> None:
    # applying a phase's plan rewrites the study's study_manifest.log and its campaign's camp_manifest.log with it
    # (_apply_plan -> _write_manifests): both are there from the study's first plan application on, before a trial
    # of it has run, and are right again at refine's -- the pick's screening trial standing copied in the refine tree
    # by then, counted in refine's line and once in the campaign's. (Between plan applications it is the queue that
    # keeps them current, after every trial: test_main_keeps_the_summary_manifests_up_to_date_with_every_trial.)
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    (tmp_path / "config" / "campaigns").mkdir(parents=True)
    _add_study_config(tmp_path / "config", f"{_CAMP}/cmp_summary", text=_study_yaml("sp", n_trials_refine=2, hpo_coords=_COORDS_SIM))
    _add_study_config(tmp_path / "config", f"{_CAMP}/cmp_unlaunched")  # another study of the campaign: one screening trial, not launched
    fpath_study, fpath_camp = tmp_path / _CAMP / "_study" / "cmp_summary" / "study_manifest.log", tmp_path / _CAMP / "camp_manifest.log"
    read = lambda: (fpath_study.read_text(encoding="utf-8"), fpath_camp.read_text(encoding="utf-8"))
    run_trial, at_launch = cr._run_trial_subprocess, []

    def _fake_run_trial_subprocess(cfg_dict: dict, spare_render_pid=None):
        at_launch.append(read())
        run_trial(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fake_run_trial_subprocess)
    assert cr.run_study(_CAMP, "cmp_summary", None)[0]

    def summary(screen: int, refine: int, total: int) -> tuple[str, str]:
        return (f"cmp_summary\n\nScreen --- [{screen}/2]\nRefine --- [{refine}/2]\n",
                f"{_CAMP}\n\ncmp_summary ------ [{total}/3]\ncmp_unlaunched --- [0/1]\n")

    assert [trial[0] for trial in scheduled] == ["screen", "screen", "refine"]
    assert at_launch[0] == summary(0, 0, 0)  # as the first screening trial launches: the first plan application's
    assert at_launch[2] == summary(2, 1, 2)  # as refine's own trial launches: refine's
    assert not (tmp_path / _CAMP / "_study" / "cmp_unlaunched").exists()

    assert cr.run_study(_CAMP, "cmp_summary", None)[0]  # a relaunch, every trial complete: its plan applications find it all in
    assert len(scheduled) == 3 and read() == summary(2, 2, 3)


class _TimedRender:
    """Stands in for _spawn_render's Popen: running until waited, recording each wait's timeout -- None for
    the at-most-one-in-flight wait before a new spawn, 1800 for _reconcile_render's bounded pick-copy wait."""
    pid = 1234

    def __init__(self, camp_name, study_name, phase, trial, log):
        self.camp_name, self.study_name, self.phase, self.trial, self.log = camp_name, study_name, phase, trial, log
        self.running = True

    def poll(self):
        return None if self.running else 0

    def wait(self, timeout=None):
        self.log.append((self.trial, timeout))
        self.running = False
        return 0

    def terminate(self):
        pass


def _setup_refine_entry_render(tmp_path, monkeypatch, pick: str) -> tuple:
    """Wire a one-arm screen+refine study (coords loss.sim--{cos,geo}, `pick` the stubbed screening best)
    whose every trial spawns a render, so the LAST screen trial's render (loss.sim--geo's) is in flight when
    the refine phase plans. Returns (wait log, _kill_render calls)."""
    _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): pick})
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: True)
    waits, kills = [], []
    monkeypatch.setattr(cr, "_spawn_render", lambda camp_name, study_name, phase, trial: _TimedRender(camp_name, study_name, phase, trial, waits))
    monkeypatch.setattr(cr, "_kill_render", kills.append)
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM)
    return waits, kills


def test_refine_entry_lets_a_non_pick_render_ride(tmp_path, monkeypatch) -> None:
    # the last screen trial's render rides into the refine phase untouched when its coord is not a pick: the
    # pick-copy doesn't reach its tree, and the old unconditional drain idled the GPUs for the render's
    # duration, past the cluster's 1-hour 0%-utilization cancellation
    waits, kills = _setup_refine_entry_render(tmp_path, monkeypatch, pick="loss.sim--cos")
    assert cr.run_study(_CAMP, "cmp_ride", None)[0]

    assert kills == []
    assert all(timeout is None for _, timeout in waits)  # only the at-most-one-in-flight waits ran


def test_refine_entry_bounded_waits_on_the_picks_render_before_the_copy(tmp_path, monkeypatch) -> None:
    # when the in-flight render's coord IS the refine pick, _copy_refine_picks is about to copytree the very
    # dir it is writing -- and the copy should carry the finished stills -- so the render gets a BOUNDED wait
    # (under the 1-hour watchdog window; killed on timeout), never an open-ended drain
    waits, kills = _setup_refine_entry_render(tmp_path, monkeypatch, pick="loss.sim--geo")
    assert cr.run_study(_CAMP, "cmp_pickwait", None)[0]

    assert kills == []  # the render finished within the bound; no kill
    assert (("cub", "sp", "loss.sim--geo", 42), 1800) in waits  # the pick's render, bounded-waited at refine entry


def test_refine_entry_kills_the_picks_render_past_the_bound_and_the_copy_redoes_it(tmp_path, monkeypatch) -> None:
    # a pick's render still running when the bounded wait runs out is killed, and the copy made without its remaining
    # stills -- which nobody has to redo by hand: the trial still owes its render (render_owed), the copy carries
    # that, and the refine phase respawns the copy's render as it skips over the copied trial
    waits, _ = _setup_refine_entry_render(tmp_path, monkeypatch, pick="loss.sim--geo")
    spawned, killed = [], []

    class _OutlastsTheBound(_TimedRender):
        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("render", timeout)
            return super().wait()

    def spawn_render(camp_name, study_name, phase, trial):
        spawned.append((phase, trial))
        return _OutlastsTheBound(camp_name, study_name, phase, trial, waits)

    def kill_render(render):
        killed.append((render.phase, render.trial))
        render.running = False

    monkeypatch.setattr(cr, "_spawn_render", spawn_render)
    monkeypatch.setattr(cr, "_kill_render", kill_render)
    assert cr.run_study(_CAMP, "cmp_pickkill", None)[0]

    cos, geo = ("cub", "sp", "loss.sim--cos", 42), ("cub", "sp", "loss.sim--geo", 42)
    assert killed == [("screen", geo)]
    # the two screen trials' renders, then the copied pick's -- redone in the refine tree -- ahead of the top-up seed's
    assert spawned == [("screen", cos), ("screen", geo), ("refine", geo), ("refine", ("cub", "sp", "loss.sim--geo", 43))]


def test_run_study_refine_prunes_removed_seed(tmp_path, monkeypatch) -> None:
    # a relaunch that lowers n-trials-refine (3 -> 2) deletes the dropped seed's trial from each refine pick, records
    # the shrunk seed list there and reselects the picks over the trials they have left; nothing new runs, and the
    # screening tree, whose seeds are unchanged, is untouched
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo", ("hp", "cub"): "loss.sim--cos"})
    study = dict(n_trials_screen=1, trainval=False, datasets=("cub",), ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM)
    _set_study(monkeypatch, n_trials_refine=3, **study)
    assert cr.run_study(_CAMP, "cmp_refine_rm_seed", None)[0]

    reselected = []
    monkeypatch.setattr(cr, "update_chkpt_selection",
                        lambda regimes, cfg_stats: reselected.append((cr.ArtifactManager.dpath_phase.name, cr.ArtifactManager.dpath_coord.name)))
    monkeypatch.setattr(cr, "update_metric_stats", lambda regimes, cfg_stats: None)
    del scheduled[:]
    _set_study(monkeypatch, n_trials_refine=2, **study)
    assert cr.run_study(_CAMP, "cmp_refine_rm_seed", None)[0]

    assert scheduled == []
    dpath_refine = tmp_path / _CAMP / "_study" / "cmp_refine_rm_seed" / "_phase" / "refine"
    for arm, coord in (("sp", "loss.sim--geo"), ("hp", "loss.sim--cos")):
        dpath_pick = dpath_refine / "_dataset" / "cub" / "_arm" / arm / "_coord" / coord
        assert not (dpath_pick / "_trial" / "3").exists()
        assert json.loads((dpath_pick / "_trial" / "2" / "trial_metadata.json").read_text())["complete"] is True
    assert reselected == [("refine", "loss.sim--geo"), ("refine", "loss.sim--cos")]
    assert json.loads((dpath_refine / "phase_metadata.json").read_text())["seeds"] == [42, 43]
    text = (dpath_refine / "phase_manifest.log").read_text(encoding="utf-8")
    assert "cub/sp/loss.sim--geo/2 ---" in text and "sim-geo/3" not in text and "sim-cos/3" not in text
    dpath_screen = tmp_path / _CAMP / "_study" / "cmp_refine_rm_seed" / "_phase" / "screen"
    assert json.loads((dpath_screen / "phase_metadata.json").read_text())["seeds"] == [42]
    assert (dpath_screen / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo" / "_trial" / "1" / "trial_metadata.json").exists()


def test_run_study_refine_null_skips_refine(tmp_path, monkeypatch) -> None:
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    monkeypatch.setattr(cr, "pick_best_coords", lambda: pytest.fail("no pick with n-trials-refine null"))

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                           ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_norefine", None)[0]

    assert [t[0] for t in scheduled] == ["screen", "screen"]
    assert not (tmp_path / _CAMP / "_study" / "cmp_norefine" / "_phase" / "refine").exists()


def test_run_study_refine_equal_counts_only_copies(tmp_path, monkeypatch) -> None:
    # n-trials-refine == n-trials-screen: the refine phase is the copy of each pick plus its stats, no new trials
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--cos"})

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=1, trainval=False, datasets=("cub",),
                           ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_eq", None)[0]

    assert [t[0] for t in scheduled] == ["screen", "screen"]
    dpath_refine = tmp_path / _CAMP / "_study" / "cmp_eq" / "_phase" / "refine"
    assert (dpath_refine / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--cos" / "_trial" / "1" / "trial_metadata.json").exists()
    assert json.loads((dpath_refine / "phase_metadata.json").read_text())["seeds"] == [42]
    assert fpath_workbook(dpath_refine, "arms", "native").exists()


def test_run_study_refine_replaces_pick_on_relaunch(tmp_path, monkeypatch) -> None:
    # a relaunch whose screening best has moved replaces the arm's pick: sp's geo goes from refine/ (copied trial,
    # refine trials and all) and cos comes over from screening and is topped up over the refine seeds; the arm added
    # on the relaunch is picked fresh; the seeds also top up (n-trials-refine 2 -> 3). Screening keeps both coords.
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                           ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_newpick", None)[0]
    assert scheduled[2:] == [("refine", "cub", "sp", "loss.sim--geo", 43)]
    dpath_refine = tmp_path / _CAMP / "_study" / "cmp_newpick" / "_phase" / "refine"

    del scheduled[:]
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "loss.sim--cos", ("hp", "cub"): "loss.sim--cos"})
    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=3, trainval=False, datasets=("cub",),
                           ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_newpick", None)[0]

    # screening: only the new arm's two coords run (sp's are complete); refine: sp's new pick cos (screening seed 42
    # copied over, seeds 43, 44 run), hp comes in fresh on cos (seeds 43, 44); nothing more of geo
    assert scheduled == [
        ("screen", "cub", "hp", "loss.sim--cos", 42), ("screen", "cub", "hp", "loss.sim--geo", 42),
        ("refine", "cub", "sp", "loss.sim--cos", 43), ("refine", "cub", "hp", "loss.sim--cos", 43),
        ("refine", "cub", "sp", "loss.sim--cos", 44), ("refine", "cub", "hp", "loss.sim--cos", 44),
    ]
    meta = json.loads((dpath_refine / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--cos"], "hp": ["loss.sim--cos"]}}
    assert meta["seeds"] == [42, 43, 44]
    dpath_coords = dpath_refine / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert not (dpath_coords / "loss.sim--geo").exists()
    # sp's new pick came over from screening with its completed seed-42 trial
    assert json.loads((dpath_coords / "loss.sim--cos" / "_trial" / "1" / "trial_metadata.json").read_text())["complete"] is True
    # the replaced pick stays in screening: coord decisions are screening's, its trials there are kept
    assert (tmp_path / _CAMP / "_study" / "cmp_newpick" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo" / "_trial" / "1").exists()


def test_run_study_stops_after_incomplete_phase(tmp_path, monkeypatch, capsys) -> None:
    # a phase with a trial that failed for good ends the study there: no refine phase is started (so no pick is
    # ever made from an incomplete screening tree), the runner reports it, and the study still counts as run
    # (True: the queue moves on) -- a relaunch resumes the failed trial first
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--cos", ("hp", "cub"): "loss.sim--cos"})
    monkeypatch.setattr(cr, "pick_best_coords", lambda: pytest.fail("no pick from an incomplete screening phase"))
    fake_ok = cr._run_trial_subprocess

    def _fail_hp_geo(cfg_dict, spare_render_pid=None):
        if (cfg_dict["arm"], cfg_dict["coord"]) == ("hp", "loss.sim--geo"):
            raise subprocess.CalledProcessError(1, ["torchrun"], stderr="boom")
        fake_ok(cfg_dict, spare_render_pid)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _fail_hp_geo)

    _set_study(
        monkeypatch,
        n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                           ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM
    )
    assert cr.run_study(_CAMP, "cmp_halt", None)[0] is True

    assert [t[0] for t in scheduled] == ["screen"] * 3  # the 3 that ran clean; the failed one retried without landing
    assert not (tmp_path / _CAMP / "_study" / "cmp_halt" / "_phase" / "refine").exists()
    assert "screen incomplete -- 1 trial(s) failed" in capsys.readouterr().out
    assert "cub/hp/loss.sim--geo/1 ---" in (tmp_path / _CAMP / "_study" / "cmp_halt" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8").split("Completed")[0]


def test_run_study_removed_coord_drops_its_refine_pick(tmp_path, monkeypatch) -> None:
    # a relaunch that removes a picked coord drops the pick: its refine dir (copied trial + refine trials) and its
    # screening dir go, the arm re-picks from the remaining screening results, and the new pick is copied over and
    # topped up like any other
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM)
    assert cr.run_study(_CAMP, "cmp_rm_pick", None)[0]
    assert scheduled[2:] == [("refine", "cub", "sp", "loss.sim--geo", 43)]

    del scheduled[:]
    monkeypatch.setattr(cr, "pick_best_coords", lambda: {("sp", "cub"): "loss.sim--cos"})
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=[{"loss.sim": ["cos"]}])
    assert cr.run_study(_CAMP, "cmp_rm_pick", None)[0]

    assert scheduled == [("refine", "cub", "sp", "loss.sim--cos", 43)]
    dpath_coords_refine = tmp_path / _CAMP / "_study" / "cmp_rm_pick" / "_phase" / "refine" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert not (dpath_coords_refine / "loss.sim--geo").exists()
    assert not (tmp_path / _CAMP / "_study" / "cmp_rm_pick" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo").exists()
    assert json.loads((dpath_coords_refine / "loss.sim--cos" / "_trial" / "1" / "trial_metadata.json").read_text())["complete"] is True
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_rm_pick" / "_phase" / "refine" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--cos"]}}


def test_run_study_live_edit_adds_trials_between_trials(tmp_path, monkeypatch) -> None:
    # the study yaml is re-read before every trial: an arm added while the first trial runs is planned from the next
    # trial on -- its trials slot into launch order (seed-major, so its seed-42 trial runs before the seed-43 ones)
    # and the matrix records it
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=2, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    fake_ok = cr._run_trial_subprocess

    def _add_hp_during_first(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if len(scheduled) == 1:  # saved while the first trial runs
            _set_study(monkeypatch, n_trials_screen=2, n_trials_refine=None, trainval=False, datasets=("cub",),
                         ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=_BASE_COORD)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _add_hp_during_first)
    assert cr.run_study(_CAMP, "cmp_live_add", None)[0]

    assert scheduled == [("sp", "base", "cub", 42), ("hp", "base", "cub", 42), ("sp", "base", "cub", 43), ("hp", "base", "cub", 43)]
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_live_add" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["base"], "hp": ["base"]}}
    text = (tmp_path / _CAMP / "_study" / "cmp_live_add" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")
    assert "cub/hp/base/2 ---" in text


def test_run_study_live_edit_removes_items_between_trials(tmp_path, monkeypatch) -> None:
    # a coord removed while a trial runs is pruned from the next trial on: its completed trial's dir goes, its queued
    # trial never runs, and the matrix / manifest drop it
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=2, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=[{"loss.sim": ["cos", "geo"]}])
    fake_ok = cr._run_trial_subprocess

    def _drop_geo_during_second(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if len(scheduled) == 2:  # saved while geo's seed-42 trial runs
            _set_study(monkeypatch, n_trials_screen=2, n_trials_refine=None, trainval=False, datasets=("cub",),
                         ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=[{"loss.sim": ["cos"]}])

    monkeypatch.setattr(cr, "_run_trial_subprocess", _drop_geo_during_second)
    assert cr.run_study(_CAMP, "cmp_live_rm", None)[0]

    assert scheduled == [("sp", "loss.sim--cos", "cub", 42), ("sp", "loss.sim--geo", "cub", 42), ("sp", "loss.sim--cos", "cub", 43)]
    dpath_coords = tmp_path / _CAMP / "_study" / "cmp_live_rm" / "_phase" / "screen" / "_dataset" / "cub" / "_arm" / "sp" / "_coord"
    assert not (dpath_coords / "loss.sim--geo").exists()
    assert (dpath_coords / "loss.sim--cos" / "_trial" / "2" / "trial_metadata.json").exists()
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_live_rm" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--cos"]}}
    assert "geo" not in (tmp_path / _CAMP / "_study" / "cmp_live_rm" / "_phase" / "screen" / "phase_manifest.log").read_text(encoding="utf-8")


def test_run_study_live_edit_kills_the_render_before_pruning_its_trial(tmp_path, monkeypatch) -> None:
    # the render of the trial that just finished overlaps the next round's re-plan: an edit that drops that trial (here
    # its seed) deletes the dir it is rendering from, so the runner kills the render before applying the plan -- killed,
    # not waited out: a blocking wait idles the GPUs for the render's duration, past the cluster's 1-hour
    # 0%-utilization cancellation, and the render's output goes with the dir anyway
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    study = dict(n_trials_refine=None, trainval=False, datasets=("cub",),
                   ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, n_trials_screen=2, **study)
    monkeypatch.setattr(cr, "_trial_has_manif_cache", lambda dpath_trial: True)

    waited = []  # (rendered trial, whether its dir still stood) at the first wait on each render
    killed = []  # same, at each _kill_render

    class _Render:
        pid = 1234
        def __init__(self, camp_name, study_name, phase, trial):
            self.camp_name, self.study_name, self.phase, self.trial, self.running = camp_name, study_name, phase, trial, True
            self.trial_rel = cr._render_trial_rel(camp_name, study_name, phase, trial)
        def poll(self): return None if self.running else 0
        def wait(self, timeout=None):
            if self.running:
                waited.append((self.trial_rel, (tmp_path / self.trial_rel).exists()))
            self.running = False
            return 0
        def terminate(self): pass
    monkeypatch.setattr(cr, "_spawn_render", lambda camp_name, study_name, phase, trial: _Render(camp_name, study_name, phase, trial))

    def _fake_kill_render(render):
        killed.append((render.trial_rel, (tmp_path / render.trial_rel).exists()))
        render.running = False

    monkeypatch.setattr(cr, "_kill_render", _fake_kill_render)

    fake_ok = cr._run_trial_subprocess

    def _drop_seed_during_second(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if cfg_dict["seed"] == 43:  # saved while the seed-43 trial runs
            _set_study(monkeypatch, n_trials_screen=1, **study)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _drop_seed_during_second)
    assert cr.run_study(_CAMP, "cmp_live_wait", None)[0]

    assert scheduled == [("sp", "base", "cub", 42), ("sp", "base", "cub", 43)]
    rel = _CAMP + "/_study/cmp_live_wait/_phase/screen/_dataset/cub/_arm/sp/_coord/base/_trial/"
    assert waited == [(rel + "1", True)]  # only the at-most-one-in-flight wait before seed 43's render spawned
    assert killed == [(rel + "2", True)]  # the dropped seed's render: killed before its dir went, never waited out
    assert not (tmp_path / rel / "2").exists()
    assert (tmp_path / rel / "1" / "trial_metadata.json").exists()


def test_run_study_live_edit_during_refine_screens_added_arm_first(tmp_path, monkeypatch) -> None:
    # an arm added while the refine phase runs needs screening before it can be picked: the refine phase hands back, the
    # screening phase runs the new arm's trials (the old ones are complete), then refine resumes with the new arm's
    # pick alongside the recorded one
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo", ("hp", "cub"): "loss.sim--cos"})
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM)
    fake_ok = cr._run_trial_subprocess

    def _add_hp_during_first_refine_trial(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if cfg_dict["phase"] == "refine" and len(scheduled) == 3:
            _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=2, trainval=False, datasets=("cub",),
                         ablation_arms=_ARMS_SP_HP, hpo_coords=_COORDS_SIM)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _add_hp_during_first_refine_trial)
    assert cr.run_study(_CAMP, "cmp_live_refine", None)[0]

    assert scheduled == [
        ("screen", "cub", "sp", "loss.sim--cos", 42), ("screen", "cub", "sp", "loss.sim--geo", 42),
        ("refine", "cub", "sp", "loss.sim--geo", 43),
        ("screen", "cub", "hp", "loss.sim--cos", 42), ("screen", "cub", "hp", "loss.sim--geo", 42),
        ("refine", "cub", "hp", "loss.sim--cos", 43),
    ]
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_live_refine" / "_phase" / "refine" / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["loss.sim--geo"], "hp": ["loss.sim--cos"]}}
    assert json.loads((tmp_path / _CAMP / "_study" / "cmp_live_refine" / "_phase" / "screen" / "phase_metadata.json").read_text())["matrix"] == {
        "cub": {"sp": ["loss.sim--cos", "loss.sim--geo"], "hp": ["loss.sim--cos", "loss.sim--geo"]}
    }


def test_run_study_live_edit_switches_refine_off(tmp_path, monkeypatch) -> None:
    # n-trials-refine set to null while the refine phase runs ends the study after the running trial; the refine tree
    # is left as is
    scheduled = _setup_phased_study(tmp_path, monkeypatch, {("sp", "cub"): "loss.sim--geo"})
    _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=3, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM)
    fake_ok = cr._run_trial_subprocess

    def _switch_refine_off(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if cfg_dict["phase"] == "refine":
            _set_study(monkeypatch, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                         ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_COORDS_SIM)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _switch_refine_off)
    assert cr.run_study(_CAMP, "cmp_live_off", None)[0]

    assert [t for t in scheduled if t[0] == "refine"] == [("refine", "cub", "sp", "loss.sim--geo", 43)]
    assert (tmp_path / _CAMP / "_study" / "cmp_live_off" / "_phase" / "refine" / "_dataset" / "cub" / "_arm" / "sp" / "_coord" / "loss.sim--geo" / "_trial" / "2" / "trial_metadata.json").exists()


def test_run_study_live_edit_switches_the_study_off(tmp_path, monkeypatch, capsys) -> None:
    # `active: false` saved while a trial runs ends the study after that trial: no further trial of it is
    # launched, it still counts as run (True: the queue moves on) and its tree is left as is. Switched back on, a
    # relaunch resumes it: the completed trial is skipped, the rest run
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    study = dict(n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub", "leps"),
                   ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    _set_study(monkeypatch, **study)
    fake_ok = cr._run_trial_subprocess

    def _switch_off_during_first(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        _set_study(monkeypatch, active=False, **study)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _switch_off_during_first)
    completed, _ = cr.run_study(_CAMP, "cmp_live_inactive", None)

    assert completed is True and scheduled == [("sp", "base", "cub", 42)]
    dpath_datasets = tmp_path / _CAMP / "_study" / "cmp_live_inactive" / "_phase" / "screen" / "_dataset"
    fpath_trial = dpath_datasets / "cub" / "_arm" / "sp" / "_coord" / "base" / "_trial" / "1" / "trial_metadata.json"
    assert json.loads(fpath_trial.read_text())["complete"] is True
    assert not (dpath_datasets / "leps" / "_arm" / "sp" / "_coord").exists()  # the trial not launched left no coord dir
    meta = json.loads((dpath_datasets.parent / "phase_metadata.json").read_text())
    assert meta["matrix"] == {"cub": {"sp": ["base"]}, "leps": {"sp": ["base"]}}  # the plan stays on record
    assert f"Study: '{_CAMP}/cmp_live_inactive' screen: switched off (active: false)" in capsys.readouterr().out

    monkeypatch.setattr(cr, "_run_trial_subprocess", fake_ok)
    _set_study(monkeypatch, **study)  # switched back on
    completed, _ = cr.run_study(_CAMP, "cmp_live_inactive", None)

    assert completed is True and scheduled == [("sp", "base", "cub", 42), ("sp", "base", "leps", 42)]
    assert "[1/2] SKIP (completed): cub/sp/base/1" in capsys.readouterr().out
    assert json.loads(fpath_trial.read_text())["complete"] is True


def test_run_phase_hands_a_switched_off_study_back_untouched(tmp_path, monkeypatch) -> None:
    # a study that reads `active: false` as its phase is entered is handed back 'inactive' before any plan is
    # applied: no trial is launched and nothing of the phase is created
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, active=False, n_trials_screen=1, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=_ARM_SP, hpo_coords=_BASE_COORD)
    cfg_snapshot = cr._load_or_build_campaign_config(_CAMP)

    outcome, render_proc = cr._run_phase(_CAMP, "cmp_inactive", "screen", cfg_snapshot,
                                         cr._Study(_CAMP, "cmp_inactive", cfg_snapshot), set(), None)

    assert (outcome, render_proc) == ("inactive", None) and scheduled == []
    assert not (tmp_path / _CAMP).exists()


def test_run_study_live_edit_invalid_yaml_keeps_last_plan(tmp_path, monkeypatch, capsys) -> None:
    # a yaml caught mid-edit between trials -- unparseable, or invalid (here an arm added under a duplicate name) --
    # is reported and ignored wholesale: the study carries on with its last good plan, and picks the file up again
    # once it is valid
    scheduled = _setup_completing_study(tmp_path, monkeypatch)
    _set_study(monkeypatch, n_trials_screen=3, n_trials_refine=None, trainval=False, datasets=("cub",),
                 ablation_arms=[[{"loss.loss1.targ": "sp", "name": "sp"}]], hpo_coords=_BASE_COORD)
    fake_ok = cr._run_trial_subprocess
    arms_sp_hp = [[{"loss.loss1.targ": "sp", "name": "sp"}, {"loss.loss1.targ": "phylo", "name": "hp"}]]

    def _unparseable(camp_name, study_name, aliases=None):
        raise yaml.YAMLError("mapping values are not allowed here")

    def _edit_between_trials(cfg_dict, spare_render_pid=None):
        fake_ok(cfg_dict, spare_render_pid)
        if len(scheduled) == 1:
            monkeypatch.setattr(cr, "_load_study_config", _unparseable)
        elif len(scheduled) == 2:  # hp added, but twice over: the read is invalid, so the addition doesn't take
            _set_study(monkeypatch, n_trials_screen=3, n_trials_refine=None, trainval=False, datasets=("cub",),
                         ablation_arms=[[*arms_sp_hp[0], {"loss.loss1.targ": "phylo", "name": "hp"}]], hpo_coords=_BASE_COORD)
        elif len(scheduled) == 3:  # valid again: hp is planned over every seed
            _set_study(monkeypatch, n_trials_screen=3, n_trials_refine=None, trainval=False, datasets=("cub",),
                         ablation_arms=arms_sp_hp, hpo_coords=_BASE_COORD)

    monkeypatch.setattr(cr, "_run_trial_subprocess", _edit_between_trials)
    assert cr.run_study(_CAMP, "cmp_live_bad", None)[0]

    assert scheduled == [("sp", "base", "cub", 42), ("sp", "base", "cub", 43), ("sp", "base", "cub", 44),
                         ("hp", "base", "cub", 42), ("hp", "base", "cub", 43), ("hp", "base", "cub", 44)]
    out = capsys.readouterr().out
    assert f"study '{_CAMP}/cmp_live_bad': config invalid -- keeping the last good read until it is fixed: mapping values" in out
    assert "Duplicate ablation-arms name: hp" in out
    meta = json.loads((tmp_path / _CAMP / "_study" / "cmp_live_bad" / "_phase" / "screen" / "phase_metadata.json").read_text())
    assert meta["seeds"] == [42, 43, 44] and meta["matrix"] == {"cub": {"sp": ["base"], "hp": ["base"]}}


def test_stash_nccl_dumps_moves_dumps_and_strips_prefix(tmp_path) -> None:
    (tmp_path / "nccl_trace_sp_base_cub_42_rank0").write_text("dump0")
    (tmp_path / "nccl_trace_sp_base_cub_42_rank1").write_text("dump1")
    (tmp_path / "phase_metadata.json").write_text("{}")

    cr._stash_nccl_dumps(tmp_path)

    assert (tmp_path / "nccl_traces" / "sp_base_cub_42_rank0").read_text() == "dump0"
    assert (tmp_path / "nccl_traces" / "sp_base_cub_42_rank1").read_text() == "dump1"
    assert not list(tmp_path.glob("nccl_trace_*"))
    assert (tmp_path / "phase_metadata.json").exists()


def test_stash_nccl_dumps_tolerates_another_attempt_stashing_the_same_dumps(tmp_path, monkeypatch) -> None:
    # every attempt stashes whatever dumps the phase dir holds on its way out, and a job chain's workers run several
    # attempts of one phase at a time: two that end together list the same files, and the one that comes second to a
    # file finds it gone -- moved, by the other, to where it was going. That is no failure of its (finished) trial
    for rank in range(3):
        (tmp_path / f"nccl_trace_sp_base_cub_42_rank{rank}").write_text(f"dump{rank}")
    rename, others = Path.rename, []

    def rename_after_the_other_attempt(self, target):
        if not others:  # the other attempt gets to all of them between this one's listing and its first move
            others.append(self)
            cr._stash_nccl_dumps(tmp_path)
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_after_the_other_attempt)

    cr._stash_nccl_dumps(tmp_path)

    assert sorted(fpath.name for fpath in (tmp_path / "nccl_traces").iterdir()) == [f"sp_base_cub_42_rank{rank}" for rank in range(3)]
    assert not list(tmp_path.glob("nccl_trace_*"))


def test_stash_nccl_dumps_without_dumps_creates_nothing(tmp_path) -> None:
    (tmp_path / "phase_metadata.json").write_text("{}")

    cr._stash_nccl_dumps(tmp_path)

    assert not (tmp_path / "nccl_traces").exists()


def test_stash_nccl_dumps_accumulates_into_existing_dir(tmp_path) -> None:
    (tmp_path / "nccl_traces").mkdir()
    (tmp_path / "nccl_traces" / "earlier_cub_7_rank0").write_text("old")
    (tmp_path / "nccl_trace_sp_base_cub_42_rank0").write_text("new")

    cr._stash_nccl_dumps(tmp_path)

    assert (tmp_path / "nccl_traces" / "earlier_cub_7_rank0").read_text() == "old"
    assert (tmp_path / "nccl_traces" / "sp_base_cub_42_rank0").read_text() == "new"


def test_is_dirty_tracks_tracked_file_edits_and_an_untracked_study_yaml(tmp_path, monkeypatch) -> None:
    # phase_metadata.json's provenance flag, held against the campaign's commit (camp_metadata.json): staged/unstaged edits to tracked files make the
    # checkout dirty, other untracked files (stray notebooks, temp/) don't -- git describe --dirty semantics -- except
    # the study's own yaml, config/campaigns/CAMP/STUDY.yaml, which the commit must have for the run to be its code
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "config" / "campaigns" / "camp").mkdir(parents=True)
    (tmp_path / "config" / "campaigns" / "camp" / "study.yaml").write_text("x")
    git("add", "a.py", "config/campaigns/camp/study.yaml")
    git("commit", "-q", "-m", "init")
    monkeypatch.setattr(cr, "__file__", str(tmp_path / "campaign_runner.py"))  # _is_dirty runs git in its module's dir

    assert cr._is_dirty("camp", "study") is False
    (tmp_path / "untracked.ipynb").write_text("x")
    assert cr._is_dirty("camp", "study") is False
    (tmp_path / "config" / "campaigns" / "camp" / "sub_new.yaml").write_text("x")
    assert cr._is_dirty("camp", "sub_new") is True  # the study's own yaml is untracked
    (tmp_path / "a.py").write_text("y")
    assert cr._is_dirty("camp", "study") is True
    git("add", "a.py")
    assert cr._is_dirty("camp", "study") is True
