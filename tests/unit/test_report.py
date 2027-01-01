import json
import math
import os
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pytest
from openpyxl import load_workbook

from utils import report
from utils.config import StatsConfig, freeze_aliases, regime_path
from utils.train import ArtifactManager
from utils.utils import load_pickle, save_pickle
from utils.paths import paths


# {regime key: reported name} for the regimes in play, the shape utils.config.eval_regimes hands the
# renderers; the fixtures below write every regime's files, so all four are exercised
_EVAL_REGIMES = {"native": "Native", "native-macro": "Native-Macro", "joint": "Joint", "joint-macro": "Joint-Macro"}
_REGIME_KEYS = tuple(_EVAL_REGIMES)
_SUPP_OFF = {"primitive": False, "n-shot": False}
_SUPP_PRIM = {"primitive": True, "n-shot": False}


def _stats(**overrides):
    """A StatsConfig as the tests style their renders -- every switch off, the std spread, 150 dpi -- unless overridden."""
    return StatsConfig(**{"spread_type": "std", "bold_high": False, "ordered": False, "heatmap": False,
                          "supp_scores": _SUPP_OFF, "overrides": False, "dpi": 150, **overrides})
_MAP_LABELS = ["Global", "ID", "OOD", "I2T", "I2I", "T2I"]
_PRIM_MAP_LABELS = _MAP_LABELS + ["ID I2T", "ID I2I", "ID T2I", "OOD I2T", "OOD I2I", "OOD T2I"]


def _scores_file(dpath, regime_key):
    """Regime `regime_key`'s score file under `dpath` (utils.config.regime_path), its dir made."""
    fpath = regime_path(dpath, regime_key, "scores", ".json")
    fpath.parent.mkdir(parents=True, exist_ok=True)
    return fpath


def _dpath_coord(dpath_phase, dataset, arm, coord):
    return dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord


def _fpath_wb(dpath_phase, kind):
    """Native's `kind` workbook of the phase at `dpath_phase` (report.fpath_workbook)."""
    return report.fpath_workbook(dpath_phase, kind, "native")


def _write_meta(dpath_phase, arms, coords, datasets, matrix=None, seeds=(42,)) -> None:
    """The phase's phase_metadata.json, its `matrix` ({dataset: {arm: [coords]}}, the planned combos) defaulting
    to every coord under every arm on every dataset -- the screening phase's shape -- its planned trial
    `seeds` (only arm_complete reads those) and its planned `coords` ({coord: overrides}: the hpo2d tables read their
    variables off those) -- the overrides `coords` maps its names to when it is a dict, none otherwise."""
    if matrix is None:
        matrix = {dataset: {arm: list(coords) for arm in arms} for dataset in datasets}
    planned = dict.fromkeys(coord for arms_ in matrix.values() for coords_ in arms_.values() for coord in coords_)
    payloads = {coord: coords[coord] if isinstance(coords, dict) else {} for coord in planned}
    dpath_phase.mkdir(parents=True, exist_ok=True)
    (dpath_phase / "phase_metadata.json").write_text(json.dumps({"matrix": matrix, "seeds": list(seeds), "coords": payloads}))


def _captured(grids, *tail):
    """The captured table grid whose scores.png sits under the dir sequence `tail` (e.g. 'dataset_summary', 'performance': native's; a secondary regime's sits one secondary/ deeper)."""
    return next(grid for fpath, grid in grids if fpath.parent.parts[-len(tail):] == tail)


def test_aggregate_metric_stats_ste_spread() -> None:
    # ste = std / sqrt(n): 7.07 / sqrt(2) = 5.00
    trials = [
        {"scores": {"comp": {"map": {"global": 0.50}}}},
        {"scores": {"comp": {"map": {"global": 0.60}}}},
    ]

    out = report._aggregate_metric_stats(trials, "ste")

    assert out["scores"]["comp"]["map"]["global"] == "55.00 ± 5.000"


def test_aggregate_metric_stats_single_trial_formats_leaves_as_percent() -> None:
    trials = [{"scores": {"comp": {"map": {"global": 0.5029}}}}]

    out = report._aggregate_metric_stats(trials, "std")

    assert out == {"scores": {"comp": {"map": {"global": "50.29"}}}}


def test_aggregate_metric_stats_reports_numbers_below_ten_to_three_decimals() -> None:
    # each number on its own, mean and spread alike: three decimals where it reads below 10, two from there up
    trials = [{"few": 0.05, "global": 0.50}, {"few": 0.06, "global": 0.60}]

    assert report._aggregate_metric_stats(trials, "std") == {"few": "5.500 ± 0.707", "global": "55.00 ± 7.071"}
    # a number that rounds up to 10 reads as one from 10 up
    assert report._aggregate_metric_stats([{"global": 0.099996}], "std") == {"global": "10.00"}


def test_update_metric_stats_counts_trials_lacking_complete_flag(tmp_path, monkeypatch) -> None:
    # completion is now marked by the orchestrator after stats run, so update_metric_stats must aggregate
    # trials by their written selected-checkpoint (sel/) metrics -- not by a `complete` flag that
    # isn't set yet
    dataset = "cub"
    dpath_coord = tmp_path
    for trial, global_v in (("1", 0.50), ("2", 0.60)):
        dpath_selected = dpath_coord / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        for regime_key in _REGIME_KEYS:
            _scores_file(dpath_selected, regime_key).write_text(json.dumps({"comp": {"map": {"global": global_v}}}))

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_metric_stats(_EVAL_REGIMES, _stats())

    stats = json.loads((dpath_coord / "coord_summary" / "scores_agg.json").read_text())
    assert stats["n_trials"] == 2
    assert stats["comp"]["map"]["global"] == "55.00 ± 7.071"
    assert set(stats) == {"n_trials", "comp"}

    listview_text = (dpath_coord / "coord_summary" / "scores_trials.json").read_text()
    listview = json.loads(listview_text)
    assert listview["n_trials"] == 2
    assert set(listview) == {"n_trials", "comp"}
    assert listview["comp"]["map"]["global"] == ["50.00", "60.00"]
    # each leaf list stays on a single line
    assert '"global": ["50.00", "60.00"]' in listview_text
    # one aggregate + one listview file per eval regime
    for regime_key in _REGIME_KEYS:
        assert regime_path(dpath_coord / "coord_summary", regime_key, "scores_agg", ".json").exists()
        assert regime_path(dpath_coord / "coord_summary", regime_key, "scores_trials", ".json").exists()


def test_stats_are_rendered_only_for_the_eval_regimes_in_play(tmp_path, monkeypatch) -> None:
    # every renderer keys off the eval_regimes map it is handed (reporting.yaml's `eval`), not the set of
    # metrics files on disk: a regime left out gets no coord_summary files even when its metrics are there
    for trial in ("1", "2"):
        dpath_selected = tmp_path / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        for regime_key in _REGIME_KEYS:
            _scores_file(dpath_selected, regime_key).write_text(json.dumps({"comp": {"map": {"global": 0.50}}}))

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")

    report.update_metric_stats({"native": "Standard", "joint-macro": "GZSL"}, _stats())

    assert (tmp_path / "coord_summary" / "scores_agg.json").exists()
    assert (tmp_path / "coord_summary" / "secondary" / "scores_agg_joint-macro.json").exists()
    assert not (tmp_path / "coord_summary" / "secondary" / "scores_agg-native_macro.json").exists()
    assert not (tmp_path / "coord_summary" / "secondary" / "scores_agg-joint.json").exists()

    # native alone in play: no secondary/ dir at all
    shutil.rmtree(tmp_path / "coord_summary")
    report.update_metric_stats({"native": "Standard"}, _stats())
    assert sorted(p.name for p in (tmp_path / "coord_summary").iterdir()) == ["scores_agg.json", "scores_trials.json"]


def _write_trial_evals(dpath_trial, chkpt_scores, n_chkpts=None, killed=False, selected=True):
    """A trial's per-checkpoint eval files: chkpt_scores[i] = (comp.map.global, comp.acc.i2t) at
    checkpoint i, index 0 being the base eval; plus its trial_metadata.json (n_chkpts, killed, chkpt).
    n_chkpts defaults to the last written index, i.e. a completed trial; pass a larger one to
    leave the trial short of its final eval -- or, with killed=True, a trial killed at that last eval.
    chkpt is as an earlier checkpoint selection left it (the base eval: any selection rewrites it), which is what
    makes a finished trial complete for other trials' aggregations (_chkpt_dpaths); selected=False leaves it
    unset -- a trial that has not been through its own end-of-trial aggregation."""
    n_chkpts = len(chkpt_scores) - 1 if n_chkpts is None else n_chkpts
    for idx_eval, (map_v, acc_v) in enumerate(chkpt_scores):
        dpath_chkpt = dpath_trial / "eval" / "all" / str(idx_eval)
        dpath_chkpt.mkdir(parents=True)
        for regime_key in _REGIME_KEYS:
            _scores_file(dpath_chkpt, regime_key).write_text(json.dumps(
                {"comp": {"map": {"global": map_v}, "acc": {"i2t": acc_v}}}))
    (dpath_trial / "trial_metadata.json").write_text(json.dumps(  # one epoch per checkpoint: the mean curves' epoch axis
        {"n_chkpts": n_chkpts, "killed": killed, "chkpt": {"sel": 0, "best": 0} if selected else {"sel": None, "best": None},
         "progress": {"epoch": n_chkpts, "n_epochs": n_chkpts, "n_examps_seen": 100 * n_chkpts}}))


def _trial_chkpt(dpath_trial):
    """trial_metadata.json's chkpt: the eval indices update_chkpt_selection put behind eval/sel and eval/best."""
    return json.loads((dpath_trial / "trial_metadata.json").read_text())["chkpt"]


def test_update_chkpt_selection_picks_argmax_of_the_mean_curve(tmp_path, monkeypatch) -> None:
    # the coord picks ONE checkpoint index per regime -- argmax over the across-trial
    # MEAN curve, not each trial's own argmax -- and every trial is scored there. Trial 1 peaks at
    # chkpt 1 and trial 2 at chkpt 3, but the mean peaks at 2, so BOTH are scored at chkpt 2.
    dataset = "cub"
    dpath_coord = tmp_path
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(dpath_coord / "_trial" / "1", ((0.10, 0.10), (0.90, 0.90), (0.50, 0.50), (0.20, 0.20)))
    _write_trial_evals(dpath_coord / "_trial" / "2", ((0.10, 0.10), (0.10, 0.10), (0.70, 0.70), (0.80, 0.80)))

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    chkpt_means = load_pickle(dpath_coord / "coord_summary" / "chkpt_means.pkl")
    assert chkpt_means["n_trials"] == 2
    assert list(chkpt_means["chkpts"]) == [0, 1, 2, 3]  # the base eval leads the curve
    assert chkpt_means["epochs"] == pytest.approx([0.0, 1.0, 2.0, 3.0])  # k * n_epochs / n_chkpts
    assert chkpt_means["means"] == pytest.approx([0.10, 0.50, 0.60, 0.50])
    assert chkpt_means["idx_best"] == 2  # argmax over 1.., earliest on ties

    # sel: both trials scored at the SAME checkpoint -- neither trial's own argmax
    for trial, score in (("1", 0.50), ("2", 0.70)):
        sel = json.loads((dpath_coord / "_trial" / trial / "eval" / "sel" / "scores.json").read_text())
        assert sel["comp"]["map"]["global"] == score  # trial 1's own best was 0.90, trial 2's 0.80

    # best: each trial at its OWN argmax (trial 1 peaked at chkpt 1, trial 2 at chkpt 3); trial_metadata records both indices
    for trial, idx, score in (("1", 1, 0.90), ("2", 3, 0.80)):
        own = json.loads((dpath_coord / "_trial" / trial / "eval" / "best" / "scores.json").read_text())
        assert own["comp"]["map"]["global"] == score
        assert _trial_chkpt(dpath_coord / "_trial" / trial) == {"sel": 2, "best": idx}

    metadata = json.loads((tmp_path / "coord_metadata.json").read_text())
    assert metadata["sel_chkpt"] == {"idx": 2, "n_trials": 2, "mean_score": "0.6000"}
    for regime_key in _REGIME_KEYS:
        assert regime_path(dpath_coord / "coord_summary", regime_key, "chkpt_means", ".pkl").exists()
        assert regime_path(dpath_coord / "coord_summary", regime_key, "chkpt_means", ".png").exists()


def test_update_chkpt_selection_tells_apart_evals_closer_than_a_table_digit(tmp_path, monkeypatch) -> None:
    # an eval's score files carry its scores as computed (ArtifactManager.save_eval_data) and the selection reads
    # them back whole: checkpoints 1 and 2 agree to every digit a table shows, and the higher is still the pick --
    # not a tie handed to the earlier
    dpath_trial = tmp_path / "_trial" / "1"
    for idx_eval, global_v in enumerate((0.10, 0.500001, 0.500002)):
        ArtifactManager.save_eval_data(dpath_trial / "eval" / "all" / str(idx_eval), {
            "scores": {regime_key: {"comp": {"map": {"global": global_v}}} for regime_key in _REGIME_KEYS}})
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"n_chkpts": 2, "killed": False, "chkpt": {"sel": None, "best": None},
                                                                  "progress": {"epoch": 2, "n_epochs": 2, "n_examps_seen": 200}}))
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dpath_trial", dpath_trial)  # the trial that has just finished: this process's own
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    assert _trial_chkpt(dpath_trial) == {"sel": 2, "best": 2}


def test_update_chkpt_selection_is_rank_0s_alone(tmp_path, monkeypatch) -> None:
    # a multi-GPU trial's other ranks reselect nothing: the selection rewrites eval/sel/ and trial_metadata.json's
    # chkpt for the whole coord, which is rank 0's to do -- under the phase's report lock, which only rank 0 takes
    # (train.run_training). A rank doing it outside the lock would rewrite what another trial's aggregation reads
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(tmp_path / "_trial" / "1", ((0.10, 0.10), (0.90, 0.90)), selected=False)
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dpath_trial", tmp_path / "_trial" / "1")
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 1)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    assert not (tmp_path / "_trial" / "1" / "eval" / "sel").exists() and not (tmp_path / "coord_summary").exists()
    assert _trial_chkpt(tmp_path / "_trial" / "1") == {"sel": None, "best": None}


def test_update_chkpt_selection_scores_every_regime_at_natives_pick(tmp_path, monkeypatch) -> None:
    # native alone selects: joint's own curve peaks at chkpt 1, but every regime's sel/ and best/ file
    # is the eval native picked (chkpt 2) -- one eval per trial across regimes. joint's chkpt_means keep
    # joint's own curve, with joint's own pick (chkpt 1) marked
    dpath_trial = tmp_path / "_trial" / "1"
    for idx_eval, (native_v, joint_v) in enumerate(((0.10, 0.10), (0.30, 0.90), (0.60, 0.20))):
        dpath_chkpt = dpath_trial / "eval" / "all" / str(idx_eval)
        for regime_key in _REGIME_KEYS:
            _scores_file(dpath_chkpt, regime_key).write_text(json.dumps(
                {"comp": {"map": {"global": joint_v if regime_key.startswith("joint") else native_v}}}))
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"n_chkpts": 2, "killed": False, "chkpt": {"sel": None, "best": None},
                                                                  "progress": {"epoch": 2, "n_epochs": 2, "n_examps_seen": 200}}))
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dpath_trial", dpath_trial)  # the trial that has just finished: this process's own
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    assert _trial_chkpt(dpath_trial) == {"sel": 2, "best": 2}
    for name in ("sel", "best"):
        for regime_key in _REGIME_KEYS:  # each regime's file is a verbatim copy of its eval-2 file
            data = json.loads(regime_path(dpath_trial / "eval" / name, regime_key, "scores", ".json").read_text())
            assert data == json.loads(regime_path(dpath_trial / "eval" / "all" / "2", regime_key, "scores", ".json").read_text())
    joint = json.loads(regime_path(dpath_trial / "eval" / "sel", "joint", "scores", ".json").read_text())
    assert joint["comp"]["map"]["global"] == 0.20  # joint at native's pick, not its own 0.90
    chkpt_means = load_pickle(regime_path(tmp_path / "coord_summary", "joint", "chkpt_means", ".pkl"))
    assert chkpt_means["means"] == pytest.approx([0.10, 0.90, 0.20]) and chkpt_means["idx_best"] == 1
    assert json.loads((tmp_path / "coord_metadata.json").read_text())["sel_chkpt"] == {"idx": 2, "n_trials": 1, "mean_score": "0.6000"}


def test_update_chkpt_selection_copies_viz(tmp_path, monkeypatch) -> None:
    # sel/viz/ and best/viz/ mirror the viz/ stills (every panel-group dir, not cache/) of the eval each
    # one's metrics came from: trials 1 and 2 both select chkpt 2 (the mean's peak) while trial 1's own best is chkpt 1.
    # trial 2 has no viz/ (outside the viz seed window): no viz/ copy at all; and a stale copy from
    # an earlier selection is replaced, not merged
    _write_trial_evals(tmp_path / "_trial" / "1", ((0.10, 0.10), (0.90, 0.90), (0.50, 0.50), (0.20, 0.20)))
    _write_trial_evals(tmp_path / "_trial" / "2", ((0.10, 0.10), (0.10, 0.10), (0.70, 0.70), (0.80, 0.80)))
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    for idx in ("1", "2"):
        dpath_viz = tmp_path / "_trial" / "1" / "eval" / "all" / idx / "viz"
        for sub in ("6panel/joint.png", "2panel/pca/joint.png", "cache/embs.npz"):
            (dpath_viz / sub).parent.mkdir(parents=True, exist_ok=True)
            (dpath_viz / sub).write_text(f"eval{idx}")
    fpath_stale = tmp_path / "_trial" / "1" / "eval" / "sel" / "viz" / "7panel" / "stale.png"
    fpath_stale.parent.mkdir(parents=True)
    fpath_stale.write_text("stale")

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    dpath_evals = tmp_path / "_trial" / "1" / "eval"
    for name, idx in (("sel", "2"), ("best", "1")):
        for sub in ("6panel/joint.png", "2panel/pca/joint.png"):
            assert (dpath_evals / name / "viz" / sub).read_text() == f"eval{idx}"
        assert not (dpath_evals / name / "viz" / "cache").exists()
    assert not fpath_stale.exists()
    assert not (tmp_path / "_trial" / "2" / "eval" / "sel" / "viz").exists()


def test_update_chkpt_selection_excludes_unfinished_trials(tmp_path, monkeypatch) -> None:
    # a trial short of its final eval doesn't enter the mean at all (nor get a sel/ or best/):
    # here trial 2 stopped at chkpt 1 of 2
    dataset = "cub"
    dpath_coord = tmp_path
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(dpath_coord / "_trial" / "1", ((0.90, 0.90), (0.10, 0.10), (0.30, 0.30)))
    _write_trial_evals(dpath_coord / "_trial" / "2", ((0.10, 0.10), (0.99, 0.99)), n_chkpts=2, selected=False)

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    chkpt_means = load_pickle(dpath_coord / "coord_summary" / "chkpt_means.pkl")
    assert chkpt_means["n_trials"] == 1  # only trial 1 counted
    assert chkpt_means["means"] == pytest.approx([0.90, 0.10, 0.30])  # trial 1's curve alone
    assert list(chkpt_means["spreads"]) == [0.0] * 3  # ddof=1 undefined for one trial -> flat band
    assert chkpt_means["idx_best"] == 0  # the base eval competes like any checkpoint, and 0.90 tops the curve
    assert _trial_chkpt(dpath_coord / "_trial" / "1") == {"sel": 0, "best": 0}  # the trial's own argmax lands on the base eval too
    assert not (dpath_coord / "_trial" / "2" / "eval" / "sel").exists()
    assert not (dpath_coord / "_trial" / "2" / "eval" / "best").exists()
    assert _trial_chkpt(dpath_coord / "_trial" / "2") == {"sel": None, "best": None}


def test_update_chkpt_selection_base_eval_competes_like_any_checkpoint(tmp_path, monkeypatch) -> None:
    # the base eval (index 0) competes like any checkpoint: here it tops the mean
    # curve, so every trial's sel/ is a copy of its eval/all/0/, and trial 1's own argmax is the
    # base too while trial 2's is chkpt 2
    dataset = "cub"
    dpath_coord = tmp_path
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(dpath_coord / "_trial" / "1", ((0.90, 0.90), (0.10, 0.10), (0.30, 0.30)))
    _write_trial_evals(dpath_coord / "_trial" / "2", ((0.50, 0.50), (0.20, 0.20), (0.60, 0.60)))

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    chkpt_means = load_pickle(dpath_coord / "coord_summary" / "chkpt_means.pkl")
    assert chkpt_means["means"] == pytest.approx([0.70, 0.15, 0.45])
    assert chkpt_means["idx_best"] == 0
    for trial, score in (("1", 0.90), ("2", 0.50)):
        sel = json.loads((dpath_coord / "_trial" / trial / "eval" / "sel" / "scores.json").read_text())
        assert sel["comp"]["map"]["global"] == score
    for trial, idx, score in (("1", 0, 0.90), ("2", 2, 0.60)):
        own = json.loads((dpath_coord / "_trial" / trial / "eval" / "best" / "scores.json").read_text())
        assert own["comp"]["map"]["global"] == score
        assert _trial_chkpt(dpath_coord / "_trial" / trial) == {"sel": 0, "best": idx}
    metadata = json.loads((tmp_path / "coord_metadata.json").read_text())
    assert metadata["sel_chkpt"] == {"idx": 0, "n_trials": 2, "mean_score": "0.7000"}


def test_chkpt_dpaths_completes_a_killed_trial_at_its_kill_checkpoint(tmp_path) -> None:
    # a trial killed at eval k (kill-thresh; trial_metadata.json's killed flag) is complete with its
    # evals ending there, where the same evals without the flag are a trial still short of its final
    _write_trial_evals(tmp_path / "killed", ((0.5, 0.5), (0.4, 0.4), (0.3, 0.3)), n_chkpts=5, killed=True)
    _write_trial_evals(tmp_path / "short", ((0.5, 0.5), (0.4, 0.4), (0.3, 0.3)), n_chkpts=5)

    assert [d.name for d in report._chkpt_dpaths(tmp_path / "killed")] == ["0", "1", "2"]
    assert report._chkpt_dpaths(tmp_path / "short") is None


def test_chkpt_dpaths_counts_another_trial_only_once_it_has_been_selected(tmp_path, monkeypatch) -> None:
    # trials can finish side by side (a job chain's workers). One whose final eval is in but whose own end-of-trial
    # aggregation has not run yet -- chkpt unset: nothing has selected it, it has no eval/sel/ -- is complete for
    # its own process alone; for every other trial's aggregation it is not there yet
    dpath_mine, dpath_other = tmp_path / "_trial" / "1", tmp_path / "_trial" / "2"
    _write_trial_evals(dpath_mine, ((0.10, 0.10), (0.30, 0.30)), selected=False)
    _write_trial_evals(dpath_other, ((0.10, 0.10), (0.90, 0.90)), selected=False)
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dpath_trial", dpath_mine)
    monkeypatch.setattr(ArtifactManager, "dataset", "cub")

    assert [d.name for d in report._chkpt_dpaths(dpath_mine)] == ["0", "1"]
    assert report._chkpt_dpaths(dpath_other) is None

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())  # this trial's own aggregation: over itself alone

    assert load_pickle(tmp_path / "coord_summary" / "chkpt_means.pkl")["n_trials"] == 1
    assert _trial_chkpt(dpath_mine) == {"sel": 1, "best": 1}
    assert _trial_chkpt(dpath_other) == {"sel": None, "best": None} and not (dpath_other / "eval" / "sel").exists()

    # ...and the other trial's turn, in its own process: the first is selected by now, so both are in
    monkeypatch.setattr(ArtifactManager, "dpath_trial", dpath_other)
    assert [d.name for d in report._chkpt_dpaths(dpath_mine)] == ["0", "1"]
    report.update_chkpt_selection(_EVAL_REGIMES, _stats())
    assert load_pickle(tmp_path / "coord_summary" / "chkpt_means.pkl")["n_trials"] == 2
    assert _trial_chkpt(dpath_mine) == _trial_chkpt(dpath_other) == {"sel": 1, "best": 1}


def test_update_chkpt_selection_scores_killed_trials_at_their_own_best(tmp_path, monkeypatch) -> None:
    # trial 2 was killed at chkpt 1 of 3 (nothing beat its base), so it has no eval at the coord's
    # selected index: it stays out of the mean curve (trial 1's alone, selecting chkpt 2) and is scored at
    # its own best eval -- the base here, since nothing beat it
    dataset = "cub"
    dpath_coord = tmp_path
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(dpath_coord / "_trial" / "1", ((0.10, 0.10), (0.30, 0.30), (0.60, 0.60), (0.50, 0.50)))
    _write_trial_evals(dpath_coord / "_trial" / "2", ((0.40, 0.40), (0.20, 0.20)), n_chkpts=3, killed=True)

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    chkpt_means = load_pickle(dpath_coord / "coord_summary" / "chkpt_means.pkl")
    assert chkpt_means["n_trials"] == 1
    assert chkpt_means["means"] == pytest.approx([0.10, 0.30, 0.60, 0.50])
    assert chkpt_means["idx_best"] == 2
    sel = json.loads((dpath_coord / "_trial" / "1" / "eval" / "sel" / "scores.json").read_text())
    assert sel["comp"]["map"]["global"] == 0.60 and _trial_chkpt(dpath_coord / "_trial" / "1") == {"sel": 2, "best": 2}
    sel = json.loads((dpath_coord / "_trial" / "2" / "eval" / "sel" / "scores.json").read_text())
    assert sel["comp"]["map"]["global"] == 0.40 and _trial_chkpt(dpath_coord / "_trial" / "2") == {"sel": 0, "best": 0}
    own = json.loads((dpath_coord / "_trial" / "2" / "eval" / "best" / "scores.json").read_text())
    assert own == sel
    metadata = json.loads((tmp_path / "coord_metadata.json").read_text())
    assert metadata["sel_chkpt"] == {"idx": 2, "n_trials": 1, "mean_score": "0.6000"}


def test_update_chkpt_selection_selects_over_killed_trials_when_all_were_killed(tmp_path, monkeypatch) -> None:
    # every trial killed at chkpt 1 of 3: their equally short curves form the mean curve (so the coord
    # still has a selection for the refine pick / trainval stop); each is still scored at its own best --
    # the base eval, which nothing beat
    dataset = "cub"
    dpath_coord = tmp_path
    (tmp_path / "coord_metadata.json").write_text(json.dumps({"n_crashes": {}, "sel_chkpt": {}}))
    _write_trial_evals(dpath_coord / "_trial" / "1", ((0.50, 0.50), (0.20, 0.20)), n_chkpts=3, killed=True)
    _write_trial_evals(dpath_coord / "_trial" / "2", ((0.40, 0.40), (0.30, 0.30)), n_chkpts=3, killed=True)

    monkeypatch.setattr(ArtifactManager, "dpath_coord", tmp_path)
    monkeypatch.setattr(ArtifactManager, "dataset", dataset)

    report.update_chkpt_selection(_EVAL_REGIMES, _stats())

    chkpt_means = load_pickle(dpath_coord / "coord_summary" / "chkpt_means.pkl")
    assert chkpt_means["n_trials"] == 2
    assert list(chkpt_means["chkpts"]) == [0, 1]
    assert chkpt_means["means"] == pytest.approx([0.45, 0.25])
    assert chkpt_means["idx_best"] == 0
    for trial, score in (("1", 0.50), ("2", 0.40)):
        sel = json.loads((dpath_coord / "_trial" / trial / "eval" / "sel" / "scores.json").read_text())
        assert sel["comp"]["map"]["global"] == score and _trial_chkpt(dpath_coord / "_trial" / trial) == {"sel": 0, "best": 0}


def test_seed_sweep_complete(tmp_path, monkeypatch) -> None:
    # the phase workbooks re-render only once a trial number has completed across the whole matrix (the arm's
    # and dataset's pngs refresh at every trial completion instead). A trial short of its final eval doesn't count.
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    _write_meta(tmp_path, ["sp", "mp"], ["c0", "c1"], ["cub", "leps"])
    scores = ((0.10, 0.10), (0.30, 0.30))
    for arm in ("sp", "mp"):
        for coord in ("c0", "c1"):
            for dataset in ("cub", "leps"):
                _write_trial_evals(_dpath_coord(tmp_path, dataset, arm, coord) / "_trial" / "1", scores)
                # trial 2 has run everywhere but mp/c1/leps, where it stopped short of its final eval
                short = (arm, coord, dataset) == ("mp", "c1", "leps")
                _write_trial_evals(_dpath_coord(tmp_path, dataset, arm, coord) / "_trial" / "2", scores, n_chkpts=2 if short else None)

    assert report.seed_sweep_complete(1)
    assert not report.seed_sweep_complete(2)  # mp/c1/leps still short

    dpath_eval = _dpath_coord(tmp_path, "leps", "mp", "c1") / "_trial" / "2" / "eval" / "all" / "2"
    dpath_eval.mkdir()
    for regime_key in _REGIME_KEYS:  # its final eval lands -> the sweep closes
        _scores_file(dpath_eval, regime_key).write_text(json.dumps(
            {"comp": {"map": {"global": 0.30}, "acc": {"i2t": 0.30}}}))

    assert report.seed_sweep_complete(2)


def _comp(base: float) -> dict:
    return {
        "acc": {"i2t": base + 0.06},
        "map": {
            "global": base,
            "ood": base + 0.01,
            "id": base + 0.02,
            "i2t": base + 0.03,
            "i2i": base + 0.04,
            "t2i": base + 0.05,
        },
    }


def _scores_regime(comp: dict) -> dict:
    # full per-regime scores subtree as written to a per-regime metrics file: comp + per-partition primitive scores
    prim = {"map": {"i2t": 0.10, "i2i": 0.10, "t2i": 0.10}, "acc": {"i2t": 0.10}}
    return {"comp": comp, "id": prim, "ood": prim}


def _write_regime_metrics(dpath_selected, scores_regime: dict, macro: dict | None = None, killed: bool = False) -> None:
    # trial-end materialization (report.update_chkpt_selection) writes one metrics file per eval
    # regime; fixtures reuse one subtree per averaging axis. A completed trial also always has its trial_metadata.json (hardware
    # readings) and its coord's coord_metadata.json (crash counters), which the always-on
    # 'HW' sheet reads, and its coord's chkpt_means.pkl (the across-trial mean
    # curve the convergence plots read): placeholders are written here (the coord's only if
    # absent -- a curve whose selected point is the coord's first trial's score), for tests to
    # overwrite when they assert on them.
    macro = scores_regime if macro is None else macro
    dpath_trial = dpath_selected.parent.parent  # COORD/_trial/TRIAL_IDX/eval/sel
    dpath_coord = dpath_trial.parents[1]
    for regime_key, scores_regime in (("native", scores_regime), ("native-macro", macro), ("joint", scores_regime), ("joint-macro", macro)):
        _scores_file(dpath_selected, regime_key).write_text(json.dumps(scores_regime))
        fpath_means = regime_path(dpath_coord / "coord_summary", regime_key, "chkpt_means", ".pkl")
        if not fpath_means.exists():
            fpath_means.parent.mkdir(parents=True, exist_ok=True)
            save_pickle({
                "n_trials": 1,
                "chkpts": np.arange(2),
                "epochs": np.array([0.0, 2.0]),
                "means": np.array([0.0, scores_regime["comp"]["map"]["global"]]),
                "spreads": np.zeros(2),
                "idx_best": 1,
            }, fpath_means)
    # laid over whatever _write_trial_evals recorded (n_chkpts, chkpt), when the trial has evals
    fpath_meta = dpath_trial / "trial_metadata.json"
    metadata = json.loads(fpath_meta.read_text()) if fpath_meta.exists() else {}
    fpath_meta.write_text(json.dumps({
        **metadata,
        "runtime": {"train": {"mean": "1.00"}, "eval": {"mean": "1.00"}, "trial": "1.00"},
        "memory": {"ram": "1.0/128.0 GB", "vram": "1.0/178.4 GB"},
        "killed": killed,
        "progress": {"epoch": 2, "n_epochs": 2, "n_examps_seen": 200},  # the strips' epoch axis reads n_epochs
        "chkpt": {"sel": 1, "best": 1},  # the selection's indices, which the logit-scale tables read the series at
    }))
    # the strip figures and the logit-scale tables read every completed trial's recorded series, and every trial
    # records its logit scale (frozen or not), so these carry a minimal one: two batches, a BCE-family loss's empty
    # bound trio, the base and final evals at 0 and the last batch. The strip tests (_write_strip_trial) and the
    # scale-table tests (_write_scale_series) write their own series under test
    save_pickle({"epoch": {
        "n_examps_seen": [100, 200], "scale": [10.0, 10.0], "logit_scale": [2.3, 2.3], "scale2": [], "logit_scale2": [],
        **{f"{p}scale_req_{stat}": [] for p in ("", "log_") for stat in ("min", "mean", "max")},
        "sim_grad_entropy_pair_actual": [],
    }, "eval": {"n_examps_seen": [0, 200]}}, dpath_trial / "data_trial.pkl")
    fpath_meta_coord = dpath_coord / "coord_metadata.json"
    if not fpath_meta_coord.exists():
        # horizon: the coord's duration (utils.train.save_metadata_coord writes it for every coord); the
        # strip figures read its examps_per_epoch for their epoch axis, and skip these trials, which have no eval/
        fpath_meta_coord.write_text(json.dumps({
            "n_crashes": {"ram": 0, "vram": 0, "other": 0},
            "horizon": {"n_examps": {"total": 200, "warmup": 0}, "n_steps": {"total": 2, "warmup": 0}, "examps_per_epoch": 100},
        }))


def _entry(base: float, killed: bool = False) -> dict:
    # a _collect_comps entry: the comp score maps plus the trial's killed flag
    return {**_comp(base), "killed": killed}


def test_stats_table_grid_formats_by_trial_count() -> None:
    # row keys are tuples of key cells (one per header); the trial count goes on the last key cell
    grid, killed_rows = report._stats_table_grid(
        ("Arm", "Coord"),
        ("Global", "ID", "OOD", "I2T", "I2I", "T2I"),
        [
            (("hp", "c0"), [_entry(0.50), _entry(0.60)]),
            (("mp", "c0"), [_entry(0.50)]),
            (("sp", "c0"), []),
        ],
        "map",
        "std",
    )
    assert killed_rows == set()

    assert grid[0] == ["Arm", "Coord", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert [row[:2] for row in grid[1:]] == [["hp", "c0 (2)"], ["mp", "c0 (1)"], ["sp", "c0 (0)"]]
    assert grid[1][2] == "55.00 ± 7.071"  # 2 trials: mean ± std
    assert grid[2][2] == "50.00"  # 1 trial: mean only
    assert grid[3][2] == "-"  # 0 trials
    assert grid[1][3] == "57.00 ± 7.071"  # "ID" column reads score key "id"


def test_stats_table_grid_ste_spread() -> None:
    grid, _ = report._stats_table_grid(
        ("Arm",),
        ("Global",),
        [(("hp",), [_entry(0.50), _entry(0.60)])],
        "map",
        "ste",
    )

    assert grid[1][1] == "55.00 ± 5.000"  # ste = std / sqrt(n): 7.07 / sqrt(2)


def test_stats_table_grid_single_acc_column() -> None:
    grid, _ = report._stats_table_grid(
        ("Arm",),
        ("I2T",),
        [(("hp",), [_entry(0.50), _entry(0.60)])],
        "acc",
        "std",
    )

    assert grid == [["Arm", "I2T"], ["hp (2)", "61.00 ± 7.071"]]


def test_stats_table_grid_marks_killed_rows() -> None:
    # a row aggregating a killed trial (kill-thresh) shows the killed count on its key cell and is
    # reported for the renderers' yellow shading; its scores aggregate like any other
    grid, killed_rows = report._stats_table_grid(
        ("Coord",),
        ("Global",),
        [(("c0",), [_entry(0.50), _entry(0.60, killed=True)]), (("c1",), [_entry(0.40)])],
        "map",
        "std",
    )

    assert grid == [["Coord", "Global"], ["c0 (2, 1 killed)", "55.00 ± 7.071"], ["c1 (1)", "40.00"]]
    assert killed_rows == {1}


def test_agg_label_names_the_spread_only_where_a_cell_shows_one() -> None:
    # a table's title names what its cells carry: the mean ± the spread type, spelled as stats.yaml spells it, where
    # some cell aggregates several trials -- plain 'mean' where every cell is a single trial's (or empty)
    single = [["Coord", "Global"], ["c0 (1)", "40.00"], ["c1 (0)", "-"]]
    several = [["Coord", "Global"], ["c0 (2)", "55.00 ± 7.071"], ["c1 (1)", "40.00"]]

    assert report._agg_label("std", [single]) == "mean"
    assert report._agg_label("std", [several]) == "mean ± std"
    assert report._agg_label("ste", [single, several]) == "mean ± ste"


def test_update_arm_metrics_writes_pngs(tmp_path, monkeypatch) -> None:
    # the arm's arm_summary/performance/ tables + convergence plots for one dataset, with one 'Coord' row per coord of
    # the arm with >= 1 completed trial there -- "c1" is planned in phase_metadata.json but has no
    # trials, so it gets no row; an arm with no dir on the dataset (planned "mp", never launched) is
    # skipped outright. bold_high=True + heatmap=True exercise the real matplotlib styling paths
    # (winner bold + heatmap shading) end-to-end.
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))
    _write_meta(tmp_path, ["hp", "mp"], ["c0", "c1"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    report.update_arm_metrics("cub", "mp", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    dpath_stats = tmp_path / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "performance"
    for regime_key in _REGIME_KEYS:
        assert (regime_path(dpath_stats, regime_key, "scores", ".png")).exists()
        assert (regime_path(dpath_stats, regime_key, "convergence", ".png")).exists()
    assert not (tmp_path / "_dataset" / "cub" / "_arm" / "mp").exists()


def test_update_arm_metrics_rows_and_curves(tmp_path, monkeypatch) -> None:
    # grid contents: a 'Coord' key column, one row per coord with local trials (study order), their
    # mAP scores; the convergence plot overlays those coords' mean curves, the winner being
    # the highest mean at its own selected checkpoint (b: 0.60 at chkpt 2 -- a peaks earlier but lower)
    for coord, base in (("a", 0.40), ("b", 0.60)):
        dpath_selected = _dpath_coord(tmp_path, "cub", "hp", coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
    _write_chkpt_means(tmp_path, "cub", "hp", "a", [0.10, 0.40, 0.30], 1)
    _write_chkpt_means(tmp_path, "cub", "hp", "b", [0.10, 0.20, 0.60], 2)
    _write_meta(tmp_path, ["hp"], ["a", "b", "c"], ["cub"])

    grids, plotted = [], []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda curves, idx_win, score_name, title, fpath, dpi: plotted.append((fpath, curves, idx_win)))

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats())
    grids = [(fpath, grid) for fpath, grid in grids if fpath.name.startswith("scores")]  # the scale tables aside
    assert len(grids) == 4 and len(plotted) == 4  # one per eval regime
    assert _captured(grids, "arm_summary", "performance") == [
        ["Coord", *_MAP_LABELS],
        ["a (1)", "40.00", "42.00", "41.00", "43.00", "44.00", "45.00"],
        ["b (1)", "60.00", "62.00", "61.00", "63.00", "64.00", "65.00"],
    ]
    fpath, curves, idx_win = next(p for p in plotted if p[0].parent.parts[-2:] == ("arm_summary", "performance"))
    assert fpath.name == "convergence.png"
    assert [row for row, *_ in curves] == [("a",), ("b",)]
    assert curves[idx_win][0] == ("b",)


def _write_coord_overrides(dpath_phase, dataset, arm, coord, coord_payload) -> None:
    """The coord dir's overrides.json as the runner writes it at the coord's first trial launch
    (campaign_runner._write_overrides): its coord side the declared hpo-coords overrides, keys in the yaml's order."""
    dpath_coord = _dpath_coord(dpath_phase, dataset, arm, coord)
    dpath_coord.mkdir(parents=True, exist_ok=True)
    (dpath_coord / "overrides.json").write_text(json.dumps({"arm": {}, "coord": coord_payload}))


# the alias tables the hpo2d tests' studies froze unless a test freezes its own: an alias for two of the variables
# they sweep (lr.init with value aliases too), none for the third
_ALIASES = {"param": {"lr.init": "LR", "loss.logits.scalars.scale.init": "Scale0"},
            "param-value": {"lr.init": {2.0e-5: "2e-5", 2.0e-4: "2e-4"}},
            "universal-value": {True: "T", False: "F", None: "N"}}


def _campaign_phase(tmp_path, phase="screen", aliases=_ALIASES) -> Path:
    """A phase dir in its study's tree, tmp_path/camp/_study/s/_phase/PHASE, the study's study_baseline_config.json
    holding its frozen aliases as the runner writes them (utils.config.freeze_aliases): the hpo2d tables spell their
    variables and values by those. `aliases` their `config` block."""
    dpath_study = tmp_path / "camp" / "_study" / "s"
    dpath_study.mkdir(parents=True, exist_ok=True)
    (dpath_study / "study_baseline_config.json").write_text(json.dumps({"frozen": {"aliases": freeze_aliases({"config": aliases})}, "live": {}}))
    return dpath_study / "_phase" / phase


def _complete_trial(dpath_phase, coord, score, trial="1", killed=False) -> None:
    """One completed trial of (cub, hp, coord), scoring `score` in every eval regime."""
    dpath_selected = _dpath_coord(dpath_phase, "cub", "hp", coord) / "_trial" / trial / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_comp(score)), killed=killed)


def _draw_hpo2d(monkeypatch, dpath_phase) -> dict:
    """update_arm_metrics for (cub, hp) with the table drawing recorded: {hpo2d png name: (path, title, grid, winners,
    killed)}."""
    drawn = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_draw_table", lambda grid, n_keys, title, fpath, means, winners, killed, heatmap, dpi: drawn.append((fpath, title, grid, winners, killed)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)
    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    return {d[0].name: d for d in drawn if d[0].name.startswith("scores-hpo2d")}


def test_update_arm_metrics_hpo2d_table(tmp_path, monkeypatch) -> None:
    # the screening arm's arm_summary/performance/scores-hpo2d_VAR1_VAR2.png (+ secondary/..._REGIME.png): the coords'
    # Global mAP gridded over two hpo-coords variables, named in the file by their aliases -- the
    # earlier-listed down the rows, the later across the columns, each axis's values in the plan's order (the yaml's)
    # and spelled as the coord names spell them, by the campaign's aliases, value aliases included (2e-5, not
    # 2.0e-5). The variables and values
    # are the PLAN's (phase_metadata.json's coords), so a planned coord that never launched (hi_s16: no dir at all)
    # has its cell, reading '-' like one with no completed trial (hi_s4); a killed trial's cell is flagged; the one
    # bold cell is the grid's highest mean (lo_s4) -- the per-column winner hi_s1 (column 1) is not bolded
    dpath_phase = _campaign_phase(tmp_path)
    coords = {"lo_s1": (2.0e-5, 1), "lo_s4": (2.0e-5, 4), "lo_s16": (2.0e-5, 16),
              "hi_s1": (2.0e-4, 1), "hi_s4": (2.0e-4, 4), "hi_s16": (2.0e-4, 16)}
    for coord, score in {"lo_s1": 0.40, "lo_s4": 0.60, "lo_s16": 0.50, "hi_s1": 0.55}.items():
        _complete_trial(dpath_phase, coord, score, killed=coord == "hi_s1")
    _dpath_coord(dpath_phase, "cub", "hp", "hi_s4").mkdir(parents=True)
    _write_meta(dpath_phase, ["hp"], {coord: {"lr.init": lr, "loss.logits.scalars.scale.init": scale} for coord, (lr, scale) in coords.items()}, ["cub"])

    drawn = _draw_hpo2d(monkeypatch, dpath_phase)

    assert sorted(drawn) == ["scores-hpo2d_LR_Scale0.png", "scores-hpo2d_LR_Scale0_joint-macro.png", "scores-hpo2d_LR_Scale0_joint.png",
                             "scores-hpo2d_LR_Scale0_native-macro.png"]  # one per eval regime
    fpath, title, grid, winners, killed = drawn["scores-hpo2d_LR_Scale0.png"]
    assert fpath.parent.parts[-2:] == ("arm_summary", "performance")
    assert drawn["scores-hpo2d_LR_Scale0_joint-macro.png"][0].parent.parts[-2:] == ("performance", "secondary")
    assert title == "Global mAP (Native; mean)\nhp\nCUB"  # one trial a cell: no spread to name; two swept variables: nothing to take a maximum over
    assert grid == [
        ["LR \\ Scale0", "1", "4", "16"],  # the corner cell names the variables by their aliases
        ["2e-5", "40.00", "60.00", "50.00"],
        ["2e-4", "55.00", "-", "-"],
    ]
    assert winners == {(1, 2)} and killed == {(2, 1)}


def test_update_arm_metrics_hpo2d_tables_take_every_pair_at_the_best_of_the_rest(tmp_path, monkeypatch) -> None:
    # more than two swept variables: one grid per PAIR of them (in the yaml's order: the earlier down the rows), each
    # cell standing for the coords at its (row, column) -- one per combination of the OTHER swept variables' values --
    # and showing the best of them: the highest-mean coord's own cell (its mean ± spread over ITS trials, its killed
    # flag), which the title says. A variable with a single value (opt.wd) is pinned, not swept: no axis, and nothing
    # a maximum is taken over. An unaliased variable goes by its key
    dpath_phase = _campaign_phase(tmp_path)
    slf = "loss.logits.scalars.lr-factor"
    grid_values = [(lr, scale, factor) for lr in (2.0e-5, 2.0e-4) for scale in (1, 4) for factor in (100, 1000)]
    coords = {f"c{i}": {"lr.init": lr, "loss.logits.scalars.scale.init": scale, slf: factor, "opt.wd": 0.1}
              for i, (lr, scale, factor) in enumerate(grid_values)}
    #          c0    c1    c2    c3    c4    c5    c6 (two trials, below)  c7 (never launched)
    scores = [0.10, 0.20, 0.30, 0.25, 0.50, 0.45, None, None]
    for coord, score in zip(coords, scores):
        if score is not None:
            _complete_trial(dpath_phase, coord, score, killed=coord == "c4")
    _complete_trial(dpath_phase, "c6", 0.60, trial="1")
    _complete_trial(dpath_phase, "c6", 0.70, trial="2")
    _write_meta(dpath_phase, ["hp"], coords, ["cub"])

    drawn = _draw_hpo2d(monkeypatch, dpath_phase)

    stems = ["scores-hpo2d_LR_Scale0", f"scores-hpo2d_LR_{slf}", f"scores-hpo2d_Scale0_{slf}"]
    assert sorted(drawn) == sorted(f"{stem}{suffix}.png" for stem in stems for suffix in ("", "_joint", "_joint-macro", "_native-macro"))
    _, title, grid, winners, killed = drawn["scores-hpo2d_LR_Scale0.png"]
    assert title == f"Global mAP (Native; mean ± std; max over {slf})\nhp\nCUB"
    assert grid == [
        ["LR \\ Scale0", "1", "4"],
        ["2e-5", "20.00", "30.00"],          # c1 over c0, c2 over c3
        ["2e-4", "50.00", "65.00 ± 7.071"],   # c4 (killed) over c5; c6 alone (c7 has no trial), over its two trials
    ]
    assert winners == {(2, 2)} and killed == {(2, 1)}
    _, title, grid, winners, killed = drawn[f"scores-hpo2d_LR_{slf}.png"]
    assert title == "Global mAP (Native; mean ± std; max over Scale0)\nhp\nCUB"
    assert grid == [
        [f"LR \\ {slf}", "100", "1000"],
        ["2e-5", "30.00", "25.00"],          # c2 over c0, c3 over c1
        ["2e-4", "65.00 ± 7.071", "45.00"],   # c6 over c4 -- the killed c4 is not the coord shown; c5 alone
    ]
    assert winners == {(2, 1)} and killed == set()
    _, title, grid, _, killed = drawn[f"scores-hpo2d_Scale0_{slf}.png"]
    assert title == "Global mAP (Native; mean ± std; max over LR)\nhp\nCUB"
    assert grid == [
        [f"Scale0 \\ {slf}", "100", "1000"],
        ["1", "50.00", "45.00"],             # c4 over c0, c5 over c1
        ["4", "65.00 ± 7.071", "25.00"],      # c6 over c2; c3 alone
    ]
    assert killed == {(1, 1)}


def test_update_arm_metrics_hpo2d_tables_spell_by_the_campaigns_frozen_aliases(tmp_path, monkeypatch) -> None:
    # a grid's file name, corner cell, axis values and title go by the aliases the STUDY froze at its launch
    # (study_baseline_config.json's -- the tables its arm / coord names were built from), not by config/harness/aliases.yaml as
    # it reads now: an alias added, changed or dropped there while the campaign runs can't part the grids from the
    # coord dirs and the scores tables' rows. Here the study froze other aliases than the repo's (LR / Scale0,
    # 2e-5): a variable alias and a value alias of its own for lr.init, none for the two other variables
    slf = "loss.logits.scalars.lr-factor"
    dpath_phase = _campaign_phase(tmp_path, aliases={"param": {"lr.init": "Rate"}, "param-value": {"lr.init": {2.0e-5: "slow"}},
                                                     "universal-value": {True: "T", False: "F", None: "N"}})
    coords = {f"c{i}": {"lr.init": lr, "loss.logits.scalars.scale.init": scale, slf: factor}
              for i, (lr, scale, factor) in enumerate((lr, scale, factor) for lr in (2.0e-5, 2.0e-4) for scale in (1, 4) for factor in (100, 1000))}
    _complete_trial(dpath_phase, "c0", 0.40)
    _write_meta(dpath_phase, ["hp"], coords, ["cub"])

    drawn = _draw_hpo2d(monkeypatch, dpath_phase)

    assert {name for name in drawn if "_joint" not in name and "_native" not in name} == {
        "scores-hpo2d_Rate_loss.logits.scalars.scale.init.png", f"scores-hpo2d_Rate_{slf}.png", f"scores-hpo2d_loss.logits.scalars.scale.init_{slf}.png"}
    _, title, grid, _, _ = drawn["scores-hpo2d_Rate_loss.logits.scalars.scale.init.png"]
    assert title == f"Global mAP (Native; mean; max over {slf})\nhp\nCUB"
    assert grid == [
        ["Rate \\ loss.logits.scalars.scale.init", "1", "4"],
        ["slow", "40.00", "-"],
        ["2.0e-4", "-", "-"],  # no alias frozen for it: formatted like any unaliased value
    ]
    assert drawn[f"scores-hpo2d_loss.logits.scalars.scale.init_{slf}.png"][1] == "Global mAP (Native; mean; max over Rate)\nhp\nCUB"


def test_update_arm_metrics_hpo2d_tables_follow_the_plan(tmp_path, monkeypatch) -> None:
    # the grids are the PLAN's (phase_metadata.json's coords, rewritten whenever the runner applies an edit of the
    # study yaml), through the real renderer: none for fewer than two swept variables -- a one-variable sweep is
    # scores.png's Global column already, a pinned variable beside it changes nothing -- and none outside the screening
    # phase (the refine phase has one coord per arm). A variable given a second value mid-run gets its grids at the
    # next render, before any of its new coords has launched, and loses them again when the value is taken back out
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)
    slf = "loss.logits.scalars.lr-factor"

    def plan(lrs, scales, factors):
        return {f"LR--{lr}_Scale0--{scale}_{slf}--{factor}": {"lr.init": lr, "loss.logits.scalars.scale.init": scale, slf: factor}
                for lr in lrs for scale in scales for factor in factors}

    def hpo2d_pngs(phase, coords):
        dpath_phase = _campaign_phase(tmp_path, phase)
        _write_meta(dpath_phase, ["hp"], coords, ["cub"])
        monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
        report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
        dpath_stats = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "performance"
        assert (dpath_stats / "scores.png").exists()
        return sorted(fpath.relative_to(dpath_stats).as_posix() for fpath in dpath_stats.rglob("scores-hpo2d*.png"))

    def pngs(*pairs):
        return sorted(name for a, b in pairs
                      for name in (f"scores-hpo2d_{a}_{b}.png", *(f"secondary/scores-hpo2d_{a}_{b}_{regime}.png" for regime in ("joint", "joint-macro", "native-macro"))))

    coords = plan((1.0e-6, 1.0e-5), (1, 3), (1000,))
    for phase in ("screen", "refine"):
        _complete_trial(_campaign_phase(tmp_path, phase), next(iter(coords)), 0.50)
    assert hpo2d_pngs("refine", coords) == []
    assert hpo2d_pngs("screen", plan((1.0e-6,), (1,), (1000,))) == []  # nothing swept
    assert hpo2d_pngs("screen", plan((1.0e-6,), (1, 3), (1000,))) == []  # one swept variable, beside two pinned ones

    assert hpo2d_pngs("screen", coords) == pngs(("LR", "Scale0"))  # the factor is pinned
    assert hpo2d_pngs("screen", plan((1.0e-6, 1.0e-5), (1, 3), (100, 1000))) == pngs(("LR", "Scale0"), ("LR", slf), ("Scale0", slf))
    assert hpo2d_pngs("screen", coords) == pngs(("LR", "Scale0"))  # the value is taken back out: its grids go


def _write_scale_series(dpath_trial, scale, scale2=()) -> None:
    """Overwrite a completed trial's (_write_regime_metrics) data_trial.pkl with a two-batch `scale` series, its
    log-scale counterpart the same values negated so the two tables are told apart; the fixture's evals (base at
    0, final at the last batch) and chkpt (sel = best = 1) then read init off scale[0] and the rest off scale[1].
    `scale2` is loss2's term's own scale under separate logit scalars, empty (unrecorded) otherwise."""
    save_pickle({"epoch": {"n_examps_seen": [100, 200], "scale": list(scale), "logit_scale": [-v for v in scale],
                           "scale2": list(scale2), "logit_scale2": [-v for v in scale2],
                           **{f"{p}scale_req_{stat}": [] for p in ("", "log_") for stat in ("min", "mean", "max")},
                           "sim_grad_entropy_pair_actual": []},
                 "eval": {"n_examps_seen": [0, 200]}}, dpath_trial / "data_trial.pkl")


def test_trial_scales_read_the_batch_that_reached_each_checkpoint(tmp_path) -> None:
    # the series are stamped per batch before its step, so a checkpoint reads as the batch that reached it (its
    # eval's n_examps_seen is that batch's stamp): sel at checkpoint 1 (the batch stamped 100) reads that batch's
    # value; checkpoint 0, the base eval with no batch behind it, reads the first batch's (the parameter as
    # initialized); final the last recorded batch's. The second pair, unrecorded under shared logit scalars, reads
    # as no readings
    save_pickle({"epoch": {"n_examps_seen": [50, 100, 150, 200], "scale": [10.0, 11.0, 12.0, 13.0],
                           "logit_scale": [2.0, 2.1, 2.2, 2.3], "scale2": [], "logit_scale2": []},
                 "eval": {"n_examps_seen": [0, 100, 200]}}, tmp_path / "data_trial.pkl")
    (tmp_path / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 1, "best": 0}}))
    assert report._trial_scales(tmp_path) == {
        "scale": {"init": 10.0, "sel": 11.0, "best": 10.0, "final": 13.0},
        "logit_scale": {"init": 2.0, "sel": 2.1, "best": 2.0, "final": 2.3},
        "scale2": {}, "logit_scale2": {},
    }


def test_scale_tables_split_the_rows_by_the_scales_they_record(tmp_path, monkeypatch) -> None:
    # a scope mixing 1-loss and 2-loss rows renders both sets, each over its own rows: scale / logscale over the
    # rows recording the primary logit scale alone (coord a), scale1 / scale2 / logscale1 / logscale2 over those
    # recording loss2's term's own too (coord b: separate logit scalars, the scale2 series) -- pngs and workbook
    # sheets alike, the sheets between Acc and HW in that order; a scope with rows of one kind renders that set
    # alone (test_update_arm_metrics_writes_scale_tables: 1-loss only)
    for coord, scale, scale2 in (("a", [10.0, 12.0], ()), ("b", [10.0, 20.0], [30.0, 40.0])):
        dpath_selected = _dpath_coord(tmp_path, "cub", "hp", coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))
        _write_scale_series(dpath_selected.parent.parent, scale, scale2)
    _write_meta(tmp_path, ["hp"], ["a", "b"], ["cub"])

    tables = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: tables.append((fpath, title, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats())
    scale_tables = [(fpath.parent.name, title, grid) for fpath, title, grid in tables if fpath.name == "table.png"]
    assert [name for name, _, _ in scale_tables] == ["scale", "logscale", "scale1", "scale2", "logscale1", "logscale2"]
    assert [title for _, title, _ in scale_tables] == [f"{heading} (mean)\nhp\nCUB" for heading in (
        "Logit Scale α", "Logit Log-Scale log α", "Logit Scale α₁", "Logit Scale α₂", "Logit Log-Scale log α₁", "Logit Log-Scale log α₂")]
    assert scale_tables[0][2][1:] == [["a (1)", "10.00", "12.00", "12.00", "12.00"]]  # scale: a alone
    assert scale_tables[2][2][1:] == [["b (1)", "10.00", "20.00", "20.00", "20.00"]]  # scale1: b alone
    assert scale_tables[3][2][1:] == [["b (1)", "30.00", "40.00", "40.00", "40.00"]]  # scale2
    assert scale_tables[5][2][1:] == [["b (1)", "-30.00", "-40.00", "-40.00", "-40.00"]]  # logscale2

    report.update_phase_metrics(_EVAL_REGIMES, _stats())
    wb = load_workbook(_fpath_wb(tmp_path, "armcoords"))
    assert wb.sheetnames == ["mAP", "Acc", "scale", "logscale", "scale1", "scale2", "logscale1", "logscale2", "HW"]
    sgrid = [[c.value for c in row] for row in wb["scale"].iter_rows()]
    assert sgrid[3][:6] == ["Arm", "Coord", "Init", "Sel", "Best", "Final"]
    assert sgrid[4][:6] == ["hp", "a (1)", "10.00", "12.00", "12.00", "12.00"]
    assert sgrid[5][:6] == [None] * 6  # no b row: the spacer before the Mean table
    assert sgrid[6][0] == "Mean" and sgrid[8][:6] == ["hp", "a", "10.00", "12.00", "12.00", "12.00"]
    sgrid = [[c.value for c in row] for row in wb["scale2"].iter_rows()]
    assert sgrid[4][:6] == ["hp", "b (1)", "30.00", "40.00", "40.00", "40.00"]
    assert sgrid[5][:6] == [None] * 6
    assert sgrid[6][0] == "Mean" and sgrid[8][:6] == ["hp", "b", "30.00", "40.00", "40.00", "40.00"]


def test_update_arm_metrics_writes_scale_tables(tmp_path, monkeypatch) -> None:
    # arm_summary/{scale,logscale}/table.png: one figure apiece (not one per eval regime), over the score tables' rows,
    # each trial's scale / log-scale series read at its init / selected / best / final checkpoints (_trial_scales)
    # and aggregated across the coord's trials like the score cells -- a's trials at 12 and 14 -> 13.00 ± 1.414;
    # planned "b" has no trials, so no row -- with no winner bold and no heatmap whatever stats.yaml says, titled
    # heading / arm / dataset, one per line
    for trial, scale in (("1", [10.0, 12.0]), ("2", [10.0, 14.0])):
        dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "a") / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))
        _write_scale_series(dpath_selected.parent.parent, scale)
    _write_meta(tmp_path, ["hp"], ["a", "b"], ["cub"])

    tables = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: tables.append((fpath, title, grid, bold_high, heatmap)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    scale_tables = [t for t in tables if t[0].name == "table.png"]
    assert [fpath.parts[-3:] for fpath, *_ in scale_tables] == [("arm_summary", "scale", "table.png"), ("arm_summary", "logscale", "table.png")]
    fpath, title, grid, bold_high, heatmap = scale_tables[0]
    assert title == "Logit Scale α (mean ± std)\nhp\nCUB" and not bold_high and not heatmap
    assert grid == [["Coord", "Init", "Sel", "Best", "Final"],
                    ["a (2)", "10.00 ± 0.000", "13.00 ± 1.414", "13.00 ± 1.414", "13.00 ± 1.414"]]
    assert scale_tables[1][1] == "Logit Log-Scale log α (mean ± std)\nhp\nCUB"
    assert scale_tables[1][2][1] == ["a (2)", "-10.00 ± 0.000", "-13.00 ± 1.414", "-13.00 ± 1.414", "-13.00 ± 1.414"]
    assert next(t[1] for t in tables if t[0].name == "scores.png") == "mAP (Native; mean ± std)\nhp\nCUB"  # the score table's, alike


def test_update_dataset_metrics_writes_scale_tables(tmp_path, monkeypatch) -> None:
    # dataset_summary/{scale,logscale}/table.png over the score tables' rows -- each arm at native's best coord (b: 0.60
    # over a's 0.40) -- titled heading / dataset, one per line
    for coord, base, scale in (("a", 0.40, [10.0, 12.0]), ("b", 0.60, [10.0, 20.0])):
        dpath_selected = _dpath_coord(tmp_path, "cub", "hp", coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
        _write_scale_series(dpath_selected.parent.parent, scale)
    _write_meta(tmp_path, ["hp"], ["a", "b"], ["cub"])

    tables = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: tables.append((fpath, title, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)

    report.update_dataset_metrics("cub", _EVAL_REGIMES, _stats())
    scale_tables = [(fpath, title, grid) for fpath, title, grid in tables if fpath.parent.name == "scale"]
    assert [fpath for fpath, _, _ in scale_tables] == [tmp_path / "_dataset" / "cub" / "dataset_summary" / "scale" / "table.png"]
    assert scale_tables[0][1] == "Logit Scale α (mean)\nCUB"
    assert scale_tables[0][2] == [["Arm", "Coord", "Init", "Sel", "Best", "Final"],
                                  ["hp", "b (1)", "10.00", "20.00", "20.00", "20.00"]]


def _write_complete_trial(dpath_phase, dataset, arm, coord, trial, base) -> None:
    """A completed trial of (arm, coord) on `dataset` as trial `trial`: its per-checkpoint evals (peaking at `base`,
    so it reads as complete), its selected- and own-best-checkpoint metrics, and the learning_curves/ dir the best_coord/
    mirror copies -- each png's bytes naming the trial it came from -- under the coord's overrides.json (an unswept
    coord's: no hpo2d table)."""
    dpath_trial = _dpath_coord(dpath_phase, dataset, arm, coord) / "_trial" / str(trial)
    _write_coord_overrides(dpath_phase, dataset, arm, coord, {})
    _write_trial_evals(dpath_trial, ((0.10, 0.10), (base, base)))
    _write_regime_metrics(dpath_trial / "eval" / "sel", _scores_regime(_comp(base)))
    _write_regime_metrics(dpath_trial / "eval" / "best", _scores_regime(_comp(base)))
    dpath_curves = dpath_trial / "learning_curves"
    dpath_curves.mkdir(parents=True)
    (dpath_curves / "optim.png").write_text(f"{arm}/{coord}/{trial} optim")
    (dpath_curves / "scores.png").write_text(f"{arm}/{coord}/{trial} scores")


def test_update_arm_metrics_mirrors_the_best_coords_learning_curves(tmp_path, monkeypatch) -> None:
    # a complete arm gets arm_summary/best_coord/TRIAL_IDX/{learning_curves,eval/{best,sel}}/, a copy of its BEST coord's per-trial
    # learning curves and selected evals -- highest across-trial mean Native Global mAP, b's 0.60/0.70 over a's 0.40/0.50 --
    # one dir per trial, whole (scores.png, viz/ stills included), with the losing coord's curves nowhere in it; built beside the mirror and renamed in, so a stray tmp dir (a rebuild killed mid-copy) is cleared
    dpath_phase = tmp_path / "screen"
    for coord, bases in (("a", (0.40, 0.50)), ("b", (0.60, 0.70))):
        for trial, base in zip((1, 2), bases):
            _write_complete_trial(dpath_phase, "cub", "hp", coord, trial, base)
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"], seeds=[42, 43])
    dpath_trial = _dpath_coord(dpath_phase, "cub", "hp", "b") / "_trial" / "2"
    fpath = dpath_trial / "eval" / "sel" / "viz" / "6panel" / "joint.png"
    fpath.parent.mkdir(parents=True)
    fpath.write_text("hp/b/2 6panel/joint.png")
    dpath_stray = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord.tmp" / "9"
    dpath_stray.mkdir(parents=True)

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats())

    dpath_best = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord"
    assert sorted(p.name for p in dpath_best.iterdir()) == ["1", "2"]
    assert (dpath_best / "1" / "learning_curves" / "optim.png").read_text() == "hp/b/1 optim"
    assert (dpath_best / "2" / "learning_curves" / "optim.png").read_text() == "hp/b/2 optim"
    assert (dpath_best / "2" / "learning_curves" / "scores.png").read_text() == "hp/b/2 scores"
    for name in ("best", "sel"):
        assert ((dpath_best / "2" / "eval" / name / "scores.json").read_text()
                == (dpath_trial / "eval" / name / "scores.json").read_text())
    assert (dpath_best / "2" / "eval" / "sel" / "viz" / "6panel" / "joint.png").read_text() == "hp/b/2 6panel/joint.png"
    assert not dpath_stray.parent.exists()


def test_best_coord_curves_wait_for_every_planned_trial(tmp_path, monkeypatch) -> None:
    # the dir stands for a FINISHED arm -- every planned coord x trial: with b's trial 2 missing, nothing is
    # written, every other trial being in notwithstanding
    dpath_phase = tmp_path / "screen"
    for coord in ("a", "b"):
        for trial in (1, 2):
            if (coord, trial) != ("b", 2):
                _write_complete_trial(dpath_phase, "cub", "hp", coord, trial, 0.50)
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"], seeds=[42, 43])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    dpath_best = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord"

    assert not report.arm_complete("cub", "hp")
    report.update_best_coord("cub", "hp")
    assert not dpath_best.exists()

    _write_complete_trial(dpath_phase, "cub", "hp", "b", 2, 0.50)  # the arm's last trial lands
    report.update_best_coord("cub", "hp")
    assert sorted(p.name for p in dpath_best.iterdir()) == ["1", "2"]


def test_best_coord_curves_are_dropped_when_the_arm_grows(tmp_path, monkeypatch) -> None:
    # a coord added to the arm (a value added to an hpo-coords variable's list) leaves it short of its plan again: the
    # mirror the earlier completion wrote is deleted, and written afresh against the NEW coord set once the
    # arm completes over it -- c wins there, so its curves replace b's
    dpath_phase = tmp_path / "screen"
    for coord, base in (("a", 0.40), ("b", 0.60)):
        _write_complete_trial(dpath_phase, "cub", "hp", coord, 1, base)
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    dpath_best = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord"

    report.update_best_coord("cub", "hp")
    assert (dpath_best / "1" / "learning_curves" / "optim.png").read_text() == "hp/b/1 optim"

    _write_meta(dpath_phase, ["hp"], ["a", "b", "c"], ["cub"])  # "c" added, no trials of it yet
    report.update_best_coord("cub", "hp")
    assert not dpath_best.exists()

    _write_complete_trial(dpath_phase, "cub", "hp", "c", 1, 0.90)
    report.update_best_coord("cub", "hp")
    assert (dpath_best / "1" / "learning_curves" / "optim.png").read_text() == "hp/c/1 optim"


def test_best_coord_curves_in_refine_mirror_the_pick(tmp_path, monkeypatch) -> None:
    # refine: the arm has just its screening pick (c1), whose curves are mirrored
    dpath_phase = tmp_path / "refine"
    _write_complete_trial(dpath_phase, "cub", "hp", "c1", 1, 0.60)
    _write_meta(dpath_phase, ["hp"], ["c1"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_best_coord("cub", "hp")

    dpath_best = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord"
    assert (dpath_best / "1" / "learning_curves" / "optim.png").read_text() == "hp/c1/1 optim"


def test_best_coord_curves_skip_trainval(tmp_path, monkeypatch) -> None:
    # the trainval phase runs no evals to rank coords by: no mirror, keyed off the phase dir's name
    dpath_phase = tmp_path / "trainval"
    _write_complete_trial(dpath_phase, "cub", "hp", "c0", 1, 0.50)
    _write_meta(dpath_phase, ["hp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_best_coord("cub", "hp")

    assert not (dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord").exists()


def _write_strip_trial(dpath_phase, dataset, arm, coord, trial, scale, n_epochs=2, examps_per_epoch=100,
                       reqs=True, entropy=None, score=0.50) -> None:
    """A completed trial carrying what the strip figures read: its evals (so it reads as complete) and its
    selected-checkpoint native score file with `score` as its Global mAP (the captions' score, the best
    coord's pick), the
    examps_per_epoch the epoch axis is rebuilt from (coord_metadata.json's horizon), and a data_trial.pkl whose `scale` series is given, its logscale counterpart the same
    values negated so the two figures are told apart. reqs=False leaves the target-implied bound trio
    empty, as a BCE-family loss does. `entropy` is the pair-level (actual) similarity-gradient entropy
    series, left unrecorded (empty) when not given, as a trial without sim-grad-sums leaves it."""
    dpath_coord = _dpath_coord(dpath_phase, dataset, arm, coord)
    dpath_trial = dpath_coord / "_trial" / str(trial)
    _write_trial_evals(dpath_trial, ((0.10, 0.10), (0.20, 0.20)))
    _scores_file(dpath_trial / "eval" / "sel", "native").write_text(json.dumps(_scores_regime(_comp(score))))
    fpath_meta = dpath_trial / "trial_metadata.json"  # n_chkpts/killed/chkpt as _write_trial_evals recorded them
    fpath_meta.write_text(json.dumps({**json.loads(fpath_meta.read_text()),
                                      "progress": {"epoch": n_epochs, "n_epochs": n_epochs, "n_examps_seen": n_epochs * examps_per_epoch}}))
    (dpath_coord / "coord_metadata.json").write_text(json.dumps(
        {"n_crashes": {}, "horizon": {"examps_per_epoch": examps_per_epoch}}))
    n = len(scale)
    req = {stat: [float(i) + off for i in range(n)] if reqs else [] for stat, off in (("min", 0.0), ("mean", 1.0), ("max", 2.0))}
    save_pickle({"epoch": {
        "n_examps_seen": [(i + 1) * n_epochs * examps_per_epoch / n for i in range(n)],
        "scale": list(scale),
        "logit_scale": [-v for v in scale],
        **{f"scale_req_{stat}": vals for stat, vals in req.items()},
        **{f"log_scale_req_{stat}": vals for stat, vals in req.items()},
        "sim_grad_entropy_pair_actual": list(entropy) if entropy is not None else [],
    }}, dpath_trial / "data_trial.pkl")


def test_update_scale_convergence_writes_per_trial_and_agg_figures(tmp_path, monkeypatch) -> None:
    # an arm sweeping lr.init x loss.logits.scalars.scale.init gets its logit-scale convergence plots: one figure per trial
    # plus the agg one, in both parameterizations of the logit scale, under arm_summary/{scale,logscale}/
    dpath_phase = tmp_path / "screen"
    for coord, lr, init in (("lo_s1", 1.0e-5, 1), ("hi_s1", 1.0e-4, 1), ("lo_s4", 1.0e-5, 4)):
        _write_coord_overrides(dpath_phase, "cub", "hp", coord, {"lr.init": lr, "loss.logits.scalars.scale.init": init})
        for trial in (1, 2):
            _write_strip_trial(dpath_phase, "cub", "hp", coord, trial, [init + float(i) for i in range(4)])
    _write_meta(dpath_phase, ["hp"], ["lo_s1", "hi_s1", "lo_s4"], ["cub"], seeds=[42, 43])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_scale_convergence("cub", "hp", _stats())

    dpath_arm = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary"
    for name in ("scale", "logscale"):
        assert (dpath_arm / name / "agg" / "convergence.png").exists()
        assert (dpath_arm / name / "trials" / "1" / "convergence.png").exists()
        assert (dpath_arm / name / "trials" / "2" / "convergence.png").exists()


def test_update_scale_convergence_curves_and_gate(tmp_path, monkeypatch) -> None:
    # a trial's figure draws that trial per coord on the epoch axis, unbanded; the agg one the mean over the
    # coord's trials with a spread band (flat for a lone trial); a coord with no completed trial at a trial number
    # is left out of that trial's figure; the lines keep study coord order and each one's colour key is its
    # coord's lr.init. An arm whose coords don't declare both lr.init and loss.logits.scalars.scale.init (mp: lr.init
    # alone) gets no figure at all
    dpath_phase = tmp_path / "screen"
    for coord, lr in (("a", 1.0e-5), ("b", 1.0e-4)):
        _write_coord_overrides(dpath_phase, "cub", "hp", coord, {"lr.init": lr, "loss.logits.scalars.scale.init": 10})
        _write_coord_overrides(dpath_phase, "cub", "mp", coord, {"lr.init": lr})
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 1, [10.0, 20.0])
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 2, [30.0, 40.0])
    _write_strip_trial(dpath_phase, "cub", "hp", "b", 1, [1.0, 2.0])  # b never ran trial 2
    _write_strip_trial(dpath_phase, "cub", "mp", "a", 1, [1.0, 2.0])
    _write_meta(dpath_phase, ["hp", "mp"], ["a", "b"], ["cub"], seeds=[42, 43])

    calls = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_plot_scale_convergence",
                        lambda curves, lrs, label, title, spread_type, fpath, dpi: calls.append((fpath, curves, lrs, title)))

    report.update_scale_convergence("cub", "hp", _stats())

    dpath_arm = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary"
    figures = {fpath.relative_to(dpath_arm).parent.as_posix(): (curves, lrs, title) for fpath, curves, lrs, title in calls}
    assert sorted(figures) == ["logscale/agg", "logscale/trials/1", "logscale/trials/2",
                               "scale/agg", "scale/trials/1", "scale/trials/2"]
    curves, lrs, title = figures["scale/trials/1"]
    assert lrs == {"a": 1.0e-5, "b": 1.0e-4}
    assert title == "Logit Scale α (trial 1)\nhp\nCUB"
    assert [coord for coord, *_ in curves] == ["a", "b"]
    coord, x, vals, spread = curves[0]
    assert x == pytest.approx([0.0, 1.0]) and vals == pytest.approx([10.0, 20.0]) and spread is None
    assert [coord for coord, *_ in figures["scale/trials/2"][0]] == ["a"]
    curves, _, title = figures["scale/agg"]
    assert title == "Logit Scale α\nhp\nCUB"
    coord, x, vals, spread = curves[0]
    assert vals == pytest.approx([20.0, 30.0]) and spread == pytest.approx([np.std([10.0, 30.0], ddof=1)] * 2)
    coord, x, vals, spread = curves[1]
    assert vals == pytest.approx([1.0, 2.0]) and spread == pytest.approx([0.0, 0.0])
    assert figures["logscale/trials/1"][0][0][2] == pytest.approx([-10.0, -20.0])
    assert figures["logscale/agg"][2] == "Logit Log-Scale log α\nhp\nCUB"

    calls.clear()
    report.update_scale_convergence("cub", "mp", _stats())
    assert calls == []


def test_update_coord_strips_writes_per_seed_and_agg_figures(tmp_path, monkeypatch) -> None:
    # the arm's strips: one figure per trial plus the agg one, each in both parameterizations of the logit
    # scale (scale, logscale) and for the pair-level (actual) similarity-gradient entropy, under
    # arm_summary/coord_strips/
    dpath_phase = tmp_path / "screen"
    for coord in ("a", "b"):
        for trial in (1, 2):
            _write_strip_trial(dpath_phase, "cub", "hp", coord, trial, [10.0, 11.0, 12.0, 13.0], entropy=[0.9, 0.8, 0.7, 0.6])
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"], seeds=[42, 43])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_coord_strips("cub", "hp", _stats())

    dpath_strips = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "coord_strips"
    for name in ("scale", "logscale", "sim_grad_ent"):
        assert (dpath_strips / "agg" / f"{name}.png").exists()
        assert (dpath_strips / "trials" / "1" / f"{name}.png").exists()
        assert (dpath_strips / "trials" / "2" / f"{name}.png").exists()


def test_update_coord_strips_pair_entropy_only_where_recorded(tmp_path, monkeypatch) -> None:
    # the pair-entropy figures hold the coords whose trials record the series (an InfoNCE trial with
    # sim-grad-sums on): one that doesn't drops out of them -- not of the scale figures -- with no bound trio on
    # any strip, the agg one meaned and banded like the scale's. An arm with no coord recording it gets no
    # such figure, its scale figures unaffected. Each figure is titled by its heading -- '(trial n)' on a trial's --
    # over the arm and dataset lines
    dpath_phase = tmp_path / "screen"
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 1, [10.0, 20.0], entropy=[0.2, 0.4])
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 2, [30.0, 40.0], entropy=[0.6, 0.8])
    _write_strip_trial(dpath_phase, "cub", "hp", "b", 1, [1.0, 2.0])  # a BCE coord, say: no entropy series
    _write_strip_trial(dpath_phase, "cub", "mp", "a", 1, [1.0, 2.0])
    _write_meta(dpath_phase, ["hp", "mp"], ["a", "b"], ["cub"], seeds=[42, 43])

    calls = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_render_strips", lambda strips, fpath, best, label, sym, color, unit, plot_title, *args:
                        calls.append((fpath, strips, plot_title)))

    report.update_coord_strips("cub", "hp", _stats())

    figures = {(fpath.parent.name, fpath.stem): strips for fpath, strips, _ in calls}
    titles = {(fpath.parent.name, fpath.stem): plot_title for fpath, _, plot_title in calls}
    assert titles[("1", "scale")] == "Logit Scale α (trial 1)\nhp\nCUB"
    assert titles[("agg", "logscale")] == "Logit Log-Scale log α\nhp\nCUB"
    assert titles[("agg", "sim_grad_ent")] == "Similarity-Gradient Entropy (pair, actual)\nhp\nCUB"
    assert [coord for coord, *_ in figures[("1", "scale")]] == ["a", "b"]
    assert [coord for coord, *_ in figures[("1", "sim_grad_ent")]] == ["a"]
    assert [coord for coord, *_ in figures[("agg", "sim_grad_ent")]] == ["a"]
    _, _, x, (vals, spread), reqs = figures[("1", "sim_grad_ent")][0]
    assert x == pytest.approx([0.0, 1.0]) and vals == pytest.approx([0.2, 0.4]) and spread is None and reqs == {}
    _, _, _, (vals, spread), reqs = figures[("agg", "sim_grad_ent")][0]
    assert vals == pytest.approx([0.4, 0.6]) and spread == pytest.approx([np.std([0.2, 0.6], ddof=1)] * 2) and reqs == {}

    calls.clear()
    report.update_coord_strips("cub", "mp", _stats())
    assert sorted(fpath.stem for fpath, *_ in calls) == ["logscale", "logscale", "scale", "scale"]


def test_update_coord_strips_leave_out_a_trial_still_to_aggregate(tmp_path, monkeypatch) -> None:
    # two coords of an arm finishing side by side (a job chain's workers): b's trial has its final eval in, but its
    # own aggregation -- which selects it and writes its eval/sel/ -- is still to come. a's aggregation draws a
    # alone (read as complete off its evals, b would be asked for a score it doesn't have yet)
    dpath_phase = tmp_path / "screen"
    for coord in ("a", "b"):
        _write_strip_trial(dpath_phase, "cub", "hp", coord, 1, [10.0, 20.0])
    dpath_b = _dpath_coord(dpath_phase, "cub", "hp", "b") / "_trial" / "1"
    shutil.rmtree(dpath_b / "eval" / "sel")
    fpath_meta = dpath_b / "trial_metadata.json"
    fpath_meta.write_text(json.dumps({**json.loads(fpath_meta.read_text()), "chkpt": {"sel": None, "best": None}}))
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"])

    calls = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_render_strips", lambda strips, fpath, best, *args: calls.append((fpath, strips, best)))

    report.update_coord_strips("cub", "hp", _stats())

    assert calls and all([coord for coord, *_ in strips] == ["a"] and best == "a" for _, strips, best in calls)


def test_update_coord_strips_rows_and_aggregation(tmp_path, monkeypatch) -> None:
    # a trial's figure draws that trial per coord, unbanded, over its bound trio, on an epoch axis rebuilt
    # from the recorded example volume / n_epochs; the agg one draws the mean over the coord's trials with a
    # spread band on the scale line and no bound trio at all. A coord with no completed trial at a trial
    # number is left out of that trial's figure; the strips keep study coord order. Each strip's caption
    # score is its Native Global mAP as the scores table prints it: the trial's own on a trial's
    # figure, the mean ± spread over the coord's trials on the agg one. The bold coord is the agg figure's
    # best by that mean and a trial figure's best in that trial -- not necessarily the same coord
    dpath_phase = tmp_path / "screen"
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 1, [10.0, 20.0], score=0.50)
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 2, [30.0, 40.0], score=0.90)
    _write_strip_trial(dpath_phase, "cub", "hp", "b", 1, [1.0, 2.0], score=0.65)  # b never ran trial 2
    _write_meta(dpath_phase, ["hp"], ["a", "b"], ["cub"], seeds=[42, 43])

    calls = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_render_strips", lambda strips, fpath, best, *args: calls.append((fpath, strips, best)))

    report.update_coord_strips("cub", "hp", _stats())

    figures = {(fpath.parent.name, fpath.stem): strips for fpath, strips, _ in calls}
    bests = {(fpath.parent.name, fpath.stem): best for fpath, _, best in calls}
    assert (bests[("1", "scale")], bests[("2", "scale")], bests[("agg", "scale")]) == ("b", "a", "a")  # 65 > 50; a alone; 70 > 65
    assert (bests[("1", "logscale")], bests[("agg", "logscale")]) == ("b", "a")
    assert [coord for coord, *_ in figures[("1", "scale")]] == ["a", "b"]
    assert [coord for coord, *_ in figures[("2", "scale")]] == ["a"]
    assert [score for _, score, *_ in figures[("1", "scale")]] == ["50.00", "65.00"]
    assert [score for _, score, *_ in figures[("2", "scale")]] == ["90.00"]
    assert [score for _, score, *_ in figures[("agg", "scale")]] == [f"70.00 ± {np.std([50.0, 90.0], ddof=1):.2f}", "65.00"]
    _, _, x, (vals, spread), reqs = figures[("1", "scale")][0]
    assert x == pytest.approx([0.0, 1.0])  # epochs: n_examps_seen / examps_per_epoch, anchored at 0
    assert vals == pytest.approx([10.0, 20.0]) and spread is None
    assert {stat: list(v) for stat, v in reqs.items()} == {"min": [0.0, 1.0], "mean": [1.0, 2.0], "max": [2.0, 3.0]}
    _, _, _, (vals, spread), reqs = figures[("agg", "scale")][0]
    assert vals == pytest.approx([20.0, 30.0])  # a's two trials, meaned
    assert spread == pytest.approx([np.std([10.0, 30.0], ddof=1)] * 2)
    assert reqs == {}  # the bound trio is the per-trial figures' alone
    # the logscale figure reads the log-scale series (negated here), not the scale one
    _, _, _, (vals, _), _ = figures[("agg", "logscale")][0]
    assert vals == pytest.approx([-20.0, -30.0])


def test_update_coord_strips_keep_frozen_and_boundless_coords(tmp_path, monkeypatch) -> None:
    # a coord with a frozen logit scale keeps its strip -- the series is recorded frozen or not, a flat line
    # there -- as does one whose loss records no target-implied bounds (BCE family), with no bound lines on
    # it (the four figures are the scale pair's: no coord records the pair entropy). An arm with no
    # completed trial at all gets no figure.
    dpath_phase = tmp_path / "screen"
    _write_strip_trial(dpath_phase, "cub", "hp", "a", 1, [14.0, 14.0], reqs=False)  # frozen
    _write_strip_trial(dpath_phase, "cub", "hp", "b", 1, [1.0, 2.0], reqs=False)
    _write_meta(dpath_phase, ["hp", "mp"], ["a", "b"], ["cub"], seeds=[42])

    calls = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    monkeypatch.setattr(report, "_render_strips", lambda strips, fpath, *args: calls.append((fpath, strips)))

    report.update_coord_strips("cub", "hp", _stats())

    assert [[coord for coord, *_ in strips] for _, strips in calls] == [["a", "b"]] * 4
    assert all(reqs == {} for _, strips in calls for *_, reqs in strips)
    _, _, _, (vals, _), _ = calls[0][1][0]
    assert vals == pytest.approx([14.0, 14.0])

    calls.clear()
    report.update_coord_strips("cub", "mp", _stats())  # planned, nothing run
    assert calls == []


def test_render_strips_tick_a_flat_strip_at_its_value(tmp_path, monkeypatch) -> None:
    # the strip figures draw the trial figures' scale panel, y axis included (_pin_flat_yaxis): a frozen scale
    # with no bound beside it gets its value as the one tick; one read against a bound trio autoscales over
    # both, as a learnable scale does
    seen = {}

    def finish(fig, axes, *args, **kwargs):
        seen["yticks"] = [[t.get_text() for t in ax.get_yticklabels()] for ax in axes]
        seen["ylims"] = [ax.get_ylim() for ax in axes]
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    x, flat = np.array([0.0, 1.0, 2.0]), (np.full(3, 14.2857), None)
    reqs = {stat: np.array([3.0, 4.0, 5.0]) + off for stat, off in (("min", 0.0), ("mean", 1.0), ("max", 2.0))}
    strips = [("frozen", "50.00", x, flat, {}), ("frozen_bounded", "50.00", x, flat, reqs),
              ("learnable", "50.00", x, (np.array([1.0, 2.0, 3.0]), None), {})]

    report._render_strips(strips, tmp_path / "x.png", "frozen", r"$\alpha$", r"\alpha", "tab:purple", False, "t", "std",
                          12, 8, 8, 1, 10, 1.8, 0.8, 150)

    assert seen["yticks"][0] == ["14.29"]
    lo, hi = seen["ylims"][0]
    assert lo < 14.2857 < hi and (lo + hi) / 2 == pytest.approx(14.2857)  # the line centred on its tick
    for idx, lowest in ((1, 3.0), (2, 1.0)):  # autoscaled: several ticks, over everything the strip draws
        assert len(seen["yticks"][idx]) > 1
        assert seen["ylims"][idx][0] <= lowest
    assert seen["ylims"][1][1] >= 14.2857


def test_render_strips_wrap_a_long_coord_name_in_its_caption(tmp_path, monkeypatch) -> None:
    # a strip's caption names its coord over the score. A name wider than the caption's share of the figure's width
    # wraps at its '_' separators (each kept at the end of the line it closes), so the captions leave the strips
    # their room; a name that fits is drawn as it is
    seen = {}

    def finish(fig, axes, *args, **kwargs):
        seen["captions"] = [ax.yaxis.label.get_text() for ax in axes]
        seen["widths"] = [ax.yaxis.label.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width for ax in axes]
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    monkeypatch.setattr(report, "_STRIP_CAPTION_W", 0.2)
    coord_long = "_".join(f"Var{idx}--{idx}e-5" for idx in range(20))
    x, series = np.array([0.0, 1.0, 2.0]), (np.array([1.0, 2.0, 3.0]), None)
    strips = [(coord_long, "50.00", x, series, {}), ("LR--6e-5", "40.00", x, series, {})]

    report._render_strips(strips, tmp_path / "x.png", coord_long, r"$\alpha$", r"\alpha", "tab:purple", False, "t", "std",
                          12, 8, 8, 1, 10, 1.8, 0.8, 150)

    caption_long, caption_short = seen["captions"]
    assert caption_short == "LR--6e-5\n(40.00)"
    *lines, score = caption_long.split("\n")
    assert score == "(50.00)" and len(lines) > 1 and "".join(lines) == coord_long
    assert all(line.endswith("_") for line in lines[:-1])
    assert all(width <= 0.2 for width in seen["widths"])


def test_render_strips_pin_a_unit_strip(tmp_path, monkeypatch) -> None:
    # a unit series (the pair entropy) draws as the trial figure's panel does: in its colour, pinned to [0, 1]
    # with the limits padded past the ends and ticked at 0 / 0.5 / 1, a flat strip included (no one-tick
    # pinning), the spread band in the same colour; the legend names the series as _STRIP_FIGURES labels it
    seen = {}

    def finish(fig, axes, *args, **kwargs):
        seen["yticks"] = [[t.get_text() for t in ax.get_yticklabels()] for ax in axes]
        seen["ylims"] = [ax.get_ylim() for ax in axes]
        seen["colors"] = [ax.get_lines()[0].get_color() for ax in axes]
        seen["legend"] = [t.get_text() for t in axes[0].get_legend().get_texts()]
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    x = np.array([0.0, 1.0, 2.0])
    strips = [("flat", "50.00", x, (np.full(3, 0.5), None), {}),
              ("banded", "50.00", x, (np.array([0.2, 0.5, 0.9]), np.full(3, 0.1)), {})]

    report._render_strips(strips, tmp_path / "x.png", "flat", r"$\tilde{H}_{S,\text{pair}}$ (actual)", None, "red", True,
                          "t", "std", 12, 8, 8, 1, 10, 1.8, 0.8, 150)

    assert seen["ylims"] == [(-0.05, 1.05)] * 2 and seen["yticks"] == [["0.0", "0.5", "1.0"]] * 2
    assert seen["colors"] == ["red", "red"]
    assert seen["legend"] == [r"$\tilde{H}_{S,\text{pair}}$ (actual)", "± STD"]


def test_render_strips_caption_names_score_and_bolds_the_best(tmp_path, monkeypatch) -> None:
    # each strip's caption is its coord's name over its score in parentheses, the lines left-aligned, in bold
    # for the arm's best coord alone; the captions alternate left / right down the figure, each centred on its
    # strip whichever side it takes
    seen = {}

    def finish(fig, axes, *args, **kwargs):
        seen["captions"] = [ax.yaxis.label for ax in axes]
        seen["text"] = [label.get_text() for label in seen["captions"]]
        seen["weight"] = [label.get_fontweight() for label in seen["captions"]]
        seen["align"] = [(label.get_ha(), label.get_va(), label._get_multialignment()) for label in seen["captions"]]
        seen["side"] = [ax.yaxis.get_label_position() for ax in axes]
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    x = np.array([0.0, 1.0, 2.0])
    strips = [(coord, score, x, (np.array([1.0, 2.0, 3.0]), None), {})
              for coord, score in (("a", "50.00"), ("b", "60.00 ± 1.000"), ("c", "55.00"))]

    report._render_strips(strips, tmp_path / "x.png", "b", r"$\alpha$", r"\alpha", "tab:purple", False, "t", "std",
                          12, 8, 8, 1, 10, 1.8, 0.8, 150)

    assert seen["text"] == ["a\n(50.00)", "b\n(60.00 ± 1.000)", "c\n(55.00)"]
    assert seen["weight"] == ["normal", "bold", "normal"]
    assert seen["align"] == [("left", "center", "left")] * 3
    assert seen["side"] == ["left", "right", "left"]


def test_strip_blocks_group_by_the_coords_top_level_dimension() -> None:
    # a coord's name joins its variables' pairs with '_' and the study crosses the first-listed variable slowest, so
    # the component before the first '_' is the coarsest sweep the names carry: one block per LR here
    strips = [(coord,) for coord in ("LR--1e-5_Scale0--100", "LR--1e-5_Scale0--10", "LR--2e-5_Scale0--100")]

    assert report._strip_blocks(strips, ["ax0", "ax1", "ax2"]) == [["ax0", "ax1"], ["ax2"]]
    # one variable (no '_' level) would box every strip on its own -- no boxes at all instead
    assert report._strip_blocks([("c0",), ("c1",)], ["ax0", "ax1"]) == []


def test_finish_curves_boxes_blocks_when_asked(tmp_path) -> None:
    # box_blocks closes the block's sides too: the double width runs down every panel of it, boxing the
    # run rather than just ruling it off (the strip figures' coord groups)
    fig, axs = plt.subplots(4, 1)
    axes = list(axs)

    report._finish_curves(fig, axes, [], {}, "t", tmp_path / "boxed.png", 8, 1, 150, axes_blocks=[axes[1:3]],
                          box_blocks=True)

    widths = {ax: {side: spine.get_linewidth() for side, spine in ax.spines.items()} for ax in axes}
    assert widths[axes[1]] == {"left": 2, "right": 2, "top": 2, "bottom": 1}
    assert widths[axes[2]] == {"left": 2, "right": 2, "top": 1, "bottom": 2}
    assert set(widths[axes[0]].values()) == {1} and set(widths[axes[3]].values()) == {1}


def test_finish_curves_rules_off_panel_blocks(tmp_path) -> None:
    # a block (plot_scale_curves' dL/dscale aggs) is ruled at twice the panel border's width on the two
    # horizontals bounding it -- the top of its first panel, the bottom of its last -- and nowhere else:
    # its sides, the edges shared between its panels, and every panel outside it keep the panel width
    fig, axs = plt.subplots(5, 1)
    axes = list(axs)

    report._finish_curves(fig, axes, [], {}, "t", tmp_path / "blocks.png", 8, 1, 150, axes_blocks=[axes[1:4]])

    widths = {ax: {side: spine.get_linewidth() for side, spine in ax.spines.items()} for ax in axes}
    assert set(widths[axes[0]].values()) == {1}  # panels outside a block are untouched
    assert set(widths[axes[4]].values()) == {1}
    assert widths[axes[1]] == {"left": 1, "right": 1, "top": 2, "bottom": 1}
    assert widths[axes[2]] == {"left": 1, "right": 1, "top": 1, "bottom": 1}
    assert widths[axes[3]] == {"left": 1, "right": 1, "top": 1, "bottom": 2}


def test_plot_convergence_draws_a_base_selection(tmp_path, monkeypatch) -> None:
    # with the base eval a candidate the curves start at epoch 0 on a symlog axis whose linear stretch holds it,
    # so a selection there (row a) is drawable; the log stretch starts at the first checkpoint's epoch. The axis
    # ticks the whole epochs alone: 0 and 1, not the half-epoch checkpoint between them
    epochs = np.array([0.0, 0.5, 1.0])
    curves = [(("a",), epochs, np.array([0.6, 0.4, 0.5]), 0), (("b",), epochs, np.array([0.2, 0.3, 0.1]), 1)]
    figs = []
    monkeypatch.setattr(report.plt, "close", figs.append)
    report._plot_convergence(curves, 0, "mAP", "with base", tmp_path / "with_base.png", 150)
    report._plot_convergence(curves, 1, "mAP", "second row", tmp_path / "without_base.png", 150)
    assert (tmp_path / "with_base.png").exists()
    assert (tmp_path / "without_base.png").exists()
    assert [list(fig.axes[0].get_xticks()) for fig in figs] == [[0.0, 1.0]] * 2


def test_plot_convergence_wraps_a_long_row_name_in_its_legend(tmp_path, monkeypatch) -> None:
    # the legend names the winning row. A name wider than the legend's share of the axes' width wraps at its '_'
    # separators (each kept at the end of the line it closes), so the box stays inside the axes; a name that fits
    # is drawn as it is
    coord_long = "_".join(f"Var{idx}--{idx}e-5" for idx in range(20))
    epochs = np.array([0.0, 0.5, 1.0])
    figs = []
    monkeypatch.setattr(report.plt, "close", figs.append)
    monkeypatch.setattr(report, "_CONVERGENCE_LEGEND_W", 0.4)
    for row in (("arm", coord_long), ("arm", "LR--6e-5")):
        curves = [(row, epochs, np.array([0.6, 0.4, 0.5]), 0), (("arm", "other"), epochs, np.array([0.2, 0.3, 0.1]), 1)]
        report._plot_convergence(curves, 0, "mAP", "title", tmp_path / "convergence.png", 150)

    (ax_long, legend_long), (_, legend_short) = [(fig.axes[0], fig.axes[0].get_legend()) for fig in figs]
    entry_long, entry_short = [legend.get_texts()[1] for legend in (legend_long, legend_short)]
    assert entry_short.get_text() == "arm/LR--6e-5"
    lines = entry_long.get_text().split("\n")
    assert len(lines) > 1 and "".join(lines) == f"arm/{coord_long}"
    assert all(line.endswith("_") for line in lines[:-1])
    renderer = ax_long.figure.canvas.get_renderer()
    box, box_ax = legend_long.get_window_extent(renderer), ax_long.get_window_extent(renderer)
    assert entry_long.get_window_extent(renderer).width <= 0.4 * box_ax.width
    assert box_ax.x0 <= box.x0 and box.x1 <= box_ax.x1


def test_epoch_ticks_whole_epoch_checkpoints_thinned() -> None:
    # the ticks are the checkpoints on whole epochs: every epoch under 6 checkpoints over 3 epochs, every checkpoint
    # under 3 over 6; past eleven of them, thinned -- the linear axis to a uniform 1 / 2 / 5 x 10^k multiple of
    # their spacing, the log axis to the 1 / 2 / 5 x 10^k values that are checkpoints (0 and the last epoch kept)
    def epochs(n_chkpts, n_epochs):
        return np.arange(n_chkpts + 1) * n_epochs / n_chkpts

    for log in (False, True):
        assert report._epoch_ticks([epochs(6, 3)], log) == [0.0, 1.0, 2.0, 3.0]
        assert report._epoch_ticks([epochs(3, 6)], log) == [0.0, 2.0, 4.0, 6.0]
    assert report._epoch_ticks([epochs(100, 100)], log=False) == [float(e) for e in range(0, 101, 10)]
    assert report._epoch_ticks([epochs(50, 100)], log=False) == [float(e) for e in range(0, 101, 10)]
    assert report._epoch_ticks([epochs(100, 100)], log=True) == [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    assert report._epoch_ticks([epochs(50, 100)], log=True) == [0.0, 2.0, 10.0, 20.0, 50.0, 100.0]
    assert report._epoch_ticks([epochs(60, 60)], log=True) == [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 60.0]
    # rows with different horizons pool their whole epochs
    assert report._epoch_ticks([epochs(2, 2), epochs(3, 3)], log=False) == [0.0, 1.0, 2.0, 3.0]


def _write_chkpt_means(dpath_phase, dataset, arm, coord, means, idx_best) -> None:
    """The coord's across-trial mean curve on `dataset`, the same artifact update_chkpt_selection
    writes, for every regime."""
    for regime_key in _REGIME_KEYS:
        fpath_means = regime_path(_dpath_coord(dpath_phase, dataset, arm, coord) / "coord_summary", regime_key, "chkpt_means", ".pkl")
        fpath_means.parent.mkdir(parents=True, exist_ok=True)
        save_pickle(
            {
                "n_trials": 1,
                "chkpts": np.arange(len(means)),
                "epochs": np.arange(len(means), dtype=float),
                "means": np.array(means),
                "spreads": np.zeros(len(means)),
                "idx_best": idx_best,
            },
            fpath_means,
        )


def test_update_dataset_metrics_writes_pngs(tmp_path, monkeypatch) -> None:
    # the dataset's dataset_summary/ tables + convergence plots: 'Arm' + 'Coord' rows at each arm's best coord. "mp"
    # is planned but has no completed trials in this dataset -> no row; a dataset with no dir (planned "leps", never
    # launched) is skipped.
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub", "leps"])

    grids = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    render = report._render_stats_table

    def _spy(grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi):
        grids.append((fpath, grid))
        render(grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi)

    monkeypatch.setattr(report, "_render_stats_table", _spy)

    report.update_dataset_metrics("cub", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    report.update_dataset_metrics("leps", _EVAL_REGIMES, _stats(bold_high=True, heatmap=True))
    dpath_perf = tmp_path / "_dataset" / "cub" / "dataset_summary" / "performance"
    for regime_key in _REGIME_KEYS:
        assert (regime_path(dpath_perf, regime_key, "scores", ".png")).exists()
        assert (regime_path(dpath_perf, regime_key, "convergence", ".png")).exists()
    assert not (tmp_path / "_dataset" / "leps").exists()
    assert _captured(grids, "dataset_summary", "performance") == [
        ["Arm", "Coord", *_MAP_LABELS],
        ["hp", "c0 (1)", "50.00", "52.00", "51.00", "53.00", "54.00", "55.00"],
    ]


def test_update_dataset_metrics_arms_use_best_coord_per_arm(tmp_path, monkeypatch) -> None:
    # each arm at its best coord for THIS dataset, per regime -- the coord with the highest mean
    # comp.map.global (a: c0 60 > c1 40; b: c1 50 > c0 30), whatever its comp.acc.i2t (a's c1 and b's c0 lead
    # there) -- ties to the first coord in study order (c: both 0.50 -> c0). The convergence plot overlays those picks' curves.
    vals = {  # (arm, coord) -> (map all, acc i2t)
        ("a", "c0"): (0.60, 0.20), ("a", "c1"): (0.40, 0.80),
        ("b", "c0"): (0.30, 0.70), ("b", "c1"): (0.50, 0.10),
        ("c", "c0"): (0.50, 0.50), ("c", "c1"): (0.50, 0.50),
    }
    for (arm, coord), (global_v, acc_v) in vals.items():
        dpath_selected = _dpath_coord(tmp_path, "cub", arm, coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v, acc_v)))
    _write_meta(tmp_path, ["a", "b", "c"], ["c0", "c1"], ["cub"])

    grids, plotted = [], []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda curves, idx_win, score_name, title, fpath, dpi: plotted.append((fpath, curves, idx_win)))

    report.update_dataset_metrics("cub", _EVAL_REGIMES, _stats())
    assert [r[:3] for r in _captured(grids, "dataset_summary", "performance")] == [
        ["Arm", "Coord", "Global"], ["a", "c0 (1)", "60.00"], ["b", "c1 (1)", "50.00"], ["c", "c0 (1)", "50.00"]]
    # the convergence curves are the picked coords' (placeholder curves: [0, score], selected at 1)
    _, curves, idx_win = next(p for p in plotted if p[0].parent.parts[-2:] == ("dataset_summary", "performance"))
    assert [(row, float(means[idx_best])) for row, _, means, idx_best in curves] == [(("a", "c0"), 0.60), (("b", "c1"), 0.50), (("c", "c0"), 0.50)]
    assert curves[idx_win][0] == ("a", "c0")


def test_pick_best_coords_by_native_map_all(tmp_path, monkeypatch) -> None:
    # the refine phase's selection: per (arm, dataset), the planned coord with the highest across-trial mean Native
    # Global mAP -- regime native: a's c1 has the higher acc and the higher native-macro
    # mAP, but c0 wins on native comp.map.global (60 > 40); ties go to the first coord in study order (b: 50 =
    # 50 -> c0); a coord is a candidate only where it has completed trials (a on leps: c1 alone); an arm with
    # none there (b on leps) or anywhere (planned "c") gets no entry
    vals = {  # (arm, coord, dataset) -> (map all, acc i2t)
        ("a", "c0", "cub"): (0.60, 0.20), ("a", "c1", "cub"): (0.40, 0.80),
        ("b", "c0", "cub"): (0.50, 0.10), ("b", "c1", "cub"): (0.50, 0.90),
        ("a", "c1", "leps"): (0.30, 0.10),
    }
    for (arm, coord, dataset), (global_v, acc_v) in vals.items():
        dpath_selected = _dpath_coord(tmp_path, dataset, arm, coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v, acc_v)), macro=_scores_regime(_full_comp(0.99 if coord == "c1" else 0.01)))
    _write_meta(tmp_path, ["a", "b", "c"], ["c0", "c1"], ["cub", "leps"])
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    assert report.pick_best_coords() == {("a", "cub"): "c0", ("b", "cub"): "c0", ("a", "leps"): "c1"}

def test_pick_best_coords_sees_a_trial_this_node_last_saw_unfinished(tmp_path, monkeypatch) -> None:
    # a job chain's workers aggregate and plan from different nodes of a shared filesystem, where a node that looked
    # for a path before it existed can go on answering "no such file" for it after another node has created it --
    # until it lists the directory above. Here that is the eval/sel/ of a's c1, a trial that finished elsewhere a
    # moment ago: left out, the arm's pick would silently go to c0. So a trial's eval/sel/ is found by a listing
    for coord, global_v in (("c0", 0.40), ("c1", 0.60)):
        dpath_selected = _dpath_coord(tmp_path, "cub", "a", coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v)))
    _write_meta(tmp_path, ["a"], ["c0", "c1"], ["cub"])
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    dpath_eval = _dpath_coord(tmp_path, "cub", "a", "c1") / "_trial" / "1" / "eval"
    listed, listdir, exists = [], os.listdir, Path.exists
    monkeypatch.setattr(os, "listdir", lambda dpath=".": (listed.append(Path(dpath)), listdir(dpath))[1])
    monkeypatch.setattr(Path, "exists", lambda self: exists(self) and (dpath_eval / "sel" not in (self, *self.parents)
                                                                        or dpath_eval in listed))

    assert report.pick_best_coords() == {("a", "cub"): "c1"}


def test_phase_matrix_drives_sweeps_and_rows(tmp_path, monkeypatch) -> None:
    # the phase's planned matrix -- not arms x coords -- is what the sweep gate and table rows key off: in a
    # refine-shaped tree each arm has one planned coord (sp: c0, mp: c1; "c2" is a study coord planned nowhere
    # here), so a trial's sweep closes once THOSE have completed, and the tables carry only those rows
    matrix = {"cub": {"sp": ["c0"], "mp": ["c1"]}}
    _write_meta(tmp_path, ["sp", "mp"], ["c0", "c1", "c2"], ["cub"], matrix)
    for arm, coord in (("sp", "c0"), ("mp", "c1")):  # written at the coord's launch (update_scale_convergence reads it)
        _write_coord_overrides(tmp_path, "cub", arm, coord, {"lr.init": 1.0e-5})
    scores = ((0.10, 0.10), (0.30, 0.30))
    _write_trial_evals(_dpath_coord(tmp_path, "cub", "sp", "c0") / "_trial" / "1", scores)
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    assert not report.seed_sweep_complete(1)  # mp/c1 still to come
    _write_trial_evals(_dpath_coord(tmp_path, "cub", "mp", "c1") / "_trial" / "1", scores)
    assert report.seed_sweep_complete(1)

    for arm, coord, base in (("sp", "c0", 0.50), ("mp", "c1", 0.40)):
        _write_regime_metrics(_dpath_coord(tmp_path, "cub", arm, coord) / "_trial" / "1" / "eval" / "sel", _scores_regime(_comp(base)))
        _write_regime_metrics(_dpath_coord(tmp_path, "cub", arm, coord) / "_trial" / "1" / "eval" / "best", _scores_regime(_comp(base)))
        (_dpath_coord(tmp_path, "cub", arm, coord) / "_trial" / "1" / "learning_curves").mkdir()  # sp complete: best_coord/ mirrors it
    grids = []
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: None)

    report.update_arm_metrics("cub", "sp", _EVAL_REGIMES, _stats())
    report.update_dataset_metrics("cub", _EVAL_REGIMES, _stats())
    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    assert [r[0] for r in _captured(grids, "arm_summary", "performance")] == ["Coord", "c0 (1)"]
    assert [r[:2] for r in _captured(grids, "dataset_summary", "performance")] == [["Arm", "Coord"], ["sp", "c0 (1)"], ["mp", "c1 (1)"]]
    grid = [[c.value for c in r] for r in load_workbook(_fpath_wb(tmp_path, "armcoords")).active.iter_rows()]
    assert grid[4][:3] == ["sp", "c0 (1)", "50.00"] and grid[5][:3] == ["mp", "c1 (1)", "40.00"]
    grid = [[c.value for c in r] for r in load_workbook(_fpath_wb(tmp_path, "arms")).active.iter_rows()]
    assert grid[4][:3] == ["sp", "c0 (1)", "50.00"] and grid[5][:3] == ["mp", "c1 (1)", "40.00"]


def test_update_dataset_metrics_ordered_localized_per_metric(tmp_path, monkeypatch) -> None:
    # ordered=True: each png orders its rows by their mAP means over ITS dataset's trials
    # only. The leps data makes cub's local order the opposite of the cross-dataset one: cub-local
    # mAP gives a=60 > b=40 -> [a, b] (cross-dataset means 35 vs 40 would say [b, a]). "c" completed
    # only in leps -> no row in cub's pngs (blank rows are xlsx-only).
    comp_vals = {  # (arm, dataset) -> (map "global", acc "i2t")
        ("a", "cub"): (0.60, 0.20), ("a", "leps"): (0.10, 0.90),
        ("b", "cub"): (0.40, 0.80), ("b", "leps"): (0.40, 0.10),
        ("c", "leps"): (0.90, 0.90),
    }
    for (arm, dataset), (global_v, acc_v) in comp_vals.items():
        dpath_selected = _dpath_coord(tmp_path, dataset, arm, "c0") / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v, acc_v)))
    _write_meta(tmp_path, ["a", "b", "c"], ["c0"], ["cub", "leps"])

    grids = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))

    report.update_dataset_metrics("cub", _EVAL_REGIMES, _stats(ordered=True))
    grids = [(fpath, grid) for fpath, grid in grids if fpath.name.startswith("scores")]  # the scale tables aside
    assert len(grids) == 4  # one per eval regime
    grid_map = _captured(grids, "dataset_summary", "performance")
    assert grid_map[0] == ["Arm", "Coord", *_MAP_LABELS]
    assert [r[:2] for r in grid_map[1:]] == [["a", "c0 (1)"], ["b", "c0 (1)"]]  # cub-local mAP order; no "c" row
    assert grid_map[1][2] == "60.00"
    assert grid_map[2][2] == "40.00"


def test_update_phase_metrics_refine_phase_arms_only(tmp_path, monkeypatch) -> None:
    # refine: the arms/ workbooks only, each arm at its single screening pick (hp: c1) keyed 'Arm' + 'Coord' --
    # no armcoords/ ones, which would repeat them row for row
    dpath_phase = tmp_path / "refine"
    dpath_selected = _dpath_coord(dpath_phase, "cub", "hp", "c1") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.60)))
    _write_meta(dpath_phase, ["hp"], ["c1"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    dpath_stats = dpath_phase / "phase_summary"
    assert not (dpath_stats / "armcoords").exists()
    grid = [[c.value for c in r] for r in load_workbook(_fpath_wb(dpath_phase, "arms")).active.iter_rows()]
    assert grid[3][:2] == ["Arm", "Coord"] and grid[4][:3] == ["hp", "c1 (1)", "60.00"] and grid[5][0] is None


def test_update_phase_metrics_writes_stacked_tables(tmp_path, monkeypatch) -> None:
    # (the arms workbook, keyed like the armcoords one by 'Arm' + 'Coord' -- here the arm's best coord
    # in each dataset, '-' where it has no trials there and in the Mean table -- see
    # test_update_phase_metrics_arm_coords_layout for the (arm, coord)-keyed one)
    # two datasets -> two stacked tables sharing the same rows (in phase_metadata order). "hp" has 2
    # cub trials (mean ± spread) and none in leps -> a blank "-" row in the Lepidoptera table; "mp" has no
    # completed trials anywhere -> no rows at all until its first trial completes.
    for trial, base in (("1", 0.50), ("2", 0.60)):
        dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    fpath_xlsx = _fpath_wb(tmp_path, "arms")
    assert fpath_xlsx.exists()
    wb = load_workbook(fpath_xlsx)
    ws = wb.active

    def rows_as_lists():
        return [[c.value for c in row] for row in ws.iter_rows()]

    grid = rows_as_lists()
    # study banner ("<parent-dir> - CAMP/STUDY (<eval regime name>)") + blank row, then the dataset tables, then the
    # always-on cross-dataset mean table (one row per arm) at the bottom. "mp" (no completed
    # trials anywhere) gets no rows; "hp" completed only in cub, so the Lepidoptera table still gets its
    # blank "-" row. mean cells are point values (no spread), unlike the per-dataset "± spread".
    # (the banner names the campaign and the study off the phase dir's path, CAMP/_study/STUDY/_phase/PHASE --
    # here tmp_path stands in for the phase dir)
    assert grid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean ± std)"
    assert grid[1][:8] == [None] * 8  # blank row below the study banner
    assert grid[2][0] == "CUB"
    assert grid[3][:8] == ["Arm", "Coord", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert grid[4][:3] == ["hp", "c0 (2)", "55.00 ± 7.071"]  # hp: 2 trials, at its cub pick
    assert grid[5][:8] == [None] * 8  # spacer row -- no "mp" row
    assert grid[6][0] == "Lepidoptera"
    assert grid[7][:8] == ["Arm", "Coord", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert grid[8][:3] == ["hp", "- (0)", "-"]  # hp's blank entries still added for the trial-less dataset: no pick there
    assert grid[10][0] == "Mean"  # cross-dataset mean table sits at the bottom
    assert grid[11][:2] == ["Arm", "Coord"]
    assert grid[12][:8] == ["hp", "-", "55.00", "57.00", "56.00", "58.00", "59.00", "60.00"]  # the pick is per dataset: '-'
    assert not any(v in ("mp", "mp (0)") for r in grid for v in r)
    # per-trial blocks to the right, one blank separator column apart; "trial <n>" labels sit in the
    # study-banner row; trial blocks have no Mean table and their dataset tables sit in the same
    # rows as the aggregate block's (dataset tables lead everywhere), with plain key cells (no
    # counts), that trial's raw values, and "-" where the trial hasn't completed
    assert grid[0][9] == "trial 1"
    assert grid[0][18] == "trial 2"
    assert grid[2][9] == "CUB"
    assert grid[3][9:17] == ["Arm", "Coord", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert grid[4][9:17] == ["hp", "c0", "50.00", "52.00", "51.00", "53.00", "54.00", "55.00"]   # trial 1 CUB, aligned with aggregate CUB
    assert grid[6][9] == "Lepidoptera"
    assert grid[8][9:17] == ["hp", "-", "-", "-", "-", "-", "-", "-"]                           # trial 1 Lepidoptera
    assert grid[4][18:26] == ["hp", "c0", "60.00", "62.00", "61.00", "63.00", "64.00", "65.00"]  # trial 2 CUB
    assert grid[10][9] is None  # trial blocks have no Mean table (bottom band stays blank)
    assert not any(r[9] == "Mean" for r in grid)  # no trial-mean table in trial blocks
    assert all(r[8] is None and r[17] is None for r in grid)  # separator columns stay empty
    # snug column widths: longest header/data cell + 2; empty separator columns get a small fixed width
    assert ws.column_dimensions["A"].width == len("Arm") + 2
    assert ws.column_dimensions["B"].width == len("c0 (2)") + 2
    assert ws.column_dimensions["C"].width == len("55.00 ± 7.071") + 2
    assert ws.column_dimensions["I"].width == 3
    # bold_high=False: data cells stay unbolded (only header row + key columns bold)
    assert ws.cell(row=5, column=3).font.bold is not True
    # heatmap=False: data cells are left unshaded
    assert ws.cell(row=5, column=3).fill.patternType is None
    # "All Borders": thin black gridlines on every table cell, incl. all cells of the merged title banner
    assert ws.cell(row=3, column=1).border.top.style == "thin"
    assert ws.cell(row=3, column=1).border.top.color.rgb[-6:] == "000000"
    assert ws.cell(row=3, column=8).border.right.color.rgb[-6:] == "000000"  # banner's far merged edge
    assert ws.cell(row=5, column=3).border.left.color.rgb[-6:] == "000000"  # data cell
    # study + table titles are left-aligned in their cells
    assert ws.cell(row=1, column=1).alignment.horizontal == "left"
    assert ws.cell(row=3, column=1).alignment.horizontal == "left"
    # key cells are left-aligned; the key headers and score cells stay centered
    assert ws.cell(row=5, column=1).alignment.horizontal == "left"  # "hp" (dataset table)
    assert ws.cell(row=5, column=2).alignment.horizontal == "left"  # "c0 (2)" (dataset table)
    assert ws.cell(row=13, column=1).alignment.horizontal == "left"  # "hp" (Mean table)
    assert ws.cell(row=13, column=2).alignment.horizontal == "center"  # "-" placeholder Coord (Mean table)
    assert ws.cell(row=9, column=2).alignment.horizontal == "left"  # "- (0)" is a real key cell, not a bare placeholder
    assert ws.cell(row=4, column=1).alignment.horizontal == "center"  # "Arm" header
    assert ws.cell(row=4, column=2).alignment.horizontal == "center"  # "Coord" header
    assert ws.cell(row=5, column=3).alignment.horizontal == "center"  # score cell
    # 2nd sheet: the accuracy analog (single I2T column per table), same layout/row order.
    # hp's cub trials have acc i2t 56.00/66.00 -> mean 61.00 (± 7.071 in the per-dataset table).
    agrid = [[c.value for c in row] for row in wb["Acc"].iter_rows()]
    assert agrid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean ± std)"
    assert agrid[2][0] == "CUB"
    assert agrid[3][:3] == ["Arm", "Coord", "I2T"]
    assert agrid[4][:3] == ["hp", "c0 (2)", "61.00 ± 7.071"]
    assert agrid[6][0] == "Lepidoptera"
    assert agrid[8][:3] == ["hp", "- (0)", "-"]
    assert agrid[10][0] == "Mean"
    assert agrid[12][:3] == ["hp", "-", "61.00"]
    # acc trial blocks (3-wide, so at cols E-G and I-K)
    assert agrid[0][4] == "trial 1"
    assert agrid[0][8] == "trial 2"
    assert agrid[2][4] == "CUB"
    assert agrid[4][4:7] == ["hp", "c0", "56.00"]   # trial 1 CUB, aligned with aggregate CUB
    assert agrid[4][8:11] == ["hp", "c0", "66.00"]  # trial 2 CUB
    assert agrid[8][4:7] == ["hp", "-", "-"]        # trial 1 Lepidoptera
    # 3rd/4th sheets: the logit-scale analogs, same layout/row order over each trial's scale (log-scale) series at
    # its init / selected / best / final checkpoints -- the fixture's flat 10.0 series -> 10.00 ± 0.000 -- aggregated
    # like the scores (the Mean table's point means, the trial blocks' single-trial cells), with no shading
    assert wb.sheetnames == ["mAP", "Acc", "scale", "logscale", "HW"]
    sgrid = [[c.value for c in row] for row in wb["scale"].iter_rows()]
    assert sgrid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean ± std)"
    assert sgrid[2][0] == "CUB"
    assert sgrid[3][:6] == ["Arm", "Coord", "Init", "Sel", "Best", "Final"]
    assert sgrid[4][:6] == ["hp", "c0 (2)", "10.00 ± 0.000", "10.00 ± 0.000", "10.00 ± 0.000", "10.00 ± 0.000"]
    assert sgrid[6][0] == "Lepidoptera"
    assert sgrid[8][:3] == ["hp", "- (0)", "-"]
    assert sgrid[10][0] == "Mean"
    assert sgrid[12][:6] == ["hp", "-", "10.00", "10.00", "10.00", "10.00"]
    assert sgrid[0][7] == "trial 1"  # 6-wide tables -> trial blocks at cols H-M and O-T
    assert sgrid[4][7:13] == ["hp", "c0", "10.00", "10.00", "10.00", "10.00"]
    assert sgrid[8][7:13] == ["hp", "-", "-", "-", "-", "-"]
    assert sgrid[4][14:20] == ["hp", "c0", "10.00", "10.00", "10.00", "10.00"]
    lgrid = [[c.value for c in row] for row in wb["logscale"].iter_rows()]
    assert lgrid[4][:6] == ["hp", "c0 (2)", "2.300 ± 0.000", "2.300 ± 0.000", "2.300 ± 0.000", "2.300 ± 0.000"]
    # 5th sheet: the hardware analog, same layout/row order with the hw readings as columns (the
    # Mean table appends the crash totals); values asserted in test_update_phase_metrics_hw_sheet
    hgrid = [[c.value for c in row] for row in wb["HW"].iter_rows()]
    assert hgrid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean ± std)"
    assert hgrid[2][0] == "CUB"
    assert hgrid[3][:7] == ["Arm", "Coord", "Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM"]
    assert hgrid[4][:2] == ["hp", "c0 (2)"]
    assert hgrid[6][0] == "Lepidoptera"
    assert hgrid[8][:3] == ["hp", "- (0)", "-"]
    assert hgrid[10][0] == "Mean"
    assert hgrid[11][:10] == ["Arm", "Coord", "Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM",
                              "Total Crashes RAM", "Total Crashes VRAM", "Total Crashes Other"]
    assert hgrid[12][:2] == ["hp", "-"]
    assert hgrid[0][11] == "trial 1"  # one separator past the 10-wide Mean table (the block's widest)
    assert hgrid[4][11:13] == ["hp", "c0"]


def test_update_phase_metrics_arm_coords_layout(tmp_path, monkeypatch) -> None:
    # the armcoords workbooks key every table by two columns, 'Arm' + 'Coord' (the trial count on the
    # coord cell), one row per (arm, coord) with a completed trial somewhere, in study order (arms,
    # then coords within each); every block sits one column further right accordingly, and the mAP
    # sheet's banner title spans both key columns ahead of the group headers
    for (arm, coord), base in ((("hp", "c0"), 0.50), (("hp", "c1"), 0.60), (("mp", "c1"), 0.40)):
        dpath_selected = _dpath_coord(tmp_path, "cub", arm, coord) / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
    _write_meta(tmp_path, ["hp", "mp"], ["c0", "c1"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(supp_scores=_SUPP_PRIM))

    wb = load_workbook(_fpath_wb(tmp_path, "armcoords"))
    ws = wb.active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    merged = {str(m) for m in ws.merged_cells.ranges}
    # 14-wide tables: Arm + Coord + 6 comp + 6 prim
    assert grid[2][:3] == ["CUB", None, "Composite Scores"]
    assert grid[2][8] == "Primitive Scores"
    assert "A3:B3" in merged and "C3:H3" in merged and "I3:N3" in merged
    assert grid[3][:14] == ["Arm", "Coord", *_PRIM_MAP_LABELS]
    assert grid[4][:4] == ["hp", "c0 (1)", "50.00", "52.00"]
    assert grid[5][:3] == ["hp", "c1 (1)", "60.00"]
    assert grid[6][:3] == ["mp", "c1 (1)", "40.00"]  # (mp, c0) has no trials anywhere -> no row
    assert grid[7][:14] == [None] * 14
    assert grid[8][0] == "Lepidoptera"
    assert grid[10][:3] == ["hp", "c0 (0)", "-"]
    assert grid[14][0] == "Mean"
    assert grid[15][:2] == ["Arm", "Coord"]
    assert grid[16][:3] == ["hp", "c0", "50.00"]
    assert grid[18][:3] == ["mp", "c1", "40.00"]
    # trial block: one separator past the 14-wide aggregate, its rows aligned with the aggregate's
    assert grid[0][15] == "trial 1"
    assert grid[3][15:17] == ["Arm", "Coord"]
    assert grid[4][15:18] == ["hp", "c0", "50.00"]
    assert grid[6][15:18] == ["mp", "c1", "40.00"]
    assert all(r[14] is None for r in grid)
    # both key cells styled as row labels: left-aligned, bold, header grey; score cells not
    assert ws.cell(row=5, column=1).alignment.horizontal == "left" and ws.cell(row=5, column=2).alignment.horizontal == "left"
    assert ws.cell(row=5, column=2).font.bold is True and ws.cell(row=5, column=2).fill.fgColor.rgb[-6:] == "EAEAEA"
    assert ws.cell(row=5, column=3).font.bold is not True and ws.cell(row=5, column=3).alignment.horizontal == "center"
    # the accuracy sheet keeps its full-width merged title banner over the 5-wide tables
    ws_acc = wb["Acc"]
    agrid = [[c.value for c in r] for r in ws_acc.iter_rows()]
    assert "A3:E3" in {str(m) for m in ws_acc.merged_cells.ranges}
    assert agrid[3][:5] == ["Arm", "Coord", "I2T", "ID I2T", "OOD I2T"]
    assert agrid[4][:3] == ["hp", "c0 (1)", "56.00"]
    assert agrid[0][6] == "trial 1"
    # the hardware sheet: 7-wide dataset tables, 10-wide Mean -> trial block one separator past col 10
    hgrid = [[c.value for c in r] for r in wb["HW"].iter_rows()]
    assert hgrid[3][:3] == ["Arm", "Coord", "Time Trial"]
    assert hgrid[4][:2] == ["hp", "c0 (1)"]
    assert hgrid[15][:10] == ["Arm", "Coord", "Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM",
                              "Total Crashes RAM", "Total Crashes VRAM", "Total Crashes Other"]
    assert hgrid[16][:2] == ["hp", "c0"]
    assert hgrid[0][11] == "trial 1"


def test_update_phase_metrics_bold_high(tmp_path, monkeypatch) -> None:
    # bold_high=True: the highest-mean cell in each score column is bolded. "hp" (base 0.60)
    # outranks "mp" (base 0.50) in every column, so hp's cells bold and mp's do not; "sp" completed
    # only in leps, so its CUB row is blank "-" -- ignored and never bolded.
    for arm, dataset, base in (("hp", "cub", 0.60), ("mp", "cub", 0.50), ("sp", "leps", 0.10)):
        dpath_selected = _dpath_coord(tmp_path, dataset, arm, "c0") / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
    _write_meta(tmp_path, ["hp", "mp", "sp"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(bold_high=True))

    ws = load_workbook(_fpath_wb(tmp_path, "arms")).active
    # study banner + blank row, then the CUB table first: banner row 3, header row 4, arm rows
    # 5/6/7 = hp/mp/sp; score cols C..H = Global/ID/OOD/I2T/I2I/T2I (the Mean table sits at the bottom)
    assert ws.cell(row=3, column=1).value == "CUB"
    assert ws.cell(row=4, column=1).value == "Arm"
    assert ws.cell(row=4, column=2).value == "Coord"
    for score_col in range(3, 9):
        assert ws.cell(row=5, column=score_col).font.bold is True       # hp wins -> bold
        assert ws.cell(row=6, column=score_col).font.bold is not True   # mp loses -> not bold
        assert ws.cell(row=7, column=score_col).value == "-"            # sp: no cub trials
        assert ws.cell(row=7, column=score_col).font.bold is not True   # "-" never bolds
    # same in the armcoords workbook, keyed the same way
    ws = load_workbook(_fpath_wb(tmp_path, "armcoords")).active
    assert ws.cell(row=4, column=2).value == "Coord"
    for score_col in range(3, 9):
        assert ws.cell(row=5, column=score_col).font.bold is True
        assert ws.cell(row=6, column=score_col).font.bold is not True


def test_update_phase_metrics_per_regime_files(tmp_path, monkeypatch) -> None:
    # one workbook per eval regime under phase_summary/{armcoords,arms}/, named by campaign, study, phase and kind
    # (native's CAMP_STUDY_PHASE-<kind>.xlsx, the rest's secondary/CAMP_STUDY_PHASE-<kind>_REGIME.xlsx), each
    # reading its own comp map: native-macro's <- the best-checkpoint secondary/scores_native-macro.json, not the
    # (different) standard values
    dpath_phase = tmp_path / "camp" / "_study" / "study" / "_phase" / "screen"
    dpath_selected = _dpath_coord(dpath_phase, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(
        dpath_selected,
        _scores_regime(_comp(0.50)),        # standard Global -> 50.00
        macro=_scores_regime(_comp(0.30)),  # macro Global -> 30.00
    )
    _write_meta(dpath_phase, ["hp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)

    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    dpath_stats = dpath_phase / "phase_summary"
    for kind in ("armcoords", "arms"):
        dpath_perf = dpath_stats / kind
        assert sorted(p.relative_to(dpath_perf).as_posix() for p in dpath_perf.rglob("*.xlsx")) == [
            f"camp_study_screen-{kind}.xlsx", f"secondary/camp_study_screen-{kind}_joint-macro.xlsx",
            f"secondary/camp_study_screen-{kind}_joint.xlsx", f"secondary/camp_study_screen-{kind}_native-macro.xlsx",
        ]
    ws = load_workbook(dpath_stats / "arms" / "camp_study_screen-arms.xlsx").active
    assert ws.cell(row=1, column=1).value == f"{paths['root'].parent.name} - camp/study (Native; mean)"
    assert ws.cell(row=4, column=3).value == "Global"
    assert [ws.cell(row=5, column=c).value for c in (1, 2, 3)] == ["hp", "c0 (1)", "50.00"]
    ws_macro = load_workbook(dpath_stats / "arms" / "secondary" / "camp_study_screen-arms_native-macro.xlsx").active
    assert ws_macro.cell(row=5, column=3).value == "30.00"  # macro, not standard's 50.00
    ws_ac = load_workbook(dpath_stats / "armcoords" / "secondary" / "camp_study_screen-armcoords_native-macro.xlsx").active
    assert [ws_ac.cell(row=5, column=c).value for c in (1, 2, 3)] == ["hp", "c0 (1)", "30.00"]


def test_update_phase_metrics_accuracy_sheet_at_the_selected_checkpoint(tmp_path, monkeypatch) -> None:
    # BOTH sheets source the selected (best-mAP) checkpoint: the accuracy sheet holds the acc scores
    # AT that checkpoint; the banner names the study and eval regime
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))  # selected checkpoint: Global mAP 50.00, acc I2T 56.00
    _write_meta(tmp_path, ["hp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    grid = [[c.value for c in r] for r in wb.active.iter_rows()]
    agrid = [[c.value for c in r] for r in wb["Acc"].iter_rows()]
    assert grid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean)"
    assert agrid[0][0] == grid[0][0]
    assert grid[4][:3] == ["hp", "c0 (1)", "50.00"]   # mAP at the selected checkpoint
    assert agrid[4][:3] == ["hp", "c0 (1)", "56.00"]  # acc at the selected checkpoint


def _full_comp(global_v: float, acc_v: float = 0.10) -> dict:
    # comp with controllable map "global" + acc "i2t"; other leaves fixed (irrelevant to ordering / heatmap rows)
    return {
        "acc": {"i2t": acc_v},
        "map": {"global": global_v, "id": 0.10, "ood": 0.10, "i2t": 0.10, "i2i": 0.10, "t2i": 0.10},
    }


def test_update_phase_metrics_ordered_per_sheet_metric(tmp_path, monkeypatch) -> None:
    # ordered=True: each sheet orders its rows by its own metric's Mean-table first column, so the
    # two sheets may disagree. Study order is [a, b]; mAP mean-Global gives a=mean(20,40)=30.00 <
    # b=mean(40,40)=40.00 -> mAP sheet flips to [b, a], while acc mean-I2T gives a=80.00 > b=20.00
    # -> accuracy sheet keeps [a, b].
    for arm, acc_v, cub_global, leps_global in (("a", 0.80, 0.20, 0.40), ("b", 0.20, 0.40, 0.40)):
        for dataset, global_v in (("cub", cub_global), ("leps", leps_global)):
            dpath_selected = _dpath_coord(tmp_path, dataset, arm, "c0") / "_trial" / "1" / "eval" / "sel"
            dpath_selected.mkdir(parents=True)
            _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v, acc_v)))
    _write_meta(tmp_path, ["a", "b"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(ordered=True))

    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    grid = [[c.value for c in r] for r in wb.active.iter_rows()]
    # study banner + blank row, then the dataset tables (Mean at the bottom); rows ordered
    # by the mean table's "Global" column -> b before a
    assert grid[2][0] == "CUB"
    assert grid[3][:8] == ["Arm", "Coord", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert grid[4][:3] == ["b", "c0 (1)", "40.00"]
    assert grid[5][:3] == ["a", "c0 (1)", "20.00"]
    assert grid[7][0] == "Lepidoptera"
    assert grid[9][:3] == ["b", "c0 (1)", "40.00"]
    assert grid[10][:3] == ["a", "c0 (1)", "40.00"]
    assert grid[12][0] == "Mean"
    assert grid[14][:3] == ["b", "-", "40.00"]
    assert grid[15][:3] == ["a", "-", "30.00"]
    # the trial block's rows are pinned to the sheet's mean-derived order too (CUB table, aligned rows)
    assert grid[0][9] == "trial 1"
    assert [grid[4][9], grid[5][9]] == ["b", "a"]
    # the accuracy sheet orders by its own acc mean-'I2T' column -> [a, b], unlike the mAP sheet
    agrid = [[c.value for c in r] for r in wb["Acc"].iter_rows()]
    assert agrid[3][:3] == ["Arm", "Coord", "I2T"]
    assert agrid[4][:3] == ["a", "c0 (1)", "80.00"]
    assert agrid[5][:3] == ["b", "c0 (1)", "20.00"]
    assert agrid[12][0] == "Mean"
    assert agrid[14][:3] == ["a", "-", "80.00"]
    assert agrid[15][:3] == ["b", "-", "20.00"]
    assert agrid[4][4:7] == ["a", "c0", "80.00"]  # acc trial block keeps the acc sheet's [a, b] order (aligned rows)
    # the armcoords workbook orders its (arm, coord) rows the same way
    wb_ac = load_workbook(_fpath_wb(tmp_path, "armcoords"))
    grid = [[c.value for c in r] for r in wb_ac.active.iter_rows()]
    assert grid[4][:3] == ["b", "c0 (1)", "40.00"]
    assert grid[5][:3] == ["a", "c0 (1)", "20.00"]


def _fill_rgb(ws, row, col):
    # last 6 hex chars (RGB) of a cell's fill, or None when the cell is unshaded
    fill = ws.cell(row=row, column=col).fill
    return None if fill.patternType is None else fill.fgColor.rgb[-6:]


def test_update_phase_metrics_heatmap(tmp_path, monkeypatch) -> None:
    # heatmap=True: value/100 maps to white->#ff5533 over a fixed range, regardless of the column's
    # other cells; 20/50/80 -> #ffddd6 / #ffaa99 / #ff775c. One dataset, so the Mean "Global" column
    # mirrors the values and is shaded too; "d" (no completed trials anywhere) gets no row at all.
    for arm, global_v in (("a", 0.20), ("b", 0.50), ("c", 0.80)):
        dpath_selected = _dpath_coord(tmp_path, "cub", arm, "c0") / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v)))
    _write_meta(tmp_path, ["a", "b", "c", "d"], ["c0"], ["cub"])  # "d" has no trials

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(heatmap=True))

    ws = load_workbook(_fpath_wb(tmp_path, "arms")).active
    # study banner + blank row; CUB table first: banner row 3, header row 4, "Global" column is col C,
    # arm rows 5/6/7 = a/b/c
    assert ws.cell(row=8, column=1).value is None  # spacer right after c -> no "d" row
    assert _fill_rgb(ws, 5, 3) == "FFDDD6"  # 20 -> t=0.20
    assert _fill_rgb(ws, 6, 3) == "FFAA99"  # 50 -> t=0.50
    assert _fill_rgb(ws, 7, 3) == "FF775C"  # 80 -> t=0.80
    # the trailing Mean table is shaded too (arm rows 11/12/13)
    assert _fill_rgb(ws, 11, 3) == "FFDDD6"
    assert _fill_rgb(ws, 13, 3) == "FF775C"
    # key cells never shade (both workbooks' coord column included)
    assert _fill_rgb(ws, 5, 2) == "EAEAEA"
    ws = load_workbook(_fpath_wb(tmp_path, "armcoords")).active
    assert _fill_rgb(ws, 5, 2) == "EAEAEA" and _fill_rgb(ws, 5, 3) == "FFDDD6"


def test_update_phase_metrics_shades_killed_rows_yellow(tmp_path, monkeypatch) -> None:
    # a row aggregating a killed trial (kill-thresh) swaps the heatmap ramp for the killed yellow in
    # every score cell -- the dataset table, the Mean table, and the killed trial's block (the trial block
    # of a surviving sibling keeps the ramp) -- and its key cell counts the kill; a row without one is
    # untouched
    for trial, killed in (("1", False), ("2", True)):
        dpath_selected = _dpath_coord(tmp_path, "cub", "a", "c0") / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(0.20)), killed=killed)
    dpath_selected = _dpath_coord(tmp_path, "cub", "b", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(0.80)))
    _write_meta(tmp_path, ["a", "b"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(heatmap=True))

    ws = load_workbook(_fpath_wb(tmp_path, "arms")).active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    # CUB table: banner row 3, header row 4, arm rows 5 (a) / 6 (b); Mean table rows 10 (a) / 11 (b)
    assert grid[4][:3] == ["a", "c0 (2, 1 killed)", "20.00 ± 0.000"]
    assert grid[5][:3] == ["b", "c0 (1)", "80.00"]
    assert _fill_rgb(ws, 5, 3) == report._KILLED_HEX and _fill_rgb(ws, 5, 8) == report._KILLED_HEX
    assert _fill_rgb(ws, 6, 3) == "FF775C"
    assert _fill_rgb(ws, 10, 3) == report._KILLED_HEX and _fill_rgb(ws, 11, 3) == "FF775C"
    # trial blocks (one blank separator column past the 8-column aggregate block): trial 1 first
    assert grid[2][9] == "CUB" and grid[4][9:12] == ["a", "c0", "20.00"]
    assert _fill_rgb(ws, 5, 12) == "FFDDD6"  # trial 1's a survived: the ramp
    assert _fill_rgb(ws, 5, 21) == report._KILLED_HEX  # trial 2's a was killed
    assert _fill_rgb(ws, 6, 21) is None  # trial 2 never ran b: '-' stays unshaded


def test_update_phase_metrics_hw_sheet_x_marks_killed_rows(tmp_path, monkeypatch) -> None:
    # the 'HW' sheet's counterpart of the score sheets' yellow rows: a row holding a
    # killed trial (kill-thresh) reads 'X' across its readings -- the dataset table, the Mean table
    # (its crash totals still counted) and the killed trial's block, while the surviving sibling trial's
    # block keeps its readings; a row without a kill is untouched
    for trial, killed in (("1", False), ("2", True)):
        dpath_selected = _dpath_coord(tmp_path, "cub", "a", "c0") / "_trial" / trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(0.20)), killed=killed)
    dpath_selected = _dpath_coord(tmp_path, "cub", "b", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(0.80)))
    (_dpath_coord(tmp_path, "cub", "a", "c0") / "coord_metadata.json").write_text(json.dumps({"n_crashes": {"ram": 2, "vram": 0, "other": 1}}))
    _write_meta(tmp_path, ["a", "b"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(heatmap=True))

    ws = load_workbook(_fpath_wb(tmp_path, "arms"))["HW"]
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    # CUB table (7 wide): header row 3, arm rows 4 (a) / 5 (b); Mean table (10 wide): rows 9 (a) / 10 (b)
    assert grid[4][:7] == ["a", "c0 (2)", "X", "X", "X", "X", "X"]
    assert grid[5][:7] == ["b", "c0 (1)", "1", "1", "1", "1", "1"]
    assert grid[9][:10] == ["a", "-", "X", "X", "X", "X", "X", "2", "0", "1"]
    assert grid[10][:10] == ["b", "-", "1", "1", "1", "1", "1", "0", "0", "0"]
    # trial blocks past the 10-wide aggregate block: trial 1 at col 11, trial 2 at col 19
    assert grid[0][11] == "trial 1" and grid[4][11:18] == ["a", "c0", "1", "1", "1", "1", "1"]
    assert grid[0][19] == "trial 2" and grid[4][19:26] == ["a", "c0", "X", "X", "X", "X", "X"]
    assert grid[5][19:26] == ["b", "c0", "-", "-", "-", "-", "-"]  # trial 2 never ran b (key cell: the arm's best coord)
    assert ws.cell(row=5, column=3).fill.patternType is None  # hardware cells stay unstyled


def test_render_stats_table_shades_killed_rows_yellow(tmp_path) -> None:
    # the png renderer's killed rows take the same yellow (a smoke render with the real styling path)
    grid = [["Coord", "Global"], ["c0 (2, 1 killed)", "55.00 ± 7.071"], ["c1 (1)", "40.00"]]
    report._render_stats_table(grid, 1, "mAP", tmp_path / "metrics.png", True, True, {1}, 150)
    assert (tmp_path / "metrics.png").exists()


def test_draw_table_crops_the_png_to_the_table(tmp_path) -> None:
    # a grid of narrow columns: the png ends the same small pad off the table's sides as off its top and bottom, with
    # no blank band beside it
    grid = [["A \\ B", *"abcdefgh"], *([str(r), *["1.00"] * 8] for r in range(3))]
    report._draw_table(grid, 1, "T", tmp_path / "table.png", {}, set(), set(), False, 100)
    img = plt.imread(tmp_path / "table.png")
    ink = np.argwhere((img[..., :3] < 1).any(-1))  # the non-white pixels, as (y, x)
    (top, left), (bottom, right) = ink.min(0), img.shape[:2] - ink.max(0) - 1
    assert max(top, left, bottom, right) - min(top, left, bottom, right) <= 3


def _prim_scores_regime() -> dict:
    # _scores_regime with distinct per-partition primitive values (comp base 0.50)
    scores_regime = _scores_regime(_comp(0.50))
    scores_regime["id"] = {"map": {"i2t": 0.61, "i2i": 0.62, "t2i": 0.63}, "acc": {"i2t": 0.64}}
    scores_regime["ood"] = {"map": {"i2t": 0.71, "i2i": 0.72, "t2i": 0.73}, "acc": {"i2t": 0.74}}
    return scores_regime


def test_update_phase_metrics_supp_primitive(tmp_path, monkeypatch) -> None:
    # supp-scores.primitive appends the per-partition primitive score columns: ID/OOD x I2T/I2I/T2I
    # on the mAP sheet, ID I2T / OOD I2T on the accuracy sheet -- in every table, incl. the trial blocks
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _prim_scores_regime())
    _write_meta(tmp_path, ["hp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(supp_scores=_SUPP_PRIM))

    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    ws = wb.active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    # mAP banners split: title merged over the two key columns + grey merged 'Composite Scores'/'Primitive
    # Scores' group headers
    merged = {str(m) for m in ws.merged_cells.ranges}
    assert grid[2][:3] == ["CUB", None, "Composite Scores"]
    assert grid[2][8] == "Primitive Scores"
    assert grid[6][:3] == ["Mean", None, "Composite Scores"]
    assert grid[6][8] == "Primitive Scores"
    assert "A3:B3" in merged and "C3:H3" in merged and "I3:N3" in merged
    assert ws.cell(row=3, column=3).fill.fgColor.rgb[-6:] == "EAEAEA"  # group headers get the header grey
    assert ws.cell(row=3, column=1).fill.patternType is None           # title cell stays unfilled
    assert grid[3][:14] == ["Arm", "Coord", *_PRIM_MAP_LABELS]
    assert grid[4][:14] == ["hp", "c0 (1)", "50.00", "52.00", "51.00", "53.00", "54.00", "55.00",
                            "61.00", "62.00", "63.00", "71.00", "72.00", "73.00"]  # CUB row
    assert grid[8][8:14] == ["61.00", "62.00", "63.00", "71.00", "72.00", "73.00"]  # Mean row (bottom)
    # trial block starts after the 14-wide aggregate + separator; its CUB table row-aligns with the aggregate's
    assert grid[0][15] == "trial 1"
    assert grid[2][15:18] == ["CUB", None, "Composite Scores"]
    assert grid[2][23] == "Primitive Scores"
    assert grid[3][15:29] == ["Arm", "Coord", *_PRIM_MAP_LABELS]
    assert grid[4][23:29] == ["61.00", "62.00", "63.00", "71.00", "72.00", "73.00"]
    # the accuracy sheet keeps full-width merged title banners (no group headers)
    ws_acc = wb["Acc"]
    agrid = [[c.value for c in r] for r in ws_acc.iter_rows()]
    assert agrid[2][:2] == ["CUB", None]
    assert "A3:E3" in {str(m) for m in ws_acc.merged_cells.ranges}
    assert agrid[3][:5] == ["Arm", "Coord", "I2T", "ID I2T", "OOD I2T"]
    assert agrid[4][:5] == ["hp", "c0 (1)", "56.00", "64.00", "74.00"]  # CUB row
    assert agrid[8][:5] == ["hp", "-", "56.00", "64.00", "74.00"]  # Mean row (bottom)
    assert agrid[0][6] == "trial 1"


def test_update_arm_metrics_supp_primitive(tmp_path, monkeypatch) -> None:
    # supp-scores.primitive appends the per-partition primitive score columns to the png grids too
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _prim_scores_regime())
    _write_meta(tmp_path, ["hp"], ["c0"], ["cub"])

    grids = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(supp_scores=_SUPP_PRIM))
    grids = [(fpath, grid) for fpath, grid in grids if fpath.name.startswith("scores")]  # the scale tables aside
    assert len(grids) == 4  # one per eval regime
    grid_map = _captured(grids, "arm_summary", "performance")
    assert grid_map[0] == ["Coord", *_PRIM_MAP_LABELS]
    assert grid_map[1] == ["c0 (1)", "50.00", "52.00", "51.00", "53.00", "54.00", "55.00",
                           "61.00", "62.00", "63.00", "71.00", "72.00", "73.00"]


def _nshot_scores_regime(nshot_map: dict, nshot_acc: dict) -> dict:
    # _prim_scores_regime + the ID partition's n-shot bucket scores, as the eval writes them: only
    # buckets with classes in the eval partition are present
    scores_regime = _prim_scores_regime()
    scores_regime["id"]["map"]["n-shot"] = nshot_map
    scores_regime["id"]["acc"]["n-shot"] = nshot_acc
    return scores_regime


_NSHOT_FULL = ({"few-shot": 0.31, "med-shot": 0.32, "many-shot": 0.33},
               {"few-shot": 0.41, "med-shot": 0.42, "many-shot": 0.43})
_NSHOT_NO_FEW = ({"med-shot": 0.52, "many-shot": 0.53}, {"med-shot": 0.62, "many-shot": 0.63})


def test_update_phase_metrics_supp_n_shot(tmp_path, monkeypatch) -> None:
    # supp-scores.n-shot appends one column per ID-partition n-shot bucket to the right of every
    # table (after the primitive columns when both are on): the bucket's composite mAP on the mAP
    # sheet (under an 'N-Shot Scores' group header), its I2T accuracy on the accuracy sheet. Bucket
    # names come from the eval files, merged in their order: leps (first in study order) lacks
    # few-shot (no classes there, as on the dev split), cub has all three -> [few, med, many]; the
    # absent bucket renders "-" in leps's rows and is left out of the Mean (cub's value alone).
    for dataset, nshot in (("leps", _NSHOT_NO_FEW), ("cub", _NSHOT_FULL)):
        dpath_selected = _dpath_coord(tmp_path, dataset, "hp", "c0") / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _nshot_scores_regime(*nshot))
    _write_meta(tmp_path, ["hp"], ["c0"], ["leps", "cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(supp_scores={"primitive": True, "n-shot": True}))

    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    ws = wb.active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    merged = {str(m) for m in ws.merged_cells.ranges}
    # 17-wide tables: Arm + Coord + 6 comp + 6 prim + 3 n-shot; three group headers over the banner
    assert grid[2][:3] == ["Lepidoptera", None, "Composite Scores"]
    assert grid[2][8] == "Primitive Scores"
    assert grid[2][14] == "N-Shot Scores"
    assert "C3:H3" in merged and "I3:N3" in merged and "O3:Q3" in merged
    assert grid[3][:17] == ["Arm", "Coord", *_PRIM_MAP_LABELS, "few-shot", "med-shot", "many-shot"]
    assert grid[4][14:17] == ["-", "52.00", "53.00"]  # Lepidoptera: no few-shot bucket
    assert grid[6][0] == "CUB"
    assert grid[8][14:17] == ["31.00", "32.00", "33.00"]
    assert grid[10][0] == "Mean"
    assert grid[11][14:17] == ["few-shot", "med-shot", "many-shot"]
    assert grid[12][14:17] == ["31.00", "42.00", "43.00"]  # few-shot: cub alone; others mean leps/cub
    # trial block (one separator past the 17-wide aggregate) carries the columns too
    assert grid[0][18] == "trial 1"
    assert grid[3][32:35] == ["few-shot", "med-shot", "many-shot"]
    assert grid[4][32:35] == ["-", "52.00", "53.00"]
    assert grid[8][32:35] == ["31.00", "32.00", "33.00"]
    # accuracy sheet: the buckets' I2T accuracies, full-width banner as before
    ws_acc = wb["Acc"]
    agrid = [[c.value for c in r] for r in ws_acc.iter_rows()]
    assert "A3:H3" in {str(m) for m in ws_acc.merged_cells.ranges}
    assert agrid[3][:8] == ["Arm", "Coord", "I2T", "ID I2T", "OOD I2T", "few-shot", "med-shot", "many-shot"]
    assert agrid[4][5:8] == ["-", "62.00", "63.00"]
    assert agrid[8][5:8] == ["41.00", "42.00", "43.00"]
    assert agrid[12][5:8] == ["41.00", "52.00", "53.00"]

    # n-shot alone: the bucket columns follow the composite ones directly, with just the two groups
    report.update_phase_metrics(_EVAL_REGIMES, _stats(supp_scores={"primitive": False, "n-shot": True}))

    ws = load_workbook(_fpath_wb(tmp_path, "arms")).active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    assert grid[2][:3] == ["Lepidoptera", None, "Composite Scores"]
    assert grid[2][8] == "N-Shot Scores"
    assert "I3:K3" in {str(m) for m in ws.merged_cells.ranges}
    assert grid[3][:11] == ["Arm", "Coord", *_MAP_LABELS, "few-shot", "med-shot", "many-shot"]
    assert grid[8][8:11] == ["31.00", "32.00", "33.00"]


def test_update_arm_metrics_supp_n_shot(tmp_path, monkeypatch) -> None:
    # supp-scores.n-shot appends the bucket columns to the png grids too
    dpath_selected = _dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1" / "eval" / "sel"
    dpath_selected.mkdir(parents=True)
    _write_regime_metrics(dpath_selected, _nshot_scores_regime(*_NSHOT_FULL))
    _write_meta(tmp_path, ["hp"], ["c0"], ["cub"])

    grids = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))

    report.update_arm_metrics("cub", "hp", _EVAL_REGIMES, _stats(supp_scores={"primitive": False, "n-shot": True}))
    grid_map = _captured(grids, "arm_summary", "performance")
    assert grid_map[0] == ["Coord", *_MAP_LABELS, "few-shot", "med-shot", "many-shot"]
    assert grid_map[1][7:] == ["31.00", "32.00", "33.00"]


def test_update_phase_metrics_overrides_bands(tmp_path, monkeypatch) -> None:
    # overrides=True renders the config bands in left column bands the score blocks shift right past,
    # aligned with the aggregate block's bottom Mean table (whose key columns label their rows): "Arm
    # Overrides" with one column per param declared in ablation-arms (union of the rows' overrides.json
    # 'arm' keys, first-seen order) and, in the armcoords workbooks, "Coord Overrides" likewise for
    # hpo-coords. Values resolve from each row's config.json -- "-" when the param is absent there
    # (inert under that config: mp has loss.blend.lambda 0.0, so clean_metadata dropped its loss2 subtree).
    # loss.loss1.targ resolves to "mp" for EVERY row, so its column is omitted (uniform columns
    # differentiate nothing). Config cells get no winner-bold/heatmap styling despite
    # bold-high/heatmap on. The arms workbooks get both bands too, each row's coord values its best coord's
    # (one dataset here, so every pick is single).
    arms = {
        "hp": ({"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo"}, {"loss": {"blend": {"lambda": 0.3}, "loss1": {"targ": "mp"}, "loss2": {"targ": "phylo"}}}),
        "mp": ({"loss.loss1.targ": "mp"}, {"loss": {"loss1": {"targ": "mp"}}}),
    }
    coords = {"lo": 1.0e-5, "hi": 1.0e-4}
    bases = {("hp", "lo"): 0.50, ("hp", "hi"): 0.45, ("mp", "lo"): 0.35, ("mp", "hi"): 0.40}  # hp's best lo, mp's hi
    for arm, (arm_ov, meta) in arms.items():
        for coord, lr in coords.items():
            dpath_coord = _dpath_coord(tmp_path, "cub", arm, coord)
            dpath_selected = dpath_coord / "_trial" / "1" / "eval" / "sel"
            dpath_selected.mkdir(parents=True)
            _write_regime_metrics(dpath_selected, _scores_regime(_comp(bases[(arm, coord)])))
            (dpath_coord / "overrides.json").write_text(json.dumps({"arm": arm_ov, "coord": {"lr.init": lr}}))
            (dpath_coord / "config.json").write_text(json.dumps({**meta, "lr": {"init": lr}}))
    _write_meta(tmp_path, ["hp", "mp"], ["lo", "hi"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(bold_high=True, heatmap=True, overrides=True))

    wb = load_workbook(_fpath_wb(tmp_path, "armcoords"))
    ws = wb.active
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    merged = {str(m) for m in ws.merged_cells.ranges}
    # bands: Arm Overrides (2 params) at A..B + separator C, Coord Overrides (1 param) at D + separator E;
    # the score blocks start at F. 4 rows (hp/lo, hp/hi, mp/lo, mp/hi): CUB table rows 5..8, Mean banner row 10
    assert grid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean)"  # study banner stays top-left
    assert grid[2][5] == "CUB"
    assert grid[3][5:7] == ["Arm", "Coord"]
    assert grid[9][5] == "Mean"
    assert grid[9][0] == "Arm Overrides" and grid[9][3] == "Coord Overrides"
    assert "A10:B10" in merged and "D10:D10" not in merged  # a 1-wide band title is not merged
    assert grid[10][:2] == ["loss.blend.lambda", "loss.loss2.targ"]
    assert grid[10][3] == "lr.init"
    assert not any(v == "loss.loss1.targ" for r in grid for v in r)
    assert grid[10][5:7] == ["Arm", "Coord"]  # Mean header shares the row
    assert grid[11][:2] == ["0.3", "phylo"] and grid[11][3] == "1e-05" and grid[11][5:7] == ["hp", "lo"]
    assert grid[12][:2] == ["0.3", "phylo"] and grid[12][3] == "0.0001" and grid[12][5:7] == ["hp", "hi"]
    assert grid[13][:2] == ["-", "-"] and grid[13][3] == "1e-05" and grid[13][5:7] == ["mp", "lo"]  # loss.loss2.* inert for mp
    assert grid[14][:2] == ["-", "-"] and grid[14][3] == "0.0001" and grid[14][5:7] == ["mp", "hi"]
    # param-name headers styled like other headers; config cells skip score styling entirely
    assert ws.cell(row=11, column=1).fill.fgColor.rgb[-6:] == "EAEAEA"
    assert ws.cell(row=11, column=1).font.bold is True
    assert ws.cell(row=11, column=4).font.bold is True
    assert ws.cell(row=12, column=1).fill.patternType is None
    assert ws.cell(row=12, column=1).font.bold is not True
    assert ws.cell(row=12, column=4).fill.patternType is None
    assert all(r[2] is None and r[4] is None for r in grid)  # separator columns stay empty
    # trial block one separator past the 8-wide aggregate score block (cols F..M)
    assert grid[0][14] == "trial 1"
    assert grid[2][14] == "CUB"
    # same treatment on the accuracy sheet (3-wide score tables at F..H, trial block at col J)
    ws_acc = wb["Acc"]
    agrid = [[c.value for c in r] for r in ws_acc.iter_rows()]
    assert agrid[2][5] == "CUB"
    assert agrid[9][5] == "Mean"
    assert agrid[9][0] == "Arm Overrides" and agrid[9][3] == "Coord Overrides"
    assert agrid[10][:2] == ["loss.blend.lambda", "loss.loss2.targ"] and agrid[10][3] == "lr.init"
    assert agrid[11][:2] == ["0.3", "phylo"]
    assert agrid[13][:2] == ["-", "-"]
    assert agrid[0][9] == "trial 1"

    # the arms workbook: both bands (Arm Overrides A..B + separator C, Coord Overrides D + separator E, score
    # blocks at F), one row per arm at its best coord (hp: lo, mp: hi, named in the Coord key column; '-' in
    # the Mean table), the Coord band reading that coord's config
    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    grid = [[c.value for c in r] for r in wb.active.iter_rows()]
    assert grid[2][5] == "CUB"
    assert grid[4][5:8] == ["hp", "lo (1)", "50.00"]
    assert grid[5][5:8] == ["mp", "hi (1)", "40.00"]
    assert grid[7][0] == "Arm Overrides" and grid[7][3] == "Coord Overrides" and grid[7][5] == "Mean"
    assert grid[8][:2] == ["loss.blend.lambda", "loss.loss2.targ"] and grid[8][3] == "lr.init" and grid[8][5:7] == ["Arm", "Coord"]
    assert grid[9][:2] == ["0.3", "phylo"] and grid[9][3] == "1e-05" and grid[9][5:7] == ["hp", "-"]
    assert grid[10][:2] == ["-", "-"] and grid[10][3] == "0.0001" and grid[10][5:7] == ["mp", "-"]
    assert all(r[2] is None and r[4] is None for r in grid)
    assert grid[0][14] == "trial 1"


def test_update_phase_metrics_arms_coord_band_dropped_when_picks_differ_per_dataset(tmp_path, monkeypatch) -> None:
    # an arms/ row's best coord is picked per dataset: while every arm's picks agree across its datasets (hp
    # lo and mp hi, on cub and leps alike) the arms workbook carries the Coord Overrides band off that coord's
    # config; once some arm's picks differ (leps's hp/hi trial rescored so hi wins there) the workbook has a
    # row with no single coord config to show, and the band is dropped -- the Arm Overrides band stays
    coords = {"lo": 1.0e-5, "hi": 1.0e-4}
    for arm, bases in (("hp", (("lo", 0.50), ("hi", 0.40))), ("mp", (("lo", 0.40), ("hi", 0.50)))):
        for dataset in ("cub", "leps"):
            for coord, base in bases:
                dpath_coord = _dpath_coord(tmp_path, dataset, arm, coord)
                dpath_selected = dpath_coord / "_trial" / "1" / "eval" / "sel"
                dpath_selected.mkdir(parents=True)
                _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
                (dpath_coord / "overrides.json").write_text(json.dumps({"arm": {"loss.loss1.targ": arm}, "coord": {"lr.init": coords[coord]}}))
                (dpath_coord / "config.json").write_text(json.dumps({"loss": {"loss1": {"targ": arm}}, "lr": {"init": coords[coord]}}))
    _write_meta(tmp_path, ["hp", "mp"], ["lo", "hi"], ["cub", "leps"])
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    fpath_arms = _fpath_wb(tmp_path, "arms")

    report.update_phase_metrics(_EVAL_REGIMES, _stats(overrides=True))
    grid = [[c.value for c in r] for r in load_workbook(fpath_arms).active.iter_rows()]
    i = next(r for r, row in enumerate(grid) if row[0] == "Arm Overrides")
    assert grid[i][2] == "Coord Overrides" and grid[i][4] == "Mean"
    assert grid[i + 1][:3] == ["loss.loss1.targ", None, "lr.init"]
    assert grid[i + 2][:3] == ["hp", None, "1e-05"] and grid[i + 2][4:6] == ["hp", "-"]
    assert grid[i + 3][:3] == ["mp", None, "0.0001"] and grid[i + 3][4:6] == ["mp", "-"]

    _write_regime_metrics(_dpath_coord(tmp_path, "leps", "hp", "hi") / "_trial" / "1" / "eval" / "sel", _scores_regime(_comp(0.60)))
    report.update_phase_metrics(_EVAL_REGIMES, _stats(overrides=True))
    grid = [[c.value for c in r] for r in load_workbook(fpath_arms).active.iter_rows()]
    assert not any(v == "Coord Overrides" for r in grid for v in r)
    i = next(r for r, row in enumerate(grid) if row[0] == "Arm Overrides")
    assert grid[i][2] == "Mean"
    assert grid[i + 1][:3] == ["loss.loss1.targ", None, "Arm"]
    assert grid[i + 2][:4] == ["hp", None, "hp", "-"]
    assert grid[i + 3][:4] == ["mp", None, "mp", "-"]
    # its per-dataset tables still name each pick: hp at hi on leps, lo on cub
    assert ["hp", "hi (1)"] in [r[2:4] for r in grid] and ["hp", "lo (1)"] in [r[2:4] for r in grid]


def test_update_phase_metrics_overrides_all_uniform_omits_bands(tmp_path, monkeypatch) -> None:
    # every overridden param resolves to the same value for every row -> no column survives on either
    # side, so both bands are omitted entirely and the score blocks sit leftmost
    for arm, base in (("hp", 0.50), ("mp", 0.40)):
        dpath_coord = _dpath_coord(tmp_path, "cub", arm, "c0")
        dpath_selected = dpath_coord / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(base)))
        (dpath_coord / "overrides.json").write_text(json.dumps({"arm": {"loss.loss1.targ": "mp"}, "coord": {"lr.init": 1.0e-5}}))
        (dpath_coord / "config.json").write_text(json.dumps({"loss": {"loss1": {"targ": "mp"}}, "lr": {"init": 1.0e-5}}))
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(overrides=True))

    for kind in ("armcoords", "arms"):
        wb = load_workbook(_fpath_wb(tmp_path, kind))
        grid = [[c.value for c in r] for r in wb.active.iter_rows()]
        assert not any(v in ("Arm Overrides", "Coord Overrides") for r in grid for v in r)
        assert grid[2][0] == "CUB"  # score blocks leftmost: no band, no separator column


def test_update_phase_metrics_arms_workbook_picks_best_coord_per_dataset(tmp_path, monkeypatch) -> None:
    # the arms workbooks show each arm at its best coord PER DATASET (highest across-trial mean
    # Global mAP): on cub a's c0 (60 > 40), on leps a's c1 (30 > 20). The Mean
    # table then averages those per-dataset bests (45.00), the trial blocks carry the best coord's
    # trial, the accuracy sheet shows the mAP-picked coord's acc (not the best acc), and the hardware
    # sheet reads the best coords' trials and sums their coord_metadata crash counts (cub c0: 1 ram,
    # leps c1: 2 vram).
    vals = {  # (dataset, coord) -> (map all, acc i2t), arm 'a' throughout
        ("cub", "c0"): (0.60, 0.20), ("cub", "c1"): (0.40, 0.80),
        ("leps", "c0"): (0.20, 0.70), ("leps", "c1"): (0.30, 0.10),
    }
    trial_t = {("cub", "c0"): "100.00", ("cub", "c1"): "200.00", ("leps", "c0"): "300.00", ("leps", "c1"): "400.00"}
    crashes = {
        ("cub", "c0"): {"ram": 1, "vram": 0, "other": 0}, ("cub", "c1"): {"ram": 5, "vram": 5, "other": 5},
        ("leps", "c0"): {"ram": 7, "vram": 7, "other": 7}, ("leps", "c1"): {"ram": 0, "vram": 2, "other": 0},
    }
    for (dataset, coord), (global_v, acc_v) in vals.items():
        dpath_coord = _dpath_coord(tmp_path, dataset, "a", coord)
        dpath_selected = dpath_coord / "_trial" / "1" / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_full_comp(global_v, acc_v)))
        (dpath_coord / "_trial" / "1" / "trial_metadata.json").write_text(json.dumps({
            "runtime": {"train": {"mean": "1.00"}, "eval": {"mean": "1.00"}, "trial": trial_t[(dataset, coord)]},
            "memory": {"ram": "1.0/128.0 GB", "vram": "1.0/178.4 GB"},
            "killed": False,
            "chkpt": {"sel": 1, "best": 1},
        }))
        (dpath_coord / "coord_metadata.json").write_text(json.dumps({"n_crashes": crashes[(dataset, coord)]}))
    _write_meta(tmp_path, ["a"], ["c0", "c1"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats())

    # every table's 'Coord' key cell names the dataset's pick (the Mean table's shows '-': per dataset)
    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    grid = [[c.value for c in r] for r in wb.active.iter_rows()]
    assert grid[3][:3] == ["Arm", "Coord", "Global"]
    assert grid[4][:3] == ["a", "c0 (1)", "60.00"]   # CUB: c0
    assert grid[8][:3] == ["a", "c1 (1)", "30.00"]   # Lepidoptera: c1
    assert grid[12][:3] == ["a", "-", "45.00"]       # Mean of the per-dataset bests
    assert grid[4][9:12] == ["a", "c0", "60.00"] and grid[8][9:12] == ["a", "c1", "30.00"]  # trial 1 block
    agrid = [[c.value for c in r] for r in wb["Acc"].iter_rows()]
    assert agrid[4][:3] == ["a", "c0 (1)", "20.00"] and agrid[8][:3] == ["a", "c1 (1)", "10.00"]  # the mAP-picked coords' acc
    hgrid = [[c.value for c in r] for r in wb["HW"].iter_rows()]
    assert hgrid[4][:3] == ["a", "c0 (1)", "100"]    # cub c0's trial
    assert hgrid[8][:3] == ["a", "c1 (1)", "400"]    # leps c1's trial
    assert hgrid[12][:3] == ["a", "-", "250"]
    assert hgrid[12][7:10] == ["1", "2", "0"]        # crash totals: cub c0's + leps c1's
    # the armcoords workbook keeps every coord as its own row, so nothing is picked there
    grid = [[c.value for c in r] for r in load_workbook(_fpath_wb(tmp_path, "armcoords")).active.iter_rows()]
    assert grid[4][:3] == ["a", "c0 (1)", "60.00"] and grid[5][:3] == ["a", "c1 (1)", "40.00"]


def test_update_phase_metrics_hw_sheet(tmp_path, monkeypatch) -> None:
    # the always-on 3rd sheet, "HW", mirrors the score sheets' layout (study
    # banner, per-dataset tables + Mean table, per-trial blocks, overrides bands, mAP-sheet row order)
    # with per-trial readings from trial_metadata.json as columns, meaned over the same trials as the
    # score tables, rounded to the nearest int. Dataset tables mean that dataset's completed trials
    # ("ARM (n)" labels, "-" row where an arm has none), trial-block tables carry that trial's single
    # trial, and the Mean table means the per-dataset trial means across datasets -- hp's cub trial
    # times (100.4, 200.4) mean to 150.4, then with leps's 350.0 -> 250.2 -> "250" (a pooled per-trial
    # mean would give 217: the two-level aggregation matters) -- plus the Total Crashes RAM/VRAM/Other
    # columns (Mean table only, crash totals don't decompose per dataset/trial) summed over the
    # per-dataset coord_metadata.json n_crashes (per-row totals across trials + datasets). Hardware
    # cells get no winner-bold/heatmap styling despite bold-high/heatmap on; the score sheets carry no
    # hardware tables.
    hw_vals = {  # (arm, dataset, trial) -> (trial runtime, train mean, eval mean, ram, vram)
        ("hp", "cub", "1"): ("100.40", "10.10", "5.10", "100.2/128.0 GB", "20.2/178.4 GB"),
        ("hp", "cub", "2"): ("200.40", "20.10", "7.10", "110.2/128.0 GB", "24.2/178.4 GB"),
        ("hp", "leps", "1"): ("350.00", "30.10", "9.10", "120.2/128.0 GB", "30.2/178.4 GB"),
        ("mp", "cub", "1"): ("63.49", "7.70", "6.49", "117.2/128.0 GB", "26.3/178.4 GB"),
    }
    for (arm, dataset, trial), (trial_t, train_t, eval_t, ram, vram) in hw_vals.items():
        dpath_trial = _dpath_coord(tmp_path, dataset, arm, "c0") / "_trial" / trial
        dpath_selected = dpath_trial / "eval" / "sel"
        dpath_selected.mkdir(parents=True)
        _write_regime_metrics(dpath_selected, _scores_regime(_comp(0.50)))
        (dpath_trial / "trial_metadata.json").write_text(json.dumps({
            "runtime": {"train": {"mean": train_t}, "eval": {"mean": eval_t}, "trial": trial_t},
            "memory": {"ram": ram, "vram": vram},
            "killed": False,
            "chkpt": {"sel": 1, "best": 1},
        }))
    # the per-dataset coord files: overrides/config identical across a coord's datasets, the
    # crash counters per dataset (hp's 2/1/0 total is split across cub and leps)
    for arm, dataset, overrides, meta, crashes in (
        ("hp", "cub", {"loss.blend.lambda": 0.3}, {"loss": {"blend": {"lambda": 0.3}}}, {"ram": 1, "vram": 1, "other": 0}),
        ("hp", "leps", {"loss.blend.lambda": 0.3}, {"loss": {"blend": {"lambda": 0.3}}}, {"ram": 1, "vram": 0, "other": 0}),
        ("mp", "cub", {"loss.loss1.targ": "mp"}, {"loss": {"loss1": {"targ": "mp"}}}, {"ram": 0, "vram": 0, "other": 3}),
    ):
        dpath_coord = _dpath_coord(tmp_path, dataset, arm, "c0")
        (dpath_coord / "overrides.json").write_text(json.dumps({"arm": overrides, "coord": {}}))
        (dpath_coord / "config.json").write_text(json.dumps({**meta}))
        (dpath_coord / "coord_metadata.json").write_text(json.dumps({"n_crashes": crashes}))
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_phase_metrics(_EVAL_REGIMES, _stats(bold_high=True, heatmap=True, overrides=True))

    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    assert wb.sheetnames == ["mAP", "Acc", "scale", "logscale", "HW"]
    assert wb["scale"].cell(row=5, column=3).fill.patternType is None  # heatmap=True, but a scale is not a score
    ws = wb["HW"]
    grid = [[c.value for c in r] for r in ws.iter_rows()]
    merged = {str(m) for m in ws.merged_cells.ranges}
    # overrides band at A..B + separator C; aggregate block at D -- dataset tables 7 wide (D..J),
    # the Mean table 10 (D..M, crash columns appended), so the block spans D..M and trial 1 starts
    # one separator later at O
    assert grid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; mean ± std)"
    assert grid[12][0] == "Arm Overrides"
    assert "A13:B13" in merged
    assert grid[13][:2] == ["loss.blend.lambda", "loss.loss1.targ"]
    assert grid[14][:2] == ["0.3", "-"]
    assert grid[15][:2] == ["-", "mp"]
    # CUB table: merged title banner, Arm + Coord (the dataset's pick) + hw header, 'COORD (n)'
    # labels; hp means its 2 cub trials, mp its 1
    assert grid[2][3] == "CUB"
    assert "D3:J3" in merged
    assert grid[3][3:10] == ["Arm", "Coord", "Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM"]
    assert grid[4][3:10] == ["hp", "c0 (2)", "150", "15", "6", "105", "22"]
    assert grid[5][3:10] == ["mp", "c0 (1)", "63", "8", "6", "117", "26"]
    # Lepidoptera table: hp's single trial passes through; mp has no leps trials -> "-" row, no pick
    assert grid[7][3] == "Lepidoptera"
    assert grid[9][3:10] == ["hp", "c0 (1)", "350", "30", "9", "120", "30"]
    assert grid[10][3:10] == ["mp", "- (0)", "-", "-", "-", "-", "-"]
    # Mean table: cross-dataset means of the per-dataset trial means + the crash-total columns
    # (the pick is per dataset: '-' in its Coord column)
    assert grid[12][3] == "Mean"
    assert "D13:M13" in merged
    assert grid[13][3:13] == ["Arm", "Coord", "Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM",
                              "Total Crashes RAM", "Total Crashes VRAM", "Total Crashes Other"]
    assert grid[14][3:13] == ["hp", "-", "250", "23", "8", "113", "26", "2", "1", "0"]
    # mp: single cub trial, values pass straight through the two-level mean before rounding
    assert grid[15][3:13] == ["mp", "-", "63", "8", "6", "117", "26", "0", "0", "3"]
    # trial blocks: per-dataset tables only (no Mean), plain labels; trial 1 at O..U, trial 2 at W..AC
    assert grid[0][14] == "trial 1"
    assert grid[0][22] == "trial 2"
    assert grid[2][14] == "CUB"
    assert grid[4][14:21] == ["hp", "c0", "100", "10", "5", "100", "20"]   # trial 1 CUB, hp's trial 1 alone
    assert grid[5][14:21] == ["mp", "c0", "63", "8", "6", "117", "26"]     # mp's only trial
    assert grid[9][14:21] == ["hp", "c0", "350", "30", "9", "120", "30"]   # trial 1 Lepidoptera
    assert grid[10][14:21] == ["mp", "-", "-", "-", "-", "-", "-"]         # mp: no leps trial
    assert grid[12][14] is None  # no Mean table in trial blocks
    assert grid[4][22:29] == ["hp", "c0", "200", "20", "7", "110", "24"]   # trial 2 CUB, hp's trial 2 alone
    assert grid[5][22:29] == ["mp", "c0", "-", "-", "-", "-", "-"]         # mp has no trial 2 (its cub pick still named)
    # separator columns between the band and blocks stay empty
    assert all(r[2] is None and r[13] is None and r[21] is None for r in grid)
    # header + key cells styled like the score sheets' (key cells left-aligned); value
    # cells get no winner-bold/heatmap styling despite bold-high/heatmap on
    assert ws.cell(row=4, column=6).font.bold is True
    assert ws.cell(row=4, column=6).fill.fgColor.rgb[-6:] == "EAEAEA"
    assert ws.cell(row=5, column=4).font.bold is True
    assert ws.cell(row=5, column=4).alignment.horizontal == "left"
    assert ws.cell(row=5, column=5).font.bold is True  # "c0 (2)": a key cell
    assert ws.cell(row=5, column=5).alignment.horizontal == "left"
    assert ws.cell(row=6, column=6).font.bold is not True  # hp's 150 would be the Time Trial "winner"
    assert ws.cell(row=5, column=6).font.bold is not True
    assert ws.cell(row=5, column=6).fill.patternType is None
    # the score sheets carry no hardware tables; their overrides bands stay leftmost
    for sheet in ("mAP", "Acc"):
        sgrid = [[c.value for c in r] for r in wb[sheet].iter_rows()]
        assert sgrid[12][0] == "Arm Overrides"
        assert sgrid[12][3] == "Mean"
        assert not any(v in ("HW", "Time Trial") for r in sgrid for v in r)
    # the armcoords workbook's crash totals are per (arm, coord) row -- the same sums here, one key column over
    hgrid = [[c.value for c in r] for r in load_workbook(_fpath_wb(tmp_path, "armcoords"))["HW"].iter_rows()]
    assert hgrid[14][3:5] == ["hp", "c0"] and hgrid[14][10:13] == ["2", "1", "0"]
    assert hgrid[15][3:5] == ["mp", "c0"] and hgrid[15][10:13] == ["0", "0", "3"]


def _write_test_scores(dpath_trial, scores_regime, chkpt, macro=None) -> None:
    """A test-scored trial's per-regime score files (_trial/TRIAL_IDX/eval/sel/ scores.json + secondary/scores_REGIME.json), the shape test.py
    writes: the regime's scores subtree, the same one standing in for both standard regimes (and `macro` for the macro
    ones); plus the coord's config.json copy carrying `chkpt` as chkpt_stop (the saved checkpoint index the tables show)."""
    macro = scores_regime if macro is None else macro
    for regime_key, scores_regime in (("native", scores_regime), ("native-macro", macro), ("joint", scores_regime), ("joint-macro", macro)):
        _scores_file(dpath_trial / "eval" / "sel", regime_key).write_text(json.dumps(scores_regime))
    (dpath_trial.parents[1] / "config.json").write_text(json.dumps({"chkpt-stop": chkpt}))


def test_update_test_stats_writes_stacked_tables_with_chkpt_column(tmp_path, monkeypatch) -> None:
    # one workbook per eval regime under <test dir>/phase_summary/arms/ (CAMP_STUDY_test-arms.xlsx,
    # secondary/CAMP_STUDY_test-arms_REGIME.xlsx), laid out like the study
    # armcoords workbooks -- score sheets of stacked per-dataset tables + Mean table + per-trial
    # blocks -- but with a third 'Chkpt' key column (the combo's saved-checkpoint index) and no
    # 'HW' sheet. hp/c0 has 2 scored cub trials (chkpt 7) and none in leps (blank
    # row, '-' chkpt); mp has none anywhere -> no rows. The Mean table shows '-' for chkpt (a
    # per-dataset value).
    for trial, base in (("1", 0.50), ("2", 0.60)):
        _write_test_scores(_dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / trial, _scores_regime(_comp(base)), 7)
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_test_stats(_EVAL_REGIMES, _stats())

    for regime_key in _REGIME_KEYS:
        assert report.fpath_workbook(tmp_path, "arms", regime_key).exists()
    wb = load_workbook(_fpath_wb(tmp_path, "arms"))
    assert wb.sheetnames == ["mAP", "Acc"]  # no hardware sheet: test runs no training
    ws = wb.active
    grid = [[c.value for c in row] for row in ws.iter_rows()]
    assert grid[0][0] == f"{paths['root'].parent.name} - {tmp_path.parents[3].name}/{tmp_path.parents[1].name} (Native; test; mean ± std)"
    assert grid[2][0] == "CUB"
    assert grid[3][:9] == ["Arm", "Coord", "Chkpt", "Global", "ID", "OOD", "I2T", "I2I", "T2I"]
    assert grid[4][:4] == ["hp", "c0 (2)", "7", "55.00 ± 7.071"]
    assert grid[6][0] == "Lepidoptera"
    assert grid[8][:4] == ["hp", "c0 (0)", "-", "-"]  # no leps trials: blank row, no chkpt either
    assert grid[10][0] == "Mean"
    assert grid[12][:9] == ["hp", "c0", "-", "55.00", "57.00", "56.00", "58.00", "59.00", "60.00"]
    assert not any(v in ("mp", "mp (0)") for r in grid for v in r)  # no completed trials anywhere -> no rows
    # the chkpt cell is a key column: header-styled (bold, grey, left-aligned), never score-styled
    assert ws.cell(row=5, column=3).font.bold is True
    assert ws.cell(row=5, column=3).fill.fgColor.rgb[-6:] == "EAEAEA"
    assert ws.cell(row=5, column=3).alignment.horizontal == "left"
    # per-trial blocks one separator past the 9-wide aggregate block, chkpt carried (same value per trial)
    assert grid[0][10] == "trial 1"
    assert grid[0][20] == "trial 2"
    assert grid[2][10] == "CUB"
    assert grid[4][10:19] == ["hp", "c0", "7", "50.00", "52.00", "51.00", "53.00", "54.00", "55.00"]
    assert grid[8][10:13] == ["hp", "c0", "-"]  # trial 1 leps: no trial
    assert grid[4][20:24] == ["hp", "c0", "7", "60.00"]
    assert all(r[9] is None and r[19] is None for r in grid)  # separator columns stay empty
    assert not any(r[10] == "Mean" for r in grid)  # trial blocks have no Mean table
    # accuracy sheet: same layout over the single I2T column (4-wide tables, trial 1 block at col F)
    agrid = [[c.value for c in row] for row in wb["Acc"].iter_rows()]
    assert agrid[3][:4] == ["Arm", "Coord", "Chkpt", "I2T"]
    assert agrid[4][:4] == ["hp", "c0 (2)", "7", "61.00 ± 7.071"]
    assert agrid[12][:4] == ["hp", "c0", "-", "61.00"]
    assert agrid[0][5] == "trial 1"
    assert agrid[4][5:9] == ["hp", "c0", "7", "56.00"]


def test_update_test_stats_writes_dataset_pngs(tmp_path, monkeypatch) -> None:
    # alongside the workbooks, per-dataset score tables like the phase's dataset_summary/ ones: one
    # ('Arm', 'Coord') row per arm with scored trials in the dataset, no convergence plot (test scores one
    # checkpoint); a dataset with no scored trials (leps) gets none
    for trial, base in (("1", 0.50), ("2", 0.60)):
        _write_test_scores(_dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / trial, _scores_regime(_comp(base)), 7)
    _write_test_scores(_dpath_coord(tmp_path, "cub", "mp", "c1") / "_trial" / "1", _scores_regime(_comp(0.40)), 4)
    _write_meta(tmp_path, None, None, None, matrix={dataset: {"hp": ["c0"], "mp": ["c1"]} for dataset in ("cub", "leps")})

    grids = []
    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)
    monkeypatch.setattr(report, "_render_stats_table", lambda grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi: grids.append((fpath, grid)))
    monkeypatch.setattr(report, "_plot_convergence", lambda *a: pytest.fail("test tables have no convergence plot"))

    report.update_test_stats(_EVAL_REGIMES, _stats(ordered=True))

    dpath_perf = tmp_path / "_dataset" / "cub" / "dataset_summary" / "performance"
    assert sorted(fpath for fpath, _ in grids) == sorted(regime_path(dpath_perf, regime_key, "scores", ".png")
                                                          for regime_key in _REGIME_KEYS)
    assert _captured(grids, "dataset_summary", "performance") == [
        ["Arm", "Coord", *_MAP_LABELS],
        ["hp", "c0 (2)", "55.00 ± 7.071", "57.00 ± 7.071", "56.00 ± 7.071", "58.00 ± 7.071", "59.00 ± 7.071", "60.00 ± 7.071"],
        ["mp", "c1 (1)", "40.00", "42.00", "41.00", "43.00", "44.00", "45.00"],
    ]
    assert not (tmp_path / "_dataset" / "leps").exists()


def test_update_test_stats_chkpt_per_dataset(tmp_path, monkeypatch) -> None:
    # a coord's refine-selected checkpoint differs per dataset, so each dataset table (aggregate and
    # trial blocks alike) carries its own value; the cross-dataset Mean table has no single one -> '-'
    _write_test_scores(_dpath_coord(tmp_path, "cub", "hp", "c0") / "_trial" / "1", _scores_regime(_comp(0.50)), 3)
    _write_test_scores(_dpath_coord(tmp_path, "leps", "hp", "c0") / "_trial" / "1", _scores_regime(_comp(0.60)), 9)
    _write_meta(tmp_path, ["hp"], ["c0"], ["cub", "leps"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_test_stats(_EVAL_REGIMES, _stats())

    grid = [[c.value for c in row] for row in load_workbook(_fpath_wb(tmp_path, "arms")).active.iter_rows()]
    assert grid[2][0] == "CUB"
    assert grid[4][:4] == ["hp", "c0 (1)", "3", "50.00"]
    assert grid[6][0] == "Lepidoptera"
    assert grid[8][:4] == ["hp", "c0 (1)", "9", "60.00"]
    assert grid[10][0] == "Mean"
    assert grid[12][:4] == ["hp", "c0", "-", "55.00"]
    assert grid[4][10:13] == ["hp", "c0", "3"] and grid[8][10:13] == ["hp", "c0", "9"]  # trial 1 block


def test_update_test_stats_overrides_bands(tmp_path, monkeypatch) -> None:
    # overrides=True renders the Arm/Coord Overrides bands from the test tree's config.json /
    # overrides.json copies, exactly like the phase workbooks: one column per differing declared
    # param, aligned with the aggregate Mean table's rows, score blocks shifted right past them
    for arm, targ, base in (("hp", "phylo", 0.50), ("mp", "mp", 0.40)):
        dpath_coord = _dpath_coord(tmp_path, "cub", arm, "c0")
        _write_test_scores(dpath_coord / "_trial" / "1", _scores_regime(_comp(base)), 5)
        (dpath_coord / "overrides.json").write_text(json.dumps({"arm": {"loss.loss1.targ": targ}, "coord": {"lr.init": 1.0e-5}}))
        (dpath_coord / "config.json").write_text(json.dumps({"loss": {"loss1": {"targ": targ}}, "lr": {"init": 1.0e-5}, "chkpt-stop": 5}))
    _write_meta(tmp_path, ["hp", "mp"], ["c0"], ["cub"])

    monkeypatch.setattr(ArtifactManager, "dpath_phase", tmp_path)

    report.update_test_stats(_EVAL_REGIMES, _stats(overrides=True))

    grid = [[c.value for c in row] for row in load_workbook(_fpath_wb(tmp_path, "arms")).active.iter_rows()]
    # the arm band's one differing param at col A + separator B; lr.init is uniform -> the coord
    # band is omitted; score blocks start at C, band rows aligned with the Mean banner (row 8)
    assert grid[2][2] == "CUB"
    assert grid[3][2:6] == ["Arm", "Coord", "Chkpt", "Global"]
    assert grid[4][2:6] == ["hp", "c0 (1)", "5", "50.00"]
    assert grid[5][2:6] == ["mp", "c0 (1)", "5", "40.00"]
    assert grid[7][0] == "Arm Overrides" and grid[7][2] == "Mean"
    assert grid[8][0] == "loss.loss1.targ" and grid[8][2:5] == ["Arm", "Coord", "Chkpt"]
    assert grid[9][0] == "phylo" and grid[9][2:5] == ["hp", "c0", "-"]
    assert grid[10][0] == "mp" and grid[10][2:5] == ["mp", "c0", "-"]
    assert not any(v == "Coord Overrides" for r in grid for v in r)
    assert all(r[1] is None for r in grid)  # band separator column stays empty


def test_fold_hist_columns_halves_on_overflow() -> None:
    # one histogram per batch, folded to at most `threshold` columns: the group size is the smallest
    # power of two that fits, so the strip halves (1 -> 2 -> 4 batches per column) as batches pile up
    cols = [[float(i), float(i) + 1] for i in range(10)]  # 2 "bins" per column, values track the index

    grid, stride = report._fold_hist_columns(cols, 16)  # under budget -> untouched
    assert stride == 1
    assert grid.tolist() == cols

    grid, stride = report._fold_hist_columns(cols, 5)  # 10 > 5 -> pairs averaged, 5 columns
    assert stride == 2
    assert grid.tolist() == [[0.5, 1.5], [2.5, 3.5], [4.5, 5.5], [6.5, 7.5], [8.5, 9.5]]

    grid, stride = report._fold_hist_columns(cols, 4)  # 10//2=5 still over -> groups of 4
    assert stride == 4
    # only FULL groups: batches 0-3 and 4-7; the trailing 8, 9 are dropped, not drawn as a
    # 2-batch column sitting next to 4-batch ones
    assert grid.tolist() == [[1.5, 2.5], [5.5, 6.5]]


def test_fold_hist_columns_stride_is_smallest_power_of_two_that_fits() -> None:
    import math as _math
    for n_batches in (129, 200, 512, 1000):
        cols = [[1.0] * 10 for _ in range(n_batches)]
        grid, stride = report._fold_hist_columns(cols, 128)
        assert stride & (stride - 1) == 0  # power of two
        assert len(grid) == n_batches // stride <= 128
        assert n_batches // (stride // 2) > 128  # one step smaller would overflow
        assert n_batches - len(grid) * stride < stride  # at most one partial group dropped
        assert grid.shape[1] == 10  # bins preserved


def test_optim_figure_stacks_the_loss_grad_and_step_norms_over_lr(tmp_path, monkeypatch) -> None:
    # optim.png: the loss and LR panels always, the whole-model gradient norm and ||delta theta|| between them
    # where their batch-diagnostics components recorded a series
    n = 4
    keys = ["var_penalty", "decorr_penalty", "grad_norm_model", "delta_norm_model", "loss_train", "loss_raw_train", "lr"]
    data_epoch = {**{key: [] for key in keys}, "loss_train": [1.0] * n, "lr": [1e-4] * n}
    seen = {}

    def finish(fig, axes, axes_hist, *args, **kwargs):
        seen["panels"] = [ax.get_ylabel() for ax in axes]
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    plot = lambda: report.plot_optim_curves(data_epoch, {}, list(range(n)), [], tmp_path, False, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150,
                                            plot_title="t", output_filename="x.png")
    plot()
    assert seen["panels"] == [r"$\mathcal{L}$", "η"]
    data_epoch["grad_norm_model"] = [0.5] * n
    data_epoch["delta_norm_model"] = [0.1] * n
    plot()
    assert seen["panels"] == [r"$\mathcal{L}$", r"$\|\nabla_{\theta}\mathcal{L}\|$", r"$\|\Delta\theta\|$", "η"]


def test_optim_figure_draws_a_recorded_variance_penalty_under_the_loss_zero_batches_included(tmp_path, monkeypatch) -> None:
    # optim.png under loss.vicreg.var: the penalty's series (recorded only while the penalty is on: per batch, the
    # [image, text] modalities' unweighted values) gets its own panel directly under the loss panel carrying it -- a
    # line for each modality's value, and those two alone. The penalty is a hinge, at exactly zero once every
    # dimension clears its threshold -- and those batches are drawn like any other, on an axis that starts at zero
    n = 4
    keys = ["var_penalty", "decorr_penalty", "grad_norm_model", "delta_norm_model", "loss_train", "loss_raw_train", "lr"]
    data_epoch = {**{key: [] for key in keys}, "loss_train": [1.0] * n, "lr": [1e-4] * n, "grad_norm_model": [0.5] * n,
                  "var_penalty": [[0.25, 0.5], [0.0, 0.125], [0.0, 0.0], [0.0, 0.0]]}
    seen = {}

    def finish(fig, axes, axes_hist, legend_handles, *args, **kwargs):
        seen["axes"] = {ax.get_ylabel(): ax for ax in axes}
        seen["legends"] = {ax.get_ylabel(): [handle.get_label() for handle in handles] for ax, handles in legend_handles.items()}
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    report.plot_optim_curves(data_epoch, {}, list(range(n)), [], tmp_path, False, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150,
                             plot_title="t", output_filename="x.png")

    assert list(seen["axes"]) == [r"$\mathcal{L}$", "Var. Penalty", r"$\|\nabla_{\theta}\mathcal{L}\|$", "η"]
    ax = seen["axes"]["Var. Penalty"]
    curves = {line.get_label(): list(line.get_ydata()) for line in ax.get_lines()}
    assert curves == {"Image": [0.25, 0.0, 0.0, 0.0], "Text": [0.5, 0.125, 0.0, 0.0]}
    assert seen["legends"]["Var. Penalty"] == ["Image", "Text"]
    low, high = ax.get_ylim()
    assert low == 0.0 and high >= 0.5


def test_optim_figure_draws_a_recorded_decorrelation_penalty_over_its_dashed_isotropic_reference(tmp_path, monkeypatch) -> None:
    # optim.png under loss.vicreg.decorr: the penalty's series (recorded only while the penalty is on: per batch, the
    # [image, text] modalities' unweighted values and the isotropic reference they read against) gets its own panel
    # directly under the variance penalty's -- a solid line per modality over the dashed reference, on an axis that
    # starts at zero
    n = 4
    keys = ["var_penalty", "decorr_penalty", "grad_norm_model", "delta_norm_model", "loss_train", "loss_raw_train", "lr"]
    data_epoch = {**{key: [] for key in keys}, "loss_train": [1.0] * n, "lr": [1e-4] * n, "grad_norm_model": [0.5] * n,
                  "var_penalty": [[0.25, 0.5]] * n,
                  "decorr_penalty": [[3.0, 1.5, 0.5], [2.0, 1.25, 0.5], [1.0, 0.75, 0.5], [0.75, 0.625, 0.5]]}
    seen = {}

    def finish(fig, axes, axes_hist, legend_handles, *args, **kwargs):
        seen["axes"] = {ax.get_ylabel(): ax for ax in axes}
        seen["legends"] = {ax.get_ylabel(): [handle.get_label() for handle in handles] for ax, handles in legend_handles.items()}
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    report.plot_optim_curves(data_epoch, {}, list(range(n)), [], tmp_path, False, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150,
                             plot_title="t", output_filename="x.png")

    assert list(seen["axes"]) == [r"$\mathcal{L}$", "Var. Penalty", "Decorr. Penalty", r"$\|\nabla_{\theta}\mathcal{L}\|$", "η"]
    ax = seen["axes"]["Decorr. Penalty"]
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert {label: list(line.get_ydata()) for label, line in lines.items()} == {
        "Image": [3.0, 2.0, 1.0, 0.75], "Text": [1.5, 1.25, 0.75, 0.625], "Isotropic": [0.5] * n}
    assert {label: line.get_linestyle() for label, line in lines.items()} == {"Image": "-", "Text": "-", "Isotropic": "--"}
    assert seen["legends"]["Decorr. Penalty"] == ["Image", "Text", "Isotropic"]
    low, high = ax.get_ylim()
    assert low == 0.0 and high >= 3.0


def test_sim_targ_figure_closes_on_the_s_q_panels_and_skips_an_unrecorded_trial(tmp_path, monkeypatch) -> None:
    # sim_targ_train.png: the mean hard-pair margins, then S Stats over the S Hist. strip filling its point stats
    # in, then Q Hist. closing the figure (the bottom panel carrying the epoch axis). S Hist. bins the cosine's
    # [-1, 1] (S Stats' own axis), Q Hist. the targets' [0, 1] -- drawn for a hard 0/1 target like any other
    n, bins = 4, 8
    keys = ["grad_sum_sim", "sim_hist", "targ_hist", "p_hist", "sim_margin_i2t", "sim_margin_t2i", "sim_margin",
            *(f"sim_{stat}" for stat in ("min", "max", "mean"))]
    hard = [[0.9] + [0.0] * (bins - 2) + [0.1]] * n  # an sp / mp indicator: the two end bins
    data_epoch = {**{key: [] for key in keys}, "sim_margin": [[0.1]] * n, "sim_hist": [[1.0 / bins] * bins] * n,
                  "targ_hist": hard,
                  **{f"sim_{stat}": [val] * n for stat, val in (("min", -0.4), ("max", 0.9), ("mean", 0.1))}}
    seen = {}

    def finish(fig, axes, axes_hist, *args, **kwargs):
        seen["panels"] = [(ax.get_ylabel(), ax.get_ylim(), ax in axes_hist) for ax in axes]
        seen["mesh"] = {ax.get_ylabel(): ax.collections[0].get_array().reshape(bins, n) for ax in axes_hist}
        seen["xlabel"] = axes[-1].get_xlabel()
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    x = list(range(n))
    plot = lambda data: report.plot_sim_targ_curves(data, x, lambda cols: report._train_hist_columns(cols, x), tmp_path,
                                                    10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150, {"kappas": [0.0], "multimodal": False},
                                                    plot_title="t", output_filename="x.png")
    plot(data_epoch)
    assert [(label, is_hist) for label, _, is_hist in seen["panels"]] == [
        (r"$\overline{\Delta S}_{\kappa}$", False), ("S Stats", False), ("S Hist.", True), ("Q Hist.", True)]
    assert seen["xlabel"] == "Epochs"
    ylims = {label: ylim for label, ylim, _ in seen["panels"]}
    assert ylims["S Stats"] == ylims["S Hist."] == (-1.0, 1.0) and ylims["Q Hist."] == (0.0, 1.0)
    assert seen["mesh"]["Q Hist."][:, 0].tolist() == hard[0]  # bottom bin to top, one column per batch

    # a BCE-family loss records the predicted pair probabilities too: P Hist., directly above the Q Hist. it
    # reads against, on the same [0, 1] axis; the sim-grad sums (sim-grad-sums) open the figure
    data_epoch["p_hist"] = [[1.0 / bins] * bins] * n
    data_epoch["grad_sum_sim"] = [0.0] * n
    plot(data_epoch)
    assert [(label, is_hist) for label, _, is_hist in seen["panels"]] == [
        (r"$\sum \nabla_S \mathcal{L}$", False), (r"$\overline{\Delta S}_{\kappa}$", False), ("S Stats", False),
        ("S Hist.", True), ("P Hist.", True), ("Q Hist.", True)]
    assert {label: ylim for label, ylim, _ in seen["panels"]}["P Hist."] == (0.0, 1.0)

    # a trial recording none of the series (the diagnostics off) gets no figure at all
    seen.clear()
    plot({key: [] for key in keys})
    assert not seen and not (tmp_path / "x.png").exists()


def test_sim_targ_val_figure_centres_each_eval_in_its_own_column(tmp_path, monkeypatch) -> None:
    # sim_targ_val_<partition>.png: the evals' chunk-averaged stats (an InfoNCE trial's: no p_hist key at all), one
    # point per eval on unmarked lines, the strips one column per eval spanning the midpoints to its neighbours -- the
    # end columns half-width, so the strip runs from the base eval's epoch 0 to the final eval's epoch like the train
    # strips; an unrecorded partition (None at every eval) is the caller's to skip
    n, bins = 3, 4
    x = [0.0, 1.0, 2.0]
    data = {"grad_sum_sim": [0.0] * n, "sim_margin_i2t": [[0.1]] * n, "sim_margin_t2i": [[0.1]] * n, "sim_margin": [[0.1]] * n,
            "sim_hist": [[0.25] * bins] * n, "targ_hist": [[0.5, 0.0, 0.0, 0.5]] * n,
            **{f"{prefix}_{stat}": [0.1] * n for prefix in ("sim", "targ") for stat in ("min", "max", "mean")}}
    seen = {}

    def finish(fig, axes, axes_hist, *args, **kwargs):
        seen["panels"] = [(ax.get_ylabel(), ax in axes_hist) for ax in axes]
        seen["edges"] = {ax.get_ylabel(): ax.collections[0].get_coordinates()[0, :, 0].tolist() for ax in axes_hist}
        seen["markers"] = {ax.get_ylabel(): {line.get_marker() for line in ax.lines} for ax in axes if ax not in axes_hist}
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    report.plot_sim_targ_curves(data, x, lambda cols: report._eval_hist_columns(cols, x), tmp_path,
                                10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150, {"kappas": [0.0], "multimodal": False},
                                plot_title="t", output_filename="x.png")

    assert seen["panels"] == [(r"$\sum \nabla_S \mathcal{L}$", False), (r"$\overline{\Delta S}_{\kappa}$", False),
                              ("S Stats", False), ("S Hist.", True), ("Q Hist.", True)]
    assert seen["edges"]["S Hist."] == seen["edges"]["Q Hist."] == [0.0, 0.5, 1.5, 2.0]
    assert all(markers == {"None"} for markers in seen["markers"].values())  # lines only, as in the train figure


def test_emb_figures_stack_nine_strips_drawing_each_bin_as_its_dim_groups_total(tmp_path, monkeypatch) -> None:
    # emb_energy.png / emb_var.png: one per-dim statistic of the evals' embeddings as nine heatmap strips -- for the
    # ID, the OOD and the combined eval sets, each a block of its own: the image embeddings, over the paired text
    # embeddings (one per image), over the class text embeddings (one per class) -- one column per eval as in the
    # sim_targ_val strips, the embedding's dims running bottom to top. A bin holds its dim group's mean per-dim
    # energy / variance and is drawn as the group's total, against the unit-norm embedding's energy in both figures
    dim, bins, n = 18, 9, 3  # groups of 2 dims
    x = [0.0, 1.0, 2.0]
    keys = [(partition, modality) for partition in ("id", "ood", "comb") for modality in ("img", "txt", "txt_class")]
    emb = {"dim": [dim] * n, "id": {}, "ood": {}, "comb": {}}
    for idx, (partition, modality) in enumerate(keys):
        # all of the strip's energy in a dim group of its own -- a mean of 1 / 2 over the group's 2 dims -- half of
        # it variance
        emb[partition][modality] = {stat: [[mean * (b == idx) for b in range(bins)]] * n
                                    for stat, mean in (("energy", 0.5), ("var", 0.25))}
    seen = {}

    def finish(fig, axes, axes_hist, *args, axes_blocks, **kwargs):
        seen["panels"] = [(ax.get_ylabel(), ax.get_ylim(), ax in axes_hist) for ax in axes]
        seen["mesh"] = [ax.collections[0].get_array().reshape(bins, n)[:, 0].tolist() for ax in axes]
        seen["edges"] = [ax.collections[0].get_coordinates()[0, :, 0].tolist() for ax in axes]
        seen["cmaps"] = [ax.collections[0].get_cmap() for ax in axes]
        seen["blocks"] = [[axes.index(ax) for ax in block] for block in axes_blocks]
        seen["xlabel"] = axes[-1].get_xlabel()
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    for stat, total, cmap in (("energy", 1.0, report._E_CMAP), ("var", 0.5, report._V_CMAP)):
        report.plot_emb_curves(emb, stat, cmap, x, tmp_path, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150, plot_title="t", output_filename="x.png")

        assert [label for label, _, _ in seen["panels"]] == [
            f"{eval_set}\n{embs}" for eval_set in ("ID", "OOD", "Combined")
            for embs in ("Image", "Text\nper image", "Text\nper class")]
        assert all(ylim == (0, dim) and is_hist for _, ylim, is_hist in seen["panels"])  # the dims the bins span
        # each strip its own series of the figure's statistic, bottom bin to top the first dims to the last
        assert seen["mesh"] == [[total * (b == idx) for b in range(bins)] for idx in range(len(keys))]
        assert all(edges == [0.0, 0.5, 1.5, 2.0] for edges in seen["edges"])
        assert all(cmap_strip == cmap for cmap_strip in seen["cmaps"])
        assert seen["blocks"] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]  # an eval set's three strips, ruled off together
        assert seen["xlabel"] == "Epochs"


def test_eval_hist_columns_fold_past_the_threshold_keeping_the_final_eval() -> None:
    # past the column budget, evals fold into power-of-two groups like the train strips' batches, but the trailing
    # partial group -- the final eval's -- is kept as its own (narrower) column rather than dropped
    n = report.P_HEATMAP_HORIZONTAL_THRESHOLD + 3  # odd: a lone final eval past the pairs
    cols = [[float(i)] * 3 for i in range(n)]
    x = list(range(n))
    grid, edges = report._eval_hist_columns(cols, x)
    assert grid.shape == (n // 2 + 1, 3)
    assert grid[0].tolist() == [0.5] * 3 and grid[-1].tolist() == [float(n - 1)] * 3  # pairs, then the lone final eval
    assert len(edges) == len(grid) + 1
    assert edges[0] == 0.0 and edges[1] == 1.5 and edges[-2] == n - 1.5 and edges[-1] == n - 1


def test_scalar_figures_materialize_only_where_their_series_are_recorded(tmp_path, monkeypatch) -> None:
    # bias.png / unitless_loss_blend.png (plot_metrics' panel specs): a figure of one line panel per recorded
    # series, and no figure at all -- no file -- for a trial recording none of them (an InfoNCE loss or a
    # frozen bias; anything but a unitless loss blend)
    n = 4
    bias_panels = [("bias", r"$b$", dict(color="blue")), ("bias2", r"$b_2$", dict(color="blue"))]
    lambda_panels = [("lambda_eff", r"$\lambda_{\mathrm{eff}}$", dict(color="tab:olive", linewidth=1.0))]
    plot = lambda data_epoch, panels, name: report.plot_scalar_curves(
        data_epoch, list(range(n)), tmp_path, 10, 8, 8, 1.0, 8.0, 1.8, 0.8, 150, panels, plot_title="a\nb\nc", output_filename=name)

    unrecorded = {"bias": [], "bias2": [], "lambda_eff": []}
    plot(unrecorded, bias_panels, "learning_curves/bias.png")
    plot(unrecorded, lambda_panels, "learning_curves/unitless_loss_blend.png")
    assert not (tmp_path / "learning_curves").exists()

    recorded = {"bias": [-10.0, -9.8, -9.5, -9.1], "bias2": [], "lambda_eff": [0.3, 0.35, 0.4, 0.42]}
    plot(recorded, lambda_panels, "learning_curves/unitless_loss_blend.png")
    assert [p.name for p in (tmp_path / "learning_curves").iterdir()] == ["unitless_loss_blend.png"]

    seen = {}
    monkeypatch.setattr(report, "_finish_curves", lambda fig, axes, *args, **kwargs: seen.update(
        panels=[(ax.get_ylabel(), list(ax.get_lines()[0].get_ydata())) for ax in axes]))
    plot(recorded, bias_panels, "learning_curves/bias.png")  # shared logit scalars: the one bias, no b_2 panel
    assert seen["panels"] == [(r"$b$", recorded["bias"])]
    plot({**recorded, "bias2": [-5.0] * n}, bias_panels, "learning_curves/bias.png")
    assert [label for label, _ in seen["panels"]] == [r"$b$", r"$b_2$"]
    plt.close("all")


def _ytick_labels(ax, which="major"):
    """The non-empty y tick labels drawn inside the panel's view, bottom to top."""
    ax.figure.canvas.draw()
    lo, hi = ax.get_ylim()
    ticks = ax.yaxis.get_major_ticks() if which == "major" else ax.yaxis.get_minor_ticks()
    return [t.label1.get_text() for t in ticks if lo <= t.get_loc() <= hi and t.label1.get_text()]


def test_format_yticks_writes_the_exponent_into_every_label_and_thins_the_ticks() -> None:
    # a linear panel of tiny values: the stock formatter ticks it "0 / 2 / 4" under a bare "1e-7" floating over
    # the panel's corner; every label carries its own exponent instead, as a log axis' do, and nothing floats.
    # Panels are the learning curves' 0.8 in, which holds four ticks
    x = list(range(8))
    fig = report.plt.figure(figsize=(10, 0.8))
    ax = fig.add_axes([0.1, 0.0, 0.8, 1.0])
    ax.plot(x, [5.4e-7, 2.2e-7, 1.2e-7, 8e-8, 8e-8, 8e-8, 8e-8, 0.0])
    ax.tick_params(labelsize=8)
    report._format_yticks(ax)
    assert _ytick_labels(ax) == ["0", r"$\mathdefault{2\times10^{-7}}$", r"$\mathdefault{4\times10^{-7}}$"]
    assert ax.yaxis.get_offset_text().get_text() == ""

    # a signed one, and values matplotlib leaves in plain notation read as they always did
    ax.clear()
    ax.plot(x, [-8e-8, 6e-8, 1e-8, 0, 0, 0, 0, 0])
    report._format_yticks(ax)
    assert r"$\mathdefault{-5\times10^{-8}}$" in _ytick_labels(ax) and r"$\mathdefault{5\times10^{-8}}$" in _ytick_labels(ax)
    ax.clear()
    ax.plot(x, [-0.3, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    report._format_yticks(ax)
    assert [label.replace("\N{MINUS SIGN}", "-") for label in _ytick_labels(ax)] == ["-0.25", "0.00", "0.25"]

    # a log panel under a decade (the loss, 7.2 - 7.8): stock matplotlib labels every minor tick, seven labels
    # crowding the panel. Round linear values instead, no more than the panel holds, the minor ticks left bare
    ax.clear()
    ax.plot(x, [7.18, 7.63, 7.63, 7.78, 7.63, 7.63, 7.63, 7.63])
    ax.set_yscale("log")
    ax.minorticks_on()
    report._format_yticks(ax)
    assert _ytick_labels(ax) == [rf"$\mathdefault{{{m}\times10^{{0}}}}$" for m in ("7.25", "7.5", "7.75")]
    assert _ytick_labels(ax, "minor") == []
    # over many decades: the decades, strided to fit
    ax.clear()
    ax.plot(x, [3e1, 4e0, 2e-1, 3e-2, 5e-3, 4e-4, 6e-5, 2e-6])
    ax.set_yscale("log")
    report._format_yticks(ax)
    assert _ytick_labels(ax) == [rf"$\mathdefault{{10^{{{e}}}}}$" for e in (-6, -4, -2, 0)]

    # ticks a figure set by hand stay: a ratio panel's 0 / 0.5 / 1, a blank panel's none, the LR panel's own format
    ax.clear()
    ax.plot(x, [0.5] * 8)
    ax.set_yticks([0.0, 0.5, 1.0])
    report._format_yticks(ax)
    assert list(ax.get_yticks()) == [0.0, 0.5, 1.0]
    ax.set_yticks([])
    report._format_yticks(ax)
    assert list(ax.get_yticks()) == []
    ax.clear()
    ax.plot(x, [4e-4, 4e-4, 3e-4, 3e-4, 2e-4, 1e-4, 5e-5, 0.0])
    ax.yaxis.set_major_formatter(report.FormatStrFormatter("%.1e"))
    report._format_yticks(ax)
    assert _ytick_labels(ax) == ["0.0e+00", "2.0e-04", "4.0e-04"]

    # a taller panel (the score curves' 1.83 in) has room for more, and is still held to five
    report.plt.close(fig)
    fig = report.plt.figure(figsize=(10, 1.83))
    ax = fig.add_axes([0.1, 0.0, 0.8, 1.0])
    ax.plot(x, [0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=8)
    report._format_yticks(ax)
    assert [float(label) for label in _ytick_labels(ax)] == [0.0, 0.25, 0.5, 0.75, 1.0]
    report.plt.close(fig)


def test_log_ticks_are_nice_spaced_and_capped() -> None:
    # the decades first, strided while n_max would be exceeded or two would sit closer than 1 / n_max of the axis
    assert report._log_ticks(1e-8, 1.0, 4) == pytest.approx([1e-8, 1e-6, 1e-4, 1e-2])
    assert report._log_ticks(1e-3, 3.0, 4) == pytest.approx([1e-3, 1e-2, 1e-1, 1.0])
    # a decade or so: its 5s / 2s fill in where there is room
    assert report._log_ticks(0.03, 0.9, 4) == pytest.approx([0.03, 0.1, 0.5])
    # too narrow for two of those: round linear values, inside the view
    assert report._log_ticks(7.17, 7.81, 4) == pytest.approx([7.25, 7.5, 7.75])


def test_fit_ylabel_shrinks_a_caption_taller_than_its_axes() -> None:
    # the label is rotated, so its height is its longest line's length: a two-line caption fits the same way
    for caption in ("n-shot Acc. (ID I2T)", "n-shot Acc.\n(ID I2T)", r"$\mathcal{E}_{\text{ir}} = D_{\mathrm{KL}}(y\|p^*)$"):
        fig = report.plt.figure(figsize=(4, 1))
        ax = fig.add_subplot()
        ax.set_ylabel(caption, fontsize=40)
        assert ax.yaxis.label.get_window_extent().height > ax.bbox.height
        report._fit_ylabel(ax)
        assert ax.yaxis.label.get_fontsize() < 40
        assert 0.95 * ax.bbox.height < ax.yaxis.label.get_window_extent().height <= ax.bbox.height  # no smaller than it must be
        report.plt.close(fig)


def test_fit_ylabel_keeps_a_caption_that_fits() -> None:
    fig = report.plt.figure(figsize=(4, 4))
    ax = fig.add_subplot()
    ax.set_ylabel("n-shot Acc.\n(ID I2T)", fontsize=12)
    report._fit_ylabel(ax)
    assert ax.yaxis.label.get_fontsize() == 12
    report.plt.close(fig)


def test_residual_mark_keys_off_provenance_not_magnitude() -> None:
    # one mark (report._RESID_UNVALIDATED), off resid_paths alone: any row off the plain p* - y subtraction makes
    # the batch unvalidated, WHATEVER the value reads -- it can come out a noise floor, an exact zero or a
    # plausible number, so magnitude certifies nothing in either direction. A residual off an exact path (hard
    # closed form, feasible exact zero) carries none, being as trustworthy at 1e-40 as at 1e-2
    tiny, fine = 1e-30, 1e-3
    data_epoch = {
        "dscale_sum_abs_full": [[1.0, 0.5, 0.5]] * 5,
        "dscale_sum_abs_res": [[v, v, v] for v in (tiny, tiny, 0.0, tiny, fine)],
        "resid_paths": [
            [1.0, 0.0, 0.0],  # hard closed form, tiny: exact -- not marked
            [0.0, 0.0, 1.0],  # subtracted, tiny
            [0.0, 1.0, 0.0],  # feasible exact zero: exact -- not marked
            [0.5, 0.0, 0.5],  # any subtracted row puts the batch's aggregate in doubt
            [0.0, 0.0, 1.0],  # subtracted and plausible-looking: marked all the same
        ],
    }
    assert report._resid_unvalidated(data_epoch).tolist() == [False, True, False, True, True]


def test_a_wrong_residual_on_a_well_fitted_batch_is_marked_whatever_it_reads() -> None:
    # why the mark takes no magnitude test: a floor scaled by A_full (the term against the full gradient) scales
    # with a gradient magnitude that shrinks with the fit, while the subtraction's error is set by the order-one
    # entries of p* and y and does not. Four genuine unit vectors fitted to rows [0.6, 0.4, 0, 0] at alpha 25:
    # A_full is down at 3e-16, so such a floor would sit at 6e-30 and pass the batch -- whose kl_ir reads
    # exactly 0 against a true 2.3e-22. Provenance marks it regardless
    import math
    import torch
    from tests.unit.test_loss_targets import import_loss_module
    L = import_loss_module()
    alpha = 25.0
    theta = math.acos(1.0 - math.log(1.5) / alpha)  # s_1 - s_2 = log(0.6 / 0.4) / alpha
    u1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    u2 = torch.tensor([math.cos(theta), math.sin(theta)], dtype=torch.float64)
    V = torch.stack([u1, u2, -u1, -u2])
    S = V @ V.T  # a real cosine Gram matrix
    Y = torch.tensor([[.6, .4, 0, 0], [.4, .6, 0, 0], [0, 0, .6, .4], [0, 0, .4, .6]], dtype=torch.float64)
    stats = L.infonce_batch_stats(S, (Y > 0).double(), Y, alpha * S, torch.tensor(math.log(alpha), dtype=torch.float64), False)

    r = math.exp(-2 * alpha)
    true_kl_ir = -0.6 * math.log1p(-2 * r / (1 + 2 * r))  # floor {the zeros}, interior {0.4}, cap {0.6}
    assert true_kl_ir == pytest.approx(2.3e-22, rel=0.02)
    assert abs(stats["kl_ir"] - true_kl_ir) > 0.5 * true_kl_ir  # the reported value is simply wrong
    data_epoch = {key: [val] for key, val in stats.items()}
    assert stats["resid_paths"] == [0.0, 0.0, 1.0]
    floor = 100 * np.finfo(np.float64).eps * stats["dscale_sum_abs_full"][0]
    assert stats["dscale_sum_abs_res"][0] > floor  # the magnitude test this mark replaced would have passed it
    assert report._resid_unvalidated(data_epoch).tolist() == [True]


def _scale_data_epoch(n, **series):
    """A data_epoch carrying every series plot_scale_curves indexes, empty unless given."""
    keys = ["scale", "scale2", "logit_scale", "logit_scale2", "logit_scale_grad", "logit_scale2_grad",
            "dlogscale_correction", "dlogscale_correction2", "block_coverage", "resid_paths",
            *(f"{p}scale_req_{stat}" for p in ("", "log_") for stat in ("min", "mean", "max")),
            *(f"{p}_{agg}_{comp}" for p in ("dscale", "dlogscale") for agg in report._DSCALE_AGGS
              for comp in ("full", "struct", "res", "ures", "ires"))]
    return {**{key: [] for key in keys}, **series}


def test_scale_figure_draws_a_coverage_panel_per_term_beside_the_correction(tmp_path, monkeypatch):
    # loss.xnce.block-res' coverage (block_coverage: per batch, one [applied, feasible, skipped] triple per
    # loss term) gets a panel per term right under the gradient panels, so a zero correction reads as no residual
    # or as an intervention skipped; a trial without the series gets no such panel
    n = 4
    series = {"scale": [3.0] * n, "logit_scale_grad": [0.1] * n, "dlogscale_correction": [0.0, 0.0, 0.05, 0.05],
              "block_coverage": [[[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]] * n}
    panels = _plot_scale(_scale_data_epoch(n, **series), n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    labels = [label for label, _ in panels]
    assert labels[:4] == [r"$\alpha$", r"$\nabla_{\alpha} \mathcal{L}$" + "\n(actual)", "blocking\ncoverage\n(term 1)", "blocking\ncoverage\n(term 2)"]
    assert dict(panels)["blocking\ncoverage\n(term 2)"] == {"applied": [0.0] * n, "feasible": [0.5] * n, "skipped": [0.5] * n}
    assert "correction" in dict(panels)[r"$\nabla_{\alpha} \mathcal{L}$" + "\n(actual)"]
    del series["block_coverage"]
    panels = _plot_scale(_scale_data_epoch(n, **series), n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    assert [label for label, _ in panels][:2] == labels[:2] and not any(label.startswith("blocking") for label, _ in panels)


def _plot_scale(data_epoch, n, tmp_path, monkeypatch, scale_key, prefix, sym):
    """plot_scale_curves with the save intercepted: the panels' y labels, top to bottom, and the lines drawn
    on each (label -> y data)."""
    seen = {}

    def finish(fig, axes, axes_hist, legend_handles, *args, **kwargs):
        seen["panels"] = [(ax.get_ylabel(), {line.get_label(): list(line.get_ydata()) for line in ax.get_lines()})
                          for ax in axes]
        seen["marks"] = {ax.get_ylabel(): sorted({patch.get_label() for patch in ax.patches} - {"_nolegend_"})
                         for ax in axes}
        seen["blocks"] = [[ax.get_ylabel() for ax in block] for block in kwargs.get("axes_blocks", ())]
        seen["ylims"] = {ax.get_ylabel(): ax.get_ylim() for ax in axes}
        seen["yticks"] = {ax.get_ylabel(): list(ax.get_yticks()) for ax in axes}
        fig.canvas.draw()  # fills the autoscaled panels' tick labels in
        seen["yticklabels"] = {ax.get_ylabel(): [t.get_text() for t in ax.get_yticklabels()] for ax in axes}
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    report.plot_scale_curves(data_epoch, list(range(n)), tmp_path, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150,
                             scale_key, prefix, sym, plot_title="t", output_filename="x.png")
    _plot_scale.seen = seen
    return seen["panels"]


def test_logscale_figure_draws_the_scale_parameters_grad_with_the_correction(tmp_path, monkeypatch) -> None:
    # what the scale actually received, measured: model.logit_scale.grad (read post-backward, pre-step) gets
    # its own panel directly under the log alpha it belongs to, with loss.xnce.block-res' correction
    # drawn on it -- so the gradient without the intervention is the one line minus the other. Captioned
    # (actual) because the analytical dlogscale full-term panel further down carries the same nabla, and the
    # two need not agree (blend coefficients, loss.unitless)
    n = 4
    alpha = [2.0, 2.2, 2.5, 2.7]
    grad, corr = [-0.25, -0.20, -0.10, -0.05], [0.17, 0.12, 0.05, 0.01]
    data_epoch = _scale_data_epoch(n, scale=alpha, logit_scale=[0.7, 0.8, 0.9, 1.0],
                                   logit_scale_grad=grad, dlogscale_correction=corr)

    panels = _plot_scale(data_epoch, n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    assert [label for label, _ in panels] == [r"$\log \alpha$", r"$\nabla_{\log \alpha} \mathcal{L}$" + "\n(actual)"]
    lines = panels[1][1]
    assert lines["actual"] == grad and lines["correction"] == corr

    # the parameter is log alpha, so the scale figure's panel is that .grad carried into alpha's units by the
    # chain rule -- (1 / alpha) * .grad, alpha being exp(log alpha) -- and the correction with it
    panels = _plot_scale(data_epoch, n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    assert [label for label, _ in panels] == [r"$\alpha$", r"$\nabla_{\alpha} \mathcal{L}$" + "\n(actual)"]
    lines = panels[1][1]
    assert lines["actual"] == pytest.approx([g / a for g, a in zip(grad, alpha)])
    assert lines["correction"] == pytest.approx([c / a for c, a in zip(corr, alpha)])

    # separate logit scalars: each scale's own grad under its own panel; the correction is the primary's
    data_epoch = _scale_data_epoch(n, logit_scale=[0.7] * n, logit_scale2=[0.4] * n, logit_scale_grad=grad,
                                   logit_scale2_grad=[0.3] * n, dlogscale_correction=corr)
    panels = _plot_scale(data_epoch, n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    assert [label for label, _ in panels] == [
        r"$\log \alpha$", r"$\nabla_{\log \alpha} \mathcal{L}$" + "\n(actual)",
        r"$\log \alpha_2$", r"$\nabla_{\log \alpha_2} \mathcal{L}$" + "\n(actual)"]
    assert "correction" in panels[1][1] and "correction" not in panels[3][1]
    assert panels[3][1]["actual"] == [0.3] * n


def test_a_frozen_scale_keeps_its_panel_on_both_figures(tmp_path, monkeypatch) -> None:
    # a frozen scale (loss.logits.scalars.scale.freeze) is recorded all the same: a flat line on the scale figure and
    # on the logscale one, captioned as frozen, its (actual) gradient panel under it flat zero (a frozen
    # parameter has no .grad: it received nothing -- the empty .grad series is how the figure reads it as
    # frozen). The y axis of a panel drawing the one value and nothing else has no range to autoscale: it gets
    # that value as its only tick, the line centred
    n = 4
    alpha = 1.0 / 0.07
    frozen = dict(scale=[alpha] * n, logit_scale=[np.log(alpha)] * n)

    for scale_key, prefix, sym, val, tick in (("scale", "dscale", r"\alpha", alpha, "14.29"),
                                              ("logit_scale", "dlogscale", r"\log \alpha", np.log(alpha), "2.659")):
        panels = _plot_scale(_scale_data_epoch(n, **frozen), n, tmp_path, monkeypatch, scale_key, prefix, sym)
        label, label_grad = rf"${sym}$" + "\n(frozen)", rf"$\nabla_{{{sym}}} \mathcal{{L}}$" + "\n(actual)"
        assert [caption for caption, _ in panels] == [label, label_grad]
        assert panels[0][1] == {rf"${sym}$": [val] * n}  # the recorded value, drawn as is
        assert _plot_scale.seen["yticklabels"][label] == [tick]
        lo, hi = _plot_scale.seen["ylims"][label]
        assert lo < val < hi and (lo + hi) / 2 == pytest.approx(val)
        assert panels[1][1]["actual"] == [0.0] * n and _plot_scale.seen["yticklabels"][label_grad] == ["0"]

    # read against its target-implied bounds the panel has a range, and autoscales over the pair -- that
    # comparison is what a frozen scale's panel is kept for
    reqs = {f"scale_req_{stat}": [v, v + 1.0, v + 2.0, v + 3.0] for stat, v in (("min", 2.0), ("mean", 5.0), ("max", 20.0))}
    _plot_scale(_scale_data_epoch(n, **frozen, **reqs), n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    label = r"$\alpha$" + "\n(frozen)"
    lo, hi = _plot_scale.seen["ylims"][label]
    assert lo <= 2.0 and hi >= 23.0 and len(_plot_scale.seen["yticklabels"][label]) > 1

    # bounds all at infinity (hard binary targets under the linear tsm) draw nothing: the one value again
    inf = {f"scale_req_{stat}": [float("inf")] * n for stat in ("min", "mean", "max")}
    _plot_scale(_scale_data_epoch(n, **frozen, **inf), n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    assert _plot_scale.seen["yticklabels"][label] == ["14.29"]

    # a scale frozen at 100 under a softmax target mapping pinned to it draws its bound trio ON it: bit for bit
    # in alpha units, but one float32 rounding step apart in log units -- the parameter holds float32(log 100),
    # the bounds are the float64 log of an scale_req of exactly 100. That step is float noise, not a spread to
    # autoscale into (it would fill the panel, the scale at the top and the trio at the bottom): one tick, as
    # on the scale figure
    log_param, log_req = float(np.float32(np.log(100.0))), float(np.log(100.0))
    assert 0.0 < log_param - log_req < 1e-7
    pinned = dict(scale=[100.0] * n, logit_scale=[log_param] * n,
                  **{f"scale_req_{stat}": [100.0] * n for stat in ("min", "mean", "max")},
                  **{f"log_scale_req_{stat}": [log_req] * n for stat in ("min", "mean", "max")})
    for scale_key, prefix, sym, tick in (("scale", "dscale", r"\alpha", "100"),
                                         ("logit_scale", "dlogscale", r"\log \alpha", "4.605")):
        _plot_scale(_scale_data_epoch(n, **pinned), n, tmp_path, monkeypatch, scale_key, prefix, sym)
        assert _plot_scale.seen["yticklabels"][rf"${sym}$" + "\n(frozen)"] == [tick]
    # a spread that small but real -- 1e-4 of the value -- is still a range, and autoscales
    drift = dict(pinned, logit_scale=[log_param * (1.0 + 1e-4 * i / n) for i in range(n)])
    _plot_scale(_scale_data_epoch(n, **drift), n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    assert len(_plot_scale.seen["yticklabels"][r"$\log \alpha$" + "\n(frozen)"]) > 1

    # a learnable scale is untouched: no frozen caption, its recorded .grad under it, autoscaled axes
    learnable = dict(scale=[2.0, 2.2, 2.5, 2.7], logit_scale=[0.7, 0.8, 0.9, 1.0], logit_scale_grad=[-0.2] * n)
    panels = _plot_scale(_scale_data_epoch(n, **learnable), n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    label_grad = r"$\nabla_{\log \alpha} \mathcal{L}$" + "\n(actual)"
    assert [caption for caption, _ in panels] == [r"$\log \alpha$", label_grad]
    assert panels[1][1]["actual"] == [-0.2] * n
    assert len(_plot_scale.seen["yticklabels"][r"$\log \alpha$"]) > 1 and len(_plot_scale.seen["yticklabels"][label_grad]) > 1

    # separate logit scalars share loss.logits.scalars.scale.freeze, so the second scale is frozen alongside
    both = dict(logit_scale=[0.7] * n, logit_scale2=[0.7] * n)
    panels = _plot_scale(_scale_data_epoch(n, **both), n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    assert [caption for caption, _ in panels] == [
        r"$\log \alpha$" + "\n(frozen)", r"$\nabla_{\log \alpha} \mathcal{L}$" + "\n(actual)",
        r"$\log \alpha_2$" + "\n(frozen)", r"$\nabla_{\log \alpha_2} \mathcal{L}$" + "\n(actual)"]


def _dscale_series(n, prefix, res_abs):
    """The twenty-five dscale-family series of one figure, the residual comps' magnitudes at `res_abs`."""
    series = {}
    for agg in report._DSCALE_AGGS:
        for comp in ("full", "struct", "res", "ures", "ires"):
            val = res_abs if (agg in ("sum_abs", "row_abs") and comp in ("res", "ures", "ires")) else 0.5
            series[f"{prefix}_{agg}_{comp}"] = [[val, val, val]] * n
    return series


def test_residual_panels_carry_the_provenance_marks_and_the_blocks_stay_aligned(tmp_path, monkeypatch) -> None:
    # the residual comps are hatched "unvalidated" over every batch with rows off the subtraction, whatever
    # their magnitude; full / struct never are. The analytical full term says so in its caption, sharing its
    # symbol with the measured (actual) panel. And the agg blocks are ruled around the dscale panels -- NOT shifted
    # up by the (actual) panel that sits among the scale ones
    n = 4
    paths = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    data_epoch = _scale_data_epoch(n, logit_scale=[0.7] * n, logit_scale_grad=[-0.1] * n, resid_paths=paths,
                                   **_dscale_series(n, "dscale", 1e-30), **_dscale_series(n, "dlogscale", 1e-30))
    _plot_scale(data_epoch, n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    marks, blocks = _plot_scale.seen["marks"], _plot_scale.seen["blocks"]

    nabla = lambda sup: rf"$\nabla_{{\log \alpha}}{sup} \mathcal{{L}}$"
    for sup in (r"^{\text{R}}", r"^{\text{UR}}", r"^{\text{IR}}"):
        assert marks[nabla(sup)] == ["unvalidated"]
    assert marks[nabla("") + "\n(analytic)"] == [] and marks[nabla(r"^{\text{U}}")] == []
    assert marks[nabla("") + "\n(actual)"] == []
    # each block is one agg's five comps, in order: the sums' block opens on the analytical full term, not
    # on a scale or (actual) panel
    assert [len(block) for block in blocks] == [5, 5, 5, 5, 5]
    assert blocks[0][0] == nabla("") + "\n(analytic)" and blocks[0][-1] == nabla(r"^{\text{IR}}")
    # the blocks in order: the sums, the per-pair magnitude A and |sum| / A, the per-anchor magnitude C and
    # |sum| / C -- a ratio captioned as the quotient it is, over its magnitude block's own symbol
    sups = ("", r"^{\text{U}}", r"^{\text{R}}", r"^{\text{UR}}", r"^{\text{IR}}")
    for idx_block, mag in ((1, "A"), (3, "C")):
        mags = [rf"\text{{{mag}}}_{{\log \alpha}}{sup}" for sup in sups]
        assert blocks[idx_block] == [f"${m}$" for m in mags]
        assert blocks[idx_block + 1] == [rf"$\frac{{|{nabla(sup)[1:-1]}|}}{{{m}}}$" for sup, m in zip(sups, mags)]
    # the logscale figure's ratio panels repeat the scale figure's, so both ratio blocks are left blank there
    # -- and drawn on the scale figure, the per-anchor one included
    drawn = lambda: {label: bool(lines) for label, lines in _plot_scale.seen["panels"]}
    assert not any(drawn()[label] for idx_block in (2, 4) for label in blocks[idx_block])
    assert all(drawn()[label] for idx_block in (0, 1, 3) for label in blocks[idx_block])
    _plot_scale(data_epoch, n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha")
    assert all(drawn().values()) and len(drawn()) == 25
    assert _plot_scale.seen["blocks"][4][1] == r"$\frac{|\nabla_{\alpha}^{\text{U}} \mathcal{L}|}{\text{C}_{\alpha}^{\text{U}}}$"

    # the mark does not move with the magnitude: a plausible-looking residual is hatched just the same
    data_epoch.update(_dscale_series(n, "dscale", 1e-3))
    data_epoch.update(_dscale_series(n, "dlogscale", 1e-3))
    _plot_scale(data_epoch, n, tmp_path, monkeypatch, "logit_scale", "dlogscale", r"\log \alpha")
    assert _plot_scale.seen["marks"][nabla(r"^{\text{R}}")] == ["unvalidated"]


def test_ratio_panels_keep_their_end_values_inside_the_limits(tmp_path, monkeypatch) -> None:
    # a ratio of exactly 1 (perfect coherence: a hard target's UR / IR terms, throughout) or exactly 0 (total
    # cancellation) is a reading, not a missing one -- but at y limits of exactly (0, 1) it lies under the
    # panel's border, which is drawn over the curves, and the panel reads as empty. So both ends sit strictly
    # inside the displayed limits, on both ratio blocks, the ticks staying on the ratio's own range
    n = 4
    series = _dscale_series(n, "dscale", 1e-3)
    for agg in report._DSCALE_RATIO_AGGS:
        series[f"dscale_{agg}_ures"] = [[1.0, 1.0, 1.0]] * n
        series[f"dscale_{agg}_ires"] = [[0.0, 0.0, 0.0]] * n
    panels = dict(_plot_scale(_scale_data_epoch(n, **series), n, tmp_path, monkeypatch, "scale", "dscale", r"\alpha"))
    ylims, yticks, blocks = (_plot_scale.seen[key] for key in ("ylims", "yticks", "blocks"))

    ratio_labels = blocks[2] + blocks[4]  # |sum| / A, |sum| / C
    assert len(ratio_labels) == 10
    for label in ratio_labels:
        lo, hi = ylims[label]
        drawn = [v for line in panels[label].values() for v in line]
        assert drawn and lo < min(drawn) and max(drawn) < hi, label
        assert lo < 0.0 and 1.0 < hi  # whatever this trial drew: the ends are inside on every ratio panel
        assert yticks[label] == [0.0, 0.5, 1.0]
    # the end values really were drawn, and drawn unchanged: padding the view, not offsetting the data
    assert {v for line in panels[blocks[2][3]].values() for v in line} == {1.0}
    assert {v for line in panels[blocks[4][4]].values() for v in line} == {0.0}


def test_kl_figure_marks_its_residual_panels_unvalidated(tmp_path, monkeypatch) -> None:
    # E_R / E_UR / E_IR are the residual family's, so they carry the same unvalidated mark; the total and the
    # structural part, which difference nothing against y, do not. A trial whose every row came off an exact
    # path draws no mark at all
    seen = {}

    def finish(fig, axes, axes_hist, legend_handles, *args, **kwargs):
        seen["marks"] = [sorted({patch.get_label() for patch in ax.patches} - {"_nolegend_"}) for ax in axes]
        seen["legends"] = len(legend_handles)
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    n = 3
    kl = {key: [0.1] * n for key in ("kl", "kl_u", "kl_ir", "kl_ur")}
    args = (list(range(n)), tmp_path, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150)

    report.plot_kl_curves({**kl, "resid_paths": [[0.5, 0.0, 0.5]] * n}, *args, plot_title="t", output_filename="x.png")
    assert seen["marks"] == [[], [], ["unvalidated"], ["unvalidated"], ["unvalidated"]] and seen["legends"] == 3

    report.plot_kl_curves({**kl, "resid_paths": [[1.0, 0.0, 0.0]] * n}, *args, plot_title="t", output_filename="x.png")
    assert seen["marks"] == [[], [], [], [], []] and seen["legends"] == 0


def test_sim_grad_entropy_figure_panels_blocks_and_marks(tmp_path, monkeypatch) -> None:
    # twelve panels -- pair, then anchor, then the active fractions, each level's (actual) reading then its
    # analytic three, each level ruled off as a block; one line apiece (no attribution split), pinned to [0, 1];
    # the residual comp of each block carries the unvalidated mark, the others not. The (actual) panels go
    # wherever their series is unrecorded (sim-grad-sums off), the blocks closing up; a trial recording none of
    # the series gets no figure
    seen = {}

    def finish(fig, axes, axes_hist, legend_handles, *args, **kwargs):
        seen["panels"] = [(ax.get_ylabel(), len(ax.get_lines()), ax.get_ylim()) for ax in axes]
        seen["marks"] = [sorted({patch.get_label() for patch in ax.patches} - {"_nolegend_"}) for ax in axes]
        seen["blocks"] = [[ax.get_ylabel() for ax in block] for block in kwargs["axes_blocks"]]
        seen["legends"] = len(legend_handles)
        plt.close(fig)

    monkeypatch.setattr(report, "_finish_curves", finish)
    n = 3
    comps = ("actual", "full", "struct", "res")
    series = {f"sim_grad_entropy_{level}_{comp}": [0.5] * n for level in ("pair", "anchor", "active") for comp in comps}
    args = (list(range(n)), tmp_path, 10, 8, 8, 1.0, 8.0, 1.0, 1.0, 150)

    report.plot_sim_grad_entropy_curves({**series, "resid_paths": [[0.5, 0.0, 0.5]] * n}, *args, plot_title="t",
                                        output_filename="x.png")
    sups, notes = ["", "", r"^{\text{U}}", r"^{\text{R}}"], ["\n(actual)", "\n(analytic)", "", ""]
    pair = [rf"$\tilde{{H}}_{{S,\text{{pair}}}}{sup}$" + note for sup, note in zip(sups, notes)]
    anchor = [rf"$\overline{{\widetilde{{H}}}}_{{S,\mathrm{{anchor}}}}{sup}$" + note for sup, note in zip(sups, notes)]
    active = [rf"$f_{{\mathrm{{active}}}}{sup}$" + note for sup, note in zip(sups, notes)]
    assert [label for label, _, _ in seen["panels"]] == pair + anchor + active
    assert all(n_lines == 1 and ylim == (-0.05, 1.05) for _, n_lines, ylim in seen["panels"])
    assert seen["blocks"] == [pair, anchor, active]
    assert seen["marks"] == [[], [], [], ["unvalidated"]] * 3 and seen["legends"] == 3

    report.plot_sim_grad_entropy_curves({**series, "resid_paths": [[1.0, 0.0, 0.0]] * n}, *args, plot_title="t",
                                        output_filename="x.png")
    assert seen["marks"] == [[]] * 12 and seen["legends"] == 0

    analytic = {key: [] if key.endswith("_actual") else vals for key, vals in series.items()}
    report.plot_sim_grad_entropy_curves({**analytic, "resid_paths": [[1.0, 0.0, 0.0]] * n}, *args, plot_title="t",
                                        output_filename="x.png")
    assert seen["blocks"] == [pair[1:], anchor[1:], active[1:]]

    seen.clear()
    report.plot_sim_grad_entropy_curves({key: [] for key in (*series, "resid_paths")}, *args, plot_title="t",
                                        output_filename="x.png")
    assert seen == {}


def test_update_test_best_coord_mirrors_the_picks_test_evals(tmp_path, monkeypatch) -> None:
    # the test tree's mirror: every trial of the arm's one coord (its trainval pick) has its eval/sel/ -- score
    # files + viz/ stills, not the viz/cache/ the stills are drawn from -- copied to arm_summary/best_coord/TRIAL_IDX/eval/sel/,
    # with no selection or completeness gate; rebuilt from scratch, so a stale entry (a prior mirror's dir) goes
    dpath_phase = tmp_path / "test"
    dpath_phase.mkdir()
    _write_meta(dpath_phase, ["hp"], ["c1"], ["cub"], seeds=[42, 43])
    dpath_coord = _dpath_coord(dpath_phase, "cub", "hp", "c1")
    for trial in (1, 2):
        dpath_sel = dpath_coord / "_trial" / str(trial) / "eval" / "sel"
        for sub in ("scores.json", "secondary/scores_joint-macro.json", "viz/6panel/joint.png", "viz/cache/embs.npz"):
            (dpath_sel / sub).parent.mkdir(parents=True, exist_ok=True)
            (dpath_sel / sub).write_text(f"hp/c1/{trial} {sub}")
    dpath_best = dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "arm_summary" / "best_coord"
    (dpath_best / "9").mkdir(parents=True)

    monkeypatch.setattr(ArtifactManager, "dpath_phase", dpath_phase)
    report.update_test_best_coord("cub", "hp")

    assert sorted(p.name for p in dpath_best.iterdir()) == ["1", "2"]
    for trial in (1, 2):
        dpath_mirror = dpath_best / str(trial) / "eval" / "sel"
        assert (dpath_mirror / "scores.json").read_text() == f"hp/c1/{trial} scores.json"
        assert (dpath_mirror / "secondary" / "scores_joint-macro.json").read_text() == f"hp/c1/{trial} secondary/scores_joint-macro.json"
        assert (dpath_mirror / "viz" / "6panel" / "joint.png").read_text() == f"hp/c1/{trial} viz/6panel/joint.png"
        assert not (dpath_mirror / "viz" / "cache").exists()


def test_wrap_text_breaks_a_line_wider_than_the_width_at_its_separators() -> None:
    # a coord name too long for the figure wraps at its '_' separators, each kept at the end of the line it closes;
    # the lines that fit are left as they are
    fig, ax = plt.subplots(figsize=(4, 2))
    coord = "_".join(f"Var{idx}-{idx}e-5" for idx in range(20))
    title = ax.set_title(f"Arm\n{coord}\nDataset", loc="left", fontweight="bold", fontsize=20)
    width = ax.get_window_extent().width
    renderer = fig.canvas.get_renderer()
    width_of = lambda line: renderer.get_text_width_height_descent(line, title.get_fontproperties(), ismath=False)[0]
    assert width_of(coord) > width

    n_lines_added = report._wrap_text(title, width)

    lines = title.get_text().split("\n")
    assert n_lines_added == len(lines) - 3 and n_lines_added > 0
    assert lines[0] == "Arm" and lines[-1] == "Dataset"
    assert "".join(lines[1:-1]) == coord and all(line.endswith("_") for line in lines[1:-2])
    assert all(width_of(line) <= width for line in lines)
    plt.close(fig)


def test_wrap_text_leaves_a_title_that_fits() -> None:
    fig, ax = plt.subplots(figsize=(8, 2))
    title = ax.set_title("Arm\nLR-6e-5_Scale0--30\nDataset", loc="left", fontweight="bold", fontsize=20)

    assert report._wrap_text(title, ax.get_window_extent().width) == 0
    assert title.get_text() == "Arm\nLR-6e-5_Scale0--30\nDataset"
    plt.close(fig)
