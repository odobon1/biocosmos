import json

import pytest

import test as test_script
from utils.config import group_path


def _write_trainval(dpath_trainval, metadata) -> None:
    dpath_trainval.mkdir(parents=True)
    (dpath_trainval.parents[1] / "study_baseline_config.json").write_text(json.dumps({"frozen": {"train": {"kept": 1}}, "live": {"train": {"re-read": 2}}}))  # the study's: STUDY/_phase/trainval
    (dpath_trainval / "phase_metadata.json").write_text(json.dumps(metadata))


def test_plan_requires_trainval_phase(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(test_script, "paths", {"artifacts": tmp_path})

    with pytest.raises(FileNotFoundError, match="trainval"):
        test_script._plan("camp", "study")


def test_plan_combos_follow_the_matrix_in_study_order(tmp_path, monkeypatch) -> None:
    # datasets-major, then arms, then each arm's picked coord(s), all in the matrix's order -- the same
    # (dataset, arm, coord) sequence the trainval phase ran
    monkeypatch.setattr(test_script, "paths", {"artifacts": tmp_path})
    metadata = {
        "seeds": [42, 43],
        "matrix": {"cub": {"a1": ["c1"], "a2": ["c2"]}, "leps": {"a1": ["c1", "c3"], "a2": ["c2"]}},
    }
    _write_trainval(tmp_path / "camp" / "_study" / "study" / "_phase" / "trainval", metadata)

    cfg_snapshot, metadata_out, combos = test_script._plan("camp", "study")

    assert cfg_snapshot == {"train": {"kept": 1, "re-read": 2}, "live": {"train": {"re-read": 2}}}  # the study's snapshot as one config: its frozen params and its live ones, as last re-read
    assert metadata_out["seeds"] == [42, 43]
    assert combos == [("cub", "a1", "c1"), ("cub", "a2", "c2"),
                      ("leps", "a1", "c1"), ("leps", "a1", "c3"), ("leps", "a2", "c2")]


def test_study_names_are_the_campaigns_studies_with_a_trainval_phase(tmp_path, monkeypatch) -> None:
    # CAMP: every study of the campaign with a trainval phase on disk, in name order -- one that stopped short of it
    # (or has no such phase) is passed over; with none at all there is nothing to test
    monkeypatch.setattr(test_script, "paths", {"artifacts": tmp_path})
    for study_name in ("b", "a"):
        (tmp_path / "camp" / "_study" / study_name / "_phase" / "trainval").mkdir(parents=True)
    (tmp_path / "camp" / "_study" / "no_trainval" / "_phase" / "refine").mkdir(parents=True)
    (tmp_path / "other" / "_study" / "c" / "_phase" / "screen").mkdir(parents=True)

    assert test_script._study_names("camp") == ["a", "b"]
    with pytest.raises(FileNotFoundError, match="trainval"):
        test_script._study_names("other")
    with pytest.raises(FileNotFoundError, match="trainval"):
        test_script._study_names("nope")


def test_pending_skips_fully_scored_trials(tmp_path) -> None:
    # a trial is scored once ALL its per-group score files are on disk; a partial write (crash
    # mid-save) leaves it pending, so a relaunch re-runs it
    dpath_test = tmp_path / "test"
    combos = [("cub", "a1", "c1")]
    groups = {"native": "Standard", "joint-macro": "GZSL"}
    dpath_trials = test_script._dpath_coord(dpath_test, "cub", "a1", "c1") / "_trial"
    for group_key in groups:  # seed 42 (trial 1): fully scored
        fpath = group_path(dpath_trials / "1" / "eval" / "sel", group_key, "scores", ".json")
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text("{}")
    (dpath_trials / "2" / "eval" / "sel").mkdir(parents=True)  # seed 43 (trial 2): partially scored
    (dpath_trials / "2" / "eval" / "sel" / "scores.json").write_text("{}")

    pending = test_script._pending(dpath_test, combos, [42, 43, 44], groups)

    assert pending == {("cub", "a1", "c1"): [43, 44]}


def test_seed_test_tree_copies_metadata_and_coord_configs(tmp_path) -> None:
    # the test tree is made self-contained for table rendering: the planned matrix + seeds plus each
    # coord's config.json/overrides.json from the trainval tree; refreshed each run
    dpath_trainval = tmp_path / "trainval"
    dpath_test = tmp_path / "test"
    metadata = {
        "seeds": [42],
        "matrix": {"cub": {"a1": ["c1"]}},
        "n_gpus": 4, "n_crashes": {"ram": 0, "vram": 0, "other": 0},  # runner-side fields stay behind
    }
    dpath_coord_tv = test_script._dpath_coord(dpath_trainval, "cub", "a1", "c1")
    dpath_coord_tv.mkdir(parents=True)
    (dpath_coord_tv / "config.json").write_text(json.dumps({"loss1": {"targ": "sp"}}))
    (dpath_coord_tv / "overrides.json").write_text(json.dumps({"arm": {}, "coord": {}}))

    test_script._seed_test_tree(dpath_test, dpath_trainval, metadata, [("cub", "a1", "c1")])

    written = json.loads((dpath_test / "phase_metadata.json").read_text())
    assert written == {"seeds": [42], "matrix": {"cub": {"a1": ["c1"]}}}
    dpath_coord_test = test_script._dpath_coord(dpath_test, "cub", "a1", "c1")
    assert json.loads((dpath_coord_test / "config.json").read_text()) == {"loss1": {"targ": "sp"}}
    assert json.loads((dpath_coord_test / "overrides.json").read_text()) == {"arm": {}, "coord": {}}


def test_render_manifold_viz_renders_trials_lacking_stills(tmp_path, monkeypatch) -> None:
    # the end-of-run viz render covers every trial (all scored, their eval/sel/viz/cache/ on disk) that has no
    # stills yet: trial 1 (unrendered) is rendered, trial 2 (its stills already there -- a relaunch) is left alone
    dpath_test = tmp_path / "test"
    combos = [("cub", "a1", "c1")]
    dpath_trials = test_script._dpath_coord(dpath_test, "cub", "a1", "c1") / "_trial"
    for trial_num, subs in ((1, ("viz/cache/projections.npz",)),
                            (2, ("viz/cache/projections.npz", "viz/vanilla/6panel/joint.png"))):
        for sub in ("scores.json", *subs):
            fpath = dpath_trials / str(trial_num) / "eval" / "sel" / sub
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text("x")
    rendered = []
    monkeypatch.setattr(test_script, "render_test_trial", lambda dpath_trial, cfg: rendered.append((dpath_trial, cfg)))

    test_script._render_manifold_viz(dpath_test, combos, [42, 43], {"umap": {}})

    assert rendered == [(dpath_trials / "1", {"umap": {}})]


def test_main_renders_only_once_every_studys_evals_are_done(monkeypatch) -> None:
    # a study's render is rank 0's alone and long: run between two studies' evals, it would leave the other ranks
    # waiting in the next study's collective eval
    events = []
    monkeypatch.setattr(test_script.sys, "argv", ["test", "camp"])
    monkeypatch.setattr(test_script, "_study_names", lambda camp_name: ["s1", "s2"])
    monkeypatch.setattr(test_script, "_prepare", lambda camp_name, study_name: study_name)
    monkeypatch.setattr(test_script, "setup_ddp", lambda: (0, "cpu"))
    monkeypatch.setattr(test_script, "cleanup_ddp", lambda: None)
    monkeypatch.setattr(test_script.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(test_script, "_test_study",
                        lambda camp_name, study_name, prepared, device: events.append(("eval", study_name)))
    monkeypatch.setattr(test_script, "_render_study", lambda prepared: events.append(("render", prepared)))

    test_script.main()

    assert events == [("eval", "s1"), ("eval", "s2"), "barrier", ("render", "s1"), ("render", "s2")]
