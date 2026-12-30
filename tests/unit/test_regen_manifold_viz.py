import json
import sys

import pytest

from tools import regen_manifold_viz as rmv


def _stub_render(tmp_path, monkeypatch):
    """render_trial with the rendering stubbed and the best_coord/ rebuild recorded: the trial dir, at its real depth
    under a phase dir (render_trial reads its phase, dataset and arm off the path), and the rebuilds' (phase, dataset, arm)."""
    for fn in ("compute_umap_projections", "render_eval", "render_evolution"):
        monkeypatch.setattr(rmv, fn, lambda *a, **k: None)
    monkeypatch.setattr(rmv, "_viz_context", lambda dpath_trial: None)
    monkeypatch.setattr(rmv, "coord_complete", lambda dataset, arm, coord: False)
    rebuilt = []
    monkeypatch.setattr(rmv, "update_best_coord",
                        lambda dataset, arm: rebuilt.append((rmv.ArtifactManager.dpath_phase, dataset, arm)))
    dpath_trial = tmp_path / "screen" / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0" / "_trial" / "1"
    dpath_trial.mkdir(parents=True)
    return dpath_trial, rebuilt


def test_render_trial_copies_viz_to_selected_and_best(tmp_path, monkeypatch) -> None:
    # the selection is written at trial end, before the detached render draws any stills, so render_trial
    # re-copies the eval's viz/ afterwards: sel/viz/ from the eval trial_metadata.json's chkpt records
    # (chkpt 2), best/viz/ from its own (chkpt 1) -- the rendering itself is stubbed, the stills and cache
    # already on disk; the stills come over, the cache stays in eval/all/ -- then rebuilds the arm's best_coord/
    # mirror, which copies them
    dpath_trial, rebuilt = _stub_render(tmp_path, monkeypatch)
    cfg = {"store-cache": "all", "stills": "all"}

    dpath_evals = dpath_trial / "eval" / "all"
    for idx in ("1", "2"):
        for sub in ("6panel/joint.png", "cache/projections.npz"):
            fpath = dpath_evals / idx / "viz" / sub
            fpath.parent.mkdir(parents=True)
            fpath.write_text(f"eval{idx}")
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 2, "best": 1}}))

    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)

    assert (dpath_trial / "eval" / "sel" / "viz" / "6panel" / "joint.png").read_text() == "eval2"
    assert (dpath_trial / "eval" / "best" / "viz" / "6panel" / "joint.png").read_text() == "eval1"
    assert not (dpath_trial / "eval" / "sel" / "viz" / "cache").exists()
    assert not (dpath_trial / "eval" / "best" / "viz" / "cache").exists()
    assert (dpath_evals / "1" / "viz" / "cache" / "projections.npz").exists()  # store-cache: the source cache stays
    assert rebuilt == [(tmp_path / "screen", "cub", "hp")]


def test_render_trial_marks_selected_only_once_the_coord_is_complete(tmp_path, monkeypatch) -> None:
    # the titles' (selected) mark waits for the coord's pick to be final (every planned trial complete) so it never
    # goes stale: an incomplete coord renders its evals with sel unset, a complete one with the recorded index; the
    # trial's own best is marked either way
    dpath_trial, _ = _stub_render(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(rmv, "render_eval", lambda dpath_evals, name, cfg, ctx, chkpt, **k: calls.append((name, chkpt)))
    fpath = dpath_trial / "eval" / "all" / "1" / "viz" / "cache" / "projections.npz"
    fpath.parent.mkdir(parents=True)
    fpath.write_text("")
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 1, "best": 1}}))
    cfg = {"store-cache": "all", "stills": "all"}

    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    monkeypatch.setattr(rmv, "coord_complete", lambda dataset, arm, coord: (dataset, arm, coord) == ("cub", "hp", "c0"))
    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)

    assert calls == [("1", {"sel": None, "best": 1}), ("1", {"sel": 1, "best": 1})]


def test_render_trial_stills_marked_draws_only_the_marked_evals(tmp_path, monkeypatch) -> None:
    # stills: marked gates the per-eval stills to the marked evals -- base (eval 0), the trial's own best and,
    # once the coord's pick is final, its selected eval; a pick that moves onto an unmarked eval later is drawn
    # on demand by report.update_chkpt_selection, not here
    dpath_trial, _ = _stub_render(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(rmv, "render_eval", lambda dpath_evals, name, cfg, ctx, chkpt, **k: calls.append(name))
    for idx in range(4):
        fpath = dpath_trial / "eval" / "all" / str(idx) / "viz" / "cache" / "projections.npz"
        fpath.parent.mkdir(parents=True)
        fpath.write_text("")
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 2, "best": 1}}))
    cfg = {"store-cache": "all", "stills": "marked"}

    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    assert calls == ["0", "1"]  # base + own best; sel masked while the coord is incomplete

    calls.clear()
    monkeypatch.setattr(rmv, "coord_complete", lambda dataset, arm, coord: True)
    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    assert calls == ["0", "1", "2"]  # + the selected eval once the pick is final


def test_render_trial_leaves_unselected_trials_alone(tmp_path, monkeypatch) -> None:
    # a trial not yet selected (trial_metadata.json's chkpt still unset -- e.g. rendered by hand mid-trial) gets no
    # viz copies
    dpath_trial, _ = _stub_render(tmp_path, monkeypatch)
    fpath = dpath_trial / "eval" / "all" / "1" / "viz" / "6panel" / "x.png"
    fpath.parent.mkdir(parents=True)
    fpath.write_text("x")
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": None, "best": None}}))

    rmv.render_trial(dpath_trial, cfg_manifold_viz={"store-cache": "all", "stills": "all"})

    assert not (dpath_trial / "eval" / "sel").exists() and not (dpath_trial / "eval" / "best").exists()


def test_render_trial_full_render_drops_the_embeddings_when_not_stored(tmp_path, monkeypatch) -> None:
    # store_cache null: the full render's UMAP fits are the raw embeddings' last consumer, so its final step
    # deletes every eval's embs.npz -- the projections stay (any eval's stills remain re-renderable), as do the
    # stills and the sel/best copies. A partial render (no_evo here) leaves the embeddings for the half it skipped.
    # The full render is also what a runner's post-trial render is: at its end the trial is owed one no longer
    # (render_owed, which a runner reads at its next launch to redo a render that was cut off)
    dpath_trial, _ = _stub_render(tmp_path, monkeypatch)
    cfg = {"store-cache": None, "stills": "all"}
    render_owed = lambda: json.loads((dpath_trial / "trial_metadata.json").read_text())["render_owed"]

    dpath_evals = dpath_trial / "eval" / "all"
    for idx in ("1", "2"):
        for sub in ("6panel/joint.png", "cache/projections.npz", "cache/embs.npz"):
            fpath = dpath_evals / idx / "viz" / sub
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(f"eval{idx}")
    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 2, "best": 1}, "render_owed": True}))

    rmv.render_trial(dpath_trial, skip_evo=True, cfg_manifold_viz=cfg)
    assert (dpath_evals / "1" / "viz" / "cache" / "embs.npz").exists() and render_owed() is True

    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    assert render_owed() is False
    for idx in ("1", "2"):
        assert not (dpath_evals / idx / "viz" / "cache" / "embs.npz").exists()
        assert (dpath_evals / idx / "viz" / "cache" / "projections.npz").exists()
    assert (dpath_evals / "2" / "viz" / "6panel" / "joint.png").exists()
    assert (dpath_trial / "eval" / "sel" / "viz" / "6panel" / "joint.png").read_text() == "eval2"


def test_render_trial_full_render_keeps_only_the_best_evals_embeddings(tmp_path, monkeypatch) -> None:
    # store_cache best: the full render's final step deletes every eval's embs.npz but the trial's own-best eval's
    # (chkpt.best -- not the coord's selected eval, which moves as trials land); every eval's projections stay.
    # Nothing is deleted by a full render of a trial with no best recorded yet (a hand render mid-trial: there is
    # no eval to keep by), nor by a partial render (no_evo here)
    dpath_trial, _ = _stub_render(tmp_path, monkeypatch)
    cfg = {"store-cache": "best", "stills": "all"}

    dpath_evals = dpath_trial / "eval" / "all"
    for idx in ("0", "1", "2"):
        for name in ("projections.npz", "embs.npz"):
            fpath = dpath_evals / idx / "viz" / "cache" / name
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(f"eval{idx}")
    cached = lambda name: sorted(d.name for d in dpath_evals.iterdir() if (d / "viz" / "cache" / name).exists())

    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": None, "best": None}}))
    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    assert cached("embs.npz") == ["0", "1", "2"]

    (dpath_trial / "trial_metadata.json").write_text(json.dumps({"chkpt": {"sel": 2, "best": 1}}))
    rmv.render_trial(dpath_trial, skip_evo=True, cfg_manifold_viz=cfg)
    assert cached("embs.npz") == ["0", "1", "2"]

    rmv.render_trial(dpath_trial, cfg_manifold_viz=cfg)
    assert cached("embs.npz") == ["1"]
    assert cached("projections.npz") == ["0", "1", "2"]


def test_render_test_trial_renders_the_lone_eval_and_rebuilds_the_mirror(tmp_path, monkeypatch) -> None:
    # a test trial's one eval (eval/sel/) gets its UMAP fit and its stills drawn in place -- the context off the
    # path + the study's config snapshot (split; the coord's config.json copy prunes it) + the coord's config.json
    # copy (chkpt_stop names the eval in the titles), the partition tier 'test' -- then the arm's test best_coord/
    # mirror, which copies the stills, is rebuilt
    calls = []
    monkeypatch.setattr(rmv, "compute_umap_eval", lambda *a: calls.append(("umap", *a)))
    monkeypatch.setattr(rmv, "render_test_eval", lambda *a: calls.append(("render", *a)))
    monkeypatch.setattr(rmv, "update_test_best_coord",
                        lambda dataset, arm: calls.append(("mirror", rmv.ArtifactManager.dpath_phase, dataset, arm)))
    dpath_trial = (tmp_path / "camp" / "_study" / "study" / "_phase" / "test" / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0"
                   / "_trial" / "1")
    dpath_trial.mkdir(parents=True)
    (dpath_trial.parents[9] / "study_baseline_config.json").write_text(json.dumps({"frozen": {"train": {"split": {"split": "s1"}}}, "live": {}}))  # the study's
    (dpath_trial.parents[1] / "config.json").write_text(json.dumps({"split": {"train-pt": "trainval"}, "chkpt-stop": 3}))
    cfg = {"umap": {"n-neighbors": 15}, "store-cache": "all"}

    rmv.render_test_trial(dpath_trial, cfg)

    dpath_eval = dpath_trial / "eval" / "sel"
    viz_context = rmv.VizContext(arm="hp", coord="c0", dataset="cub", split="s1", eval_pt="test")
    assert calls == [("umap", dpath_eval, cfg["umap"]),
                     ("render", dpath_eval, cfg, viz_context, "Chkpt 3"),
                     ("mirror", tmp_path / "camp" / "_study" / "study" / "_phase" / "test", "cub", "hp")]


@pytest.mark.parametrize("store_cache, kept", [(None, False), ("best", True), ("all", True)])
def test_render_test_trial_drops_the_embeddings_when_not_stored(tmp_path, monkeypatch, store_cache, kept) -> None:
    # delete-after-use for a test trial's lone eval: stills drawn and mirror rebuilt, then its embs.npz goes --
    # the projections stay, so the trial remains re-renderable. Under store_cache null only: the lone eval is the
    # trial's best, so best keeps its embeddings as all does
    for fn in ("compute_umap_eval", "render_test_eval"):
        monkeypatch.setattr(rmv, fn, lambda *a: None)
    monkeypatch.setattr(rmv, "update_test_best_coord", lambda dataset, arm: None)
    dpath_trial = (tmp_path / "camp" / "_study" / "study" / "_phase" / "test" / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0"
                   / "_trial" / "1")
    dpath_cache = dpath_trial / "eval" / "sel" / "viz" / "cache"
    dpath_cache.mkdir(parents=True)
    for name in ("projections.npz", "embs.npz"):
        (dpath_cache / name).write_text("x")
    (dpath_trial.parents[9] / "study_baseline_config.json").write_text(json.dumps({"frozen": {"train": {"split": {"split": "s1"}}}, "live": {}}))  # the study's
    (dpath_trial.parents[1] / "config.json").write_text(json.dumps({"chkpt-stop": 3}))

    rmv.render_test_trial(dpath_trial, {"umap": {}, "store-cache": store_cache})

    assert (dpath_cache / "embs.npz").exists() is kept
    assert (dpath_cache / "projections.npz").exists()


def test_render_study_sweeps_the_test_tree_too(tmp_path, monkeypatch) -> None:
    # the study sweep covers test/ after screen/ and refine/: its trials render as test trials, those not scored
    # yet (no eval/sel/viz/cache/) skipped -- and all of them under evo_only, having no evolving GIFs
    monkeypatch.setattr(rmv, "paths", {"artifacts": tmp_path})
    calls = []
    monkeypatch.setattr(rmv, "render_trial", lambda dpath_trial, *a: calls.append(("train", dpath_trial)))
    monkeypatch.setattr(rmv, "render_test_trial", lambda dpath_trial, cfg: calls.append(("test", dpath_trial)))
    metadata = json.dumps({"matrix": {"cub": {"hp": ["c0"]}}, "seeds": [42, 43]})
    dpath_screen = tmp_path / "camp" / "_study" / "study" / "_phase" / "screen"
    dpath_test = tmp_path / "camp" / "_study" / "study" / "_phase" / "test"
    for dpath_phase in (dpath_screen, dpath_test):
        dpath_phase.mkdir(parents=True)
        (dpath_phase / "phase_metadata.json").write_text(metadata)
    trials = {phase: dpath_phase / "_dataset" / "cub" / "_arm" / "hp" / "_coord" / "c0" / "_trial"
              for phase, dpath_phase in (("screen", dpath_screen), ("test", dpath_test))}
    for fpath in (trials["screen"] / "1" / "trial_metadata.json",  # screen trial 2 never ran; test trial 1 not scored yet
                  trials["test"] / "2" / "eval" / "sel" / "scores.json",
                  trials["test"] / "2" / "eval" / "sel" / "viz" / "cache" / "projections.npz"):
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text("x")

    rmv.render_study("camp", "study")
    assert calls == [("train", trials["screen"] / "1"), ("test", trials["test"] / "2")]

    calls.clear()
    rmv.render_study("camp", "study", evo_only=True)
    assert calls == [("train", trials["screen"] / "1")]


_TRIAL_REL = "_dataset/cub/_arm/hp/_coord/c0/_trial/1"

def _stub_main(tmp_path, monkeypatch) -> list:
    """main() over a campaign with two launched studies, `study` and `study2`, under the campaign's one frozen
    manifold_viz snapshot; the renders recorded instead of run."""
    monkeypatch.setattr(rmv, "paths", {"artifacts": tmp_path})
    calls = []
    monkeypatch.setattr(rmv, "render_study", lambda camp_name, study_name, evo_only, skip_evo, cfg:
                        calls.append(("study", (camp_name, study_name), cfg)))
    monkeypatch.setattr(rmv, "render_trial", lambda dpath_trial, evo_only, skip_evo, cfg: calls.append(("trial", dpath_trial, cfg)))
    monkeypatch.setattr(rmv, "render_test_trial", lambda dpath_trial, cfg: calls.append(("test", dpath_trial, cfg)))
    for study_name in ("study", "study2"):  # each with a frozen manifold-viz config of its own
        (tmp_path / "camp" / "_study" / study_name).mkdir(parents=True)
        (tmp_path / "camp" / "_study" / study_name / "study_baseline_config.json").write_text(json.dumps({"frozen": {"manifold_viz": {"stills": study_name}}, "live": {}}))
    return calls


def test_main_renders_every_launched_study_of_a_campaign(tmp_path, monkeypatch) -> None:
    # CAMP: every study with an artifacts dir, in name order -- under `snapshot`, each with its own frozen config
    # (STUDY/study_baseline_config.json)
    calls = _stub_main(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["regen_manifold_viz", "camp", "snapshot"])

    rmv.main()

    assert calls == [("study", ("camp", "study"), {"stills": "study"}),
                     ("study", ("camp", "study2"), {"stills": "study2"})]


@pytest.mark.parametrize("phase, expected", [("screen", "trial"), ("test", "test")])
def test_main_renders_one_trial_by_its_path(tmp_path, monkeypatch, phase, expected) -> None:
    # a trial's path under artifacts/: that trial alone, under its study's snapshot
    calls = _stub_main(tmp_path, monkeypatch)
    target = f"camp/_study/study2/_phase/{phase}/{_TRIAL_REL}"
    monkeypatch.setattr(sys, "argv", ["regen_manifold_viz", target, "snapshot"])

    rmv.main()

    assert calls == [(expected, tmp_path / target, {"stills": "study2"})]


@pytest.mark.parametrize("argv", [[], ["camp/study"], ["camp/_study/study/_phase/screen"], ["camp", "camp2"]])
def test_main_takes_a_campaign_or_a_trial_path_only(tmp_path, monkeypatch, argv) -> None:
    calls = _stub_main(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["regen_manifold_viz", *argv])

    with pytest.raises(SystemExit, match="usage"):
        rmv.main()
    assert calls == []


def test_main_exits_on_an_unknown_campaign(tmp_path, monkeypatch) -> None:
    calls = _stub_main(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["regen_manifold_viz", "nope"])

    with pytest.raises(SystemExit, match="no such campaign"):
        rmv.main()
    assert calls == []
