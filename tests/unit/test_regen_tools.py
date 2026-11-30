import sys

import pytest

from tools import regen_learning_curves, regen_stats


def _launched(tmp_path, *study_names) -> None:
    for study_name in study_names:
        (tmp_path / "camp" / "_study" / study_name).mkdir(parents=True)


def test_regen_stats_covers_every_launched_study_of_the_campaign(tmp_path, monkeypatch) -> None:
    # CAMP: every study with an artifacts dir, in name order, all under the one live stats config
    monkeypatch.setattr(regen_stats, "paths", {"artifacts": tmp_path})
    monkeypatch.setattr(regen_stats, "get_config_stats", lambda: "cfg_stats")
    calls = []
    monkeypatch.setattr(regen_stats, "regen_study", lambda *args: calls.append(args))
    _launched(tmp_path, "b", "a")
    monkeypatch.setattr(sys, "argv", ["regen_stats", "camp"])

    regen_stats.main()

    assert calls == [("camp", "a", "cfg_stats"), ("camp", "b", "cfg_stats")]


def test_regen_learning_curves_covers_every_launched_study_of_the_campaign(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(regen_learning_curves, "paths", {"artifacts": tmp_path})
    calls = []
    monkeypatch.setattr(regen_learning_curves, "regen_learning_curves", lambda *args: calls.append(args))
    _launched(tmp_path, "b", "a")
    monkeypatch.setattr(sys, "argv", ["regen_learning_curves", "camp"])

    regen_learning_curves.main()

    assert calls == [("camp", "a"), ("camp", "b")]


@pytest.mark.parametrize("tool", [regen_stats, regen_learning_curves])
@pytest.mark.parametrize("argv, match", [([], "usage"), (["camp", "camp2"], "usage"), (["nope"], "no such campaign")])
def test_regen_tools_take_one_campaign(tmp_path, monkeypatch, tool, argv, match) -> None:
    monkeypatch.setattr(tool, "paths", {"artifacts": tmp_path})
    monkeypatch.setattr(regen_stats, "get_config_stats", lambda: "cfg_stats")
    _launched(tmp_path, "a")
    monkeypatch.setattr(sys, "argv", [tool.__name__, *argv])

    with pytest.raises(SystemExit, match=match):
        tool.main()
