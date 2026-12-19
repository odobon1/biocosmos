import errno
import json
import multiprocessing
import os
import platform
import sys

from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import pytest

from utils import utils
from utils.utils import atomic_write, load_pickle, palettize, save_json, save_npz, save_pickle, save_png, shuffle_list, tmp_fpath, update_json, wrap_lines
from utils.log import PrintLog
from utils.timing import RunningMean
from utils.text import get_text_template


def test_running_mean_tracks_average() -> None:
    mean = RunningMean()

    for value in [2.0, 4.0, 6.0, 8.0]:
        mean.update(value)

    assert mean.n == 4
    assert mean.value() == 5.0


def test_shuffle_list_is_seeded_and_non_mutating() -> None:
    values = [1, 2, 3, 4, 5]

    shuffled_a = shuffle_list(values, seed=17)
    shuffled_b = shuffle_list(values, seed=17)

    assert shuffled_a == shuffled_b
    assert values == [1, 2, 3, 4, 5]
    assert shuffled_a != values


def test_get_text_template_returns_known_templates() -> None:
    train_template = get_text_template("train")
    leps_template = get_text_template("train", dataset="leps")
    bioclip_template = get_text_template("sci", dataset="cub")

    assert isinstance(train_template, list)
    assert train_template[0] == ["", "a photo of "]
    assert leps_template[-1] == ["", " butterfly"]
    assert bioclip_template == [["a photo of $SCI$"]]


def test_printlog_eval_handles_missing_loss_key() -> None:
    class _EvalPipe:
        partitions = ["id"]

    eval_metrics = {
        "scores": {
            "native": {
                "id": {"map": {"i2t": 0.1, "i2i": 0.2, "t2i": 0.3}, "acc": {"i2t": 0.4}},
                "comp": {"map": {"global": 0.2, "i2i": 0.2, "id": 0.2}},
            },
            "joint-macro": {
                "id": {"map": {"i2t": 0.13, "i2i": 0.23, "t2i": 0.33}, "acc": {"i2t": 0.43}},
                "comp": {"map": {"global": 0.23, "i2i": 0.23, "id": 0.23}},
            },
        },
        "loss_raw": {"id": None},
        "sim_targ": {"id": None, "comb": None},
    }

    PrintLog.eval(eval_metrics, _EvalPipe(), {"native": "Standard", "joint-macro": "GZSL"})


def test_printlog_eval_prints_the_combined_sim_targ_point_stats(capsys) -> None:
    # the Sim/Targ block reads the point stats over every partition's chunks together (sim_targ's comb)
    class _EvalPipe:
        partitions = ["id"]

    comb = {f"{prefix}_{stat}": val for prefix in ("sim", "targ")
            for stat, val in (("min", -0.5), ("max", 0.9), ("median", 0.1), ("mean", 0.12))}
    eval_metrics = {
        "scores": {"native": {"comp": {"map": {"global": 0.2, "i2i": 0.2, "id": 0.2}}}},
        "loss_raw": {"id": 0.7},
        "sim_targ": {"id": comb, "comb": comb},
    }

    PrintLog.eval(eval_metrics, _EvalPipe(), {"native": "Standard"})

    assert "min=-0.5000 max= 0.9000 med= 0.1000 mean= 0.1200" in capsys.readouterr().out


def test_printlog_eval_blocks_follow_the_eval_regimes_in_play(capsys) -> None:
    # one composite block per regime in play, under its reported name; a regime switched off has no
    # scores subtree at all, so a stale block would KeyError rather than print blank
    class _EvalPipe:
        partitions = ["id"]

    eval_metrics = {
        "scores": {
            "native": {"comp": {"map": {"global": 0.2, "i2i": 0.2, "id": 0.2}}},
            "joint-macro": {"comp": {"map": {"global": 0.23, "i2i": 0.23, "id": 0.23}}},
        },
        "loss_raw": {"id": None},
        "sim_targ": {"id": None, "comb": None},
    }

    PrintLog.eval(eval_metrics, _EvalPipe(), {"native": "Standard", "joint-macro": "GZSL"})

    printout = capsys.readouterr().out
    assert "Standard Composite mAP" in printout
    assert "GZSL Composite mAP" in printout
    assert "Native" not in printout and "Joint" not in printout


def test_save_npz_round_trips_and_leaves_no_tmp(tmp_path) -> None:
    fpath = tmp_path / "projections.npz"

    save_npz(fpath, a=np.arange(3), b=np.ones((2, 2)))

    with np.load(fpath) as npz:
        assert npz["a"].tolist() == [0, 1, 2]
        assert npz["b"].shape == (2, 2)
    assert list(tmp_path.iterdir()) == [fpath]  # the tmp file was renamed away, not left behind


def test_save_npz_killed_mid_write_leaves_the_existing_file_intact(tmp_path, monkeypatch) -> None:
    # the atomicity save_npz exists for: a render worker terminated mid-rewrite (campaign runner replan,
    # watchdog cancellation) must leave the previously-good cache in place, never a torn npz
    fpath = tmp_path / "projections.npz"
    save_npz(fpath, a=np.arange(3))

    def torn_savez(f, **arrays):
        f.write(b"PK\x03\x04 torn")  # a few bytes land, then the kill
        raise KeyboardInterrupt

    monkeypatch.setattr("utils.utils.np.savez", torn_savez)
    with pytest.raises(KeyboardInterrupt):
        save_npz(fpath, a=np.arange(5))

    with np.load(fpath) as npz:
        assert npz["a"].tolist() == [0, 1, 2]  # the pre-rewrite cache, readable


def test_tmp_fpath_is_unique_across_nodes_and_processes(tmp_path) -> None:
    # the temp name an atomic write goes through carries the node as well as the pid: two writers of one target on
    # different nodes of a shared filesystem can share a pid, and must not share a temp file
    fpath = tmp_path / "phase_metadata.json"
    assert tmp_fpath(fpath) == tmp_path / f"phase_metadata.json.{platform.node()}.{os.getpid()}.tmp"


def test_atomic_write_publishes_only_a_finished_file(tmp_path) -> None:
    fpath = tmp_path / "state.bin"
    fpath.write_bytes(b"old")

    with atomic_write(fpath) as f:
        f.write(b"new")
        assert fpath.read_bytes() == b"old"  # nothing is published until the write is whole

    assert fpath.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [fpath]  # the temp file was renamed into place


@pytest.mark.parametrize("fail_at", ["write", "fsync", "replace"])
def test_atomic_write_that_fails_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch, fail_at) -> None:
    # a full disk can surface at any step of the write (on NFS, as late as the fsync): whichever it is, the target
    # is still the old file -- the only valid copy is never the one being written -- and the partial temp is gone
    fpath = tmp_path / "state.bin"
    fpath.write_bytes(b"old")

    def enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    if fail_at != "write":
        monkeypatch.setattr(f"utils.utils.os.{fail_at}", enospc)
    with pytest.raises(OSError) as exc:
        with atomic_write(fpath) as f:
            f.write(b"new, but only part of it")
            if fail_at == "write":
                enospc()

    assert exc.value.errno == errno.ENOSPC
    monkeypatch.undo()
    assert fpath.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [fpath]


def test_save_pickle_killed_mid_write_leaves_the_existing_file_intact(tmp_path, monkeypatch) -> None:
    # save_pickle publishes atomically too: a trial killed while rewriting data_trial.pkl leaves the last whole one
    fpath = tmp_path / "data_trial.pkl"
    save_pickle({"n": 1}, fpath)

    def torn_dump(obj, f):
        f.write(b"\x80\x04 torn")
        raise KeyboardInterrupt

    monkeypatch.setattr("utils.utils.pickle.dump", torn_dump)
    with pytest.raises(KeyboardInterrupt):
        save_pickle({"n": 2}, fpath)

    monkeypatch.undo()
    assert load_pickle(fpath) == {"n": 1}
    assert list(tmp_path.iterdir()) == [fpath]


def test_update_json_writes_back_only_on_a_clean_exit(tmp_path) -> None:
    fpath = tmp_path / "phase_metadata.json"
    save_json({"n_crashes": {"other": 0}, "duration": "0-00:00:00"}, fpath)

    with update_json(fpath) as metadata:
        metadata["n_crashes"]["other"] += 1
    assert json.loads(fpath.read_text()) == {"n_crashes": {"other": 1}, "duration": "0-00:00:00"}

    with pytest.raises(RuntimeError):
        with update_json(fpath) as metadata:
            metadata["n_crashes"]["other"] += 1
            raise RuntimeError("the update did not finish")
    assert json.loads(fpath.read_text())["n_crashes"] == {"other": 1}  # a half-made update is not written


def _bump(fpath, key, n) -> None:
    for _ in range(n):
        with update_json(fpath) as metadata:
            metadata[key] += 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only: flock, fork")
def test_update_json_serializes_concurrent_writers(tmp_path) -> None:
    # the whole read-modify-write is one critical section: several processes updating one file at once -- two
    # of them the same counter, the others their own keys -- lose nothing. Without the lock, a writer's save
    # lands over the file another has read and not yet written back, and that other's update is gone.
    fpath = tmp_path / "phase_metadata.json"
    save_json({"shared": 0, "a": 0, "b": 0}, fpath)
    n = 150
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_bump, args=(fpath, key, n)) for key in ("shared", "shared", "a", "b")]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()

    assert [proc.exitcode for proc in procs] == [0, 0, 0, 0]
    assert json.loads(fpath.read_text()) == {"shared": 2 * n, "a": n, "b": n}
    assert sorted(p.name for p in tmp_path.iterdir()) == [".lock", "phase_metadata.json"]  # no temp file left behind


def test_wrap_lines_breaks_the_lines_that_dont_fit_at_their_underscores() -> None:
    # each '_' stays at the end of the line it closes; a line that fits is left as it is
    fits = lambda line: len(line) <= 10
    assert wrap_lines("short\naaa_bbb_ccc_ddd_eee\nx_y", fits) == "short\naaa_bbb_\nccc_ddd_\neee\nx_y"


def test_wrap_lines_keeps_a_piece_that_doesnt_fit_by_itself_whole() -> None:
    fits = lambda line: len(line) <= 5
    assert wrap_lines("ab_abcdefghijkl_cd\nno separators here", fits) == "ab_\nabcdefghijkl_\ncd\nno separators here"



def test_palettize_keeps_an_image_of_few_colours_exactly() -> None:
    # no more colours than a palette holds: the palette image is the image, pixel for pixel
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (200, 3), dtype=np.uint8)[rng.integers(0, 200, (40, 60))]
    img = palettize(rgb)
    assert img.mode == "P"
    assert np.array_equal(np.asarray(img.convert("RGB")), rgb)


def test_palettize_keeps_the_most_common_colours_exactly(monkeypatch) -> None:
    # more colours than a palette holds: the most common ones -- as many as the palette reserves for them -- come out
    # exactly, and every pixel takes the palette colour nearest its own
    monkeypatch.setattr(utils, "_PNG_N_EXACT", 3)
    rng = np.random.default_rng(0)
    rgb = np.empty((60, 100, 3), dtype=np.uint8)
    rgb[:20], rgb[20:40], rgb[40:] = (213, 161, 11), (159, 159, 159), (43, 106, 253)  # three flat fills, close to no other colour
    rare = rng.permutation(60 * 100)[:1500]  # 1500 pixels scattered over them, (all but surely) a colour apiece
    rgb.reshape(-1, 3)[rare] = rng.integers(0, 256, (1500, 3), dtype=np.uint8)
    img = palettize(rgb)
    out = np.asarray(img.convert("RGB"))
    flat = np.ones(60 * 100, dtype=bool)
    flat[rare] = False
    assert img.mode == "P"
    assert np.array_equal(out.reshape(-1, 3)[flat], rgb.reshape(-1, 3)[flat])
    palette = np.asarray(img.getpalette(), dtype=int).reshape(-1, 3)
    dists = ((rgb.reshape(-1, 1, 3).astype(int) - palette) ** 2).sum(-1)  # (pixel, palette colour)
    assert np.array_equal(((out.astype(int) - rgb) ** 2).sum(-1).reshape(-1), dists.min(1))


def test_save_png_writes_the_figure_as_a_palette_png(tmp_path) -> None:
    # the figure's raster at the dpi asked, palettized, the dpi recorded in the file
    save_png(Figure(figsize=(2, 1), facecolor="#336699"), tmp_path / "fig.png", 50)
    with Image.open(tmp_path / "fig.png") as img:
        assert img.mode == "P" and img.size == (100, 50)
        assert [round(v) for v in img.info["dpi"]] == [50, 50]
        assert np.array_equal(np.unique(np.asarray(img.convert("RGB")).reshape(-1, 3), axis=0), [[0x33, 0x66, 0x99]])
