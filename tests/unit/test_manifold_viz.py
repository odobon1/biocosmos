import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from PIL import Image

from utils import manifold_viz
from utils.manifold_viz import (_class_coms, _class_rows, _eval_label, _hbeta_search, _knn, _orient, _save_gif_stream,
                            _sparse_joint_p, _tsne_torch, compute_pca, compute_umap, orient_pca, orient_proj)


def _blob(n=300, d=16, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, d)


def test_knn_excludes_self_and_sorts_ascending() -> None:
    X = _blob()
    d2, idx = _knn(X, X, k=20, r0=0, chunk=64)  # chunk < n exercises the chunk boundary
    assert (idx != torch.arange(X.shape[0])[:, None]).all()  # self never its own neighbor
    assert (d2.diff(dim=1) >= 0).all()  # nearest-first
    assert (d2 >= 0).all()


def test_hbeta_search_hits_target_perplexity() -> None:
    # the binary search tunes each row's Gaussian so the conditional distribution's Shannon
    # entropy equals log(perplexity)
    perplexity = 25.0
    X = _blob()
    d2, _ = _knn(X, X, k=int(3 * perplexity), r0=0, chunk=1000)
    P = _hbeta_search(d2, perplexity)
    assert torch.allclose(P.sum(1), torch.ones(X.shape[0]), atol=1e-5)  # rows normalized
    H = -(P * P.clamp_min(1e-30).log()).sum(1)
    assert torch.allclose(H, torch.full_like(H, math.log(perplexity)), atol=1e-3)


def test_sparse_joint_p_is_symmetric_and_sums_to_one() -> None:
    n, k = 300, 60
    X = _blob(n)
    d2, idx = _knn(X, X, k=k, r0=0, chunk=1000)
    rowptr, cols, vals = _sparse_joint_p(d2, idx, 20.0, n, 0, [n])
    assert rowptr[-1].item() == len(cols) == len(vals) <= 2 * n * k
    assert (vals > 0).all()
    P = torch.zeros((n, n))
    P[torch.repeat_interleave(torch.arange(n), rowptr.diff()), cols] = vals
    assert torch.equal(P, P.t())  # exact: symmetrization emits each edge with its transpose
    assert abs(P.sum().item() - 1.0) < 1e-5  # joint distribution


def test_tsne_separates_gaussian_clusters() -> None:
    torch.manual_seed(1)
    centers = torch.tensor([[20.0] * 10, [-20.0] * 10, [20.0] * 5 + [-20.0] * 5])
    X = torch.cat([c + torch.randn(60, 10) for c in centers])
    init = (X[:, :2] / X[:, 0].std() * 1e-4).numpy().astype(np.float32)
    Y = _tsne_torch(X, init, perplexity=30.0, chunk_elems=1 << 20, n_iter=300, device="cpu")
    assert Y.shape == (180, 2) and np.isfinite(Y).all()
    lab = np.repeat([0, 1, 2], 60)
    cents = np.stack([Y[lab == i].mean(0) for i in range(3)])
    intra = max(np.linalg.norm(Y[lab == i] - cents[i], axis=1).mean() for i in range(3))
    inter = min(np.linalg.norm(cents[i] - cents[j]) for i in range(3) for j in range(i + 1, 3))
    assert inter > 3 * intra, f"clusters not separated: inter={inter:.2f} intra={intra:.2f}"


_UMAP_CFG = {"n-neighbors": 15, "min-dist": 0.1, "n-iter": 200}


def test_umap_separates_gaussian_clusters() -> None:
    # UMAP is the one method fit outside the training loop (post-trial, on CPU); this pins the
    # compute_umap contract -- (N, 2) float32 out, and structure actually preserved.
    rng = np.random.default_rng(1)
    centers = rng.normal(scale=8.0, size=(3, 10))
    X = np.concatenate([c + rng.normal(scale=0.4, size=(60, 10)) for c in centers]).astype(np.float32)
    Y = compute_umap(X, _UMAP_CFG, compute_pca(X))
    assert Y.shape == (180, 2) and Y.dtype == np.float32 and np.isfinite(Y).all()
    lab = np.repeat([0, 1, 2], 60)
    cents = np.stack([Y[lab == i].mean(0) for i in range(3)])
    intra = max(np.linalg.norm(Y[lab == i] - cents[i], axis=1).mean() for i in range(3))
    inter = min(np.linalg.norm(cents[i] - cents[j]) for i in range(3) for j in range(i + 1, 3))
    assert inter > 3 * intra, f"clusters not separated: inter={inter:.2f} intra={intra:.2f}"


def test_umap_output_is_origin_centered() -> None:
    # everything downstream assumes an origin-centered layout the way _tsne_torch produces: orient_proj
    # rotates about the origin with no translation term, and _square_limits frames _RIGID methods
    # symmetrically about it. umap-learn does not center its own output, so compute_umap must.
    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 10)).astype(np.float32)
    Y = compute_umap(X, _UMAP_CFG, compute_pca(X))
    radius = np.linalg.norm(Y, axis=1).mean()
    assert np.allclose(Y.mean(axis=0), 0.0, atol=1e-4 * max(radius, 1.0)), Y.mean(axis=0)


def test_umap_honors_the_supplied_init() -> None:
    # the eval sequence chains each fit's init off the previous eval's layout, so a compute_umap that
    # ignored `init` would silently disable that continuity -- assert the init actually reaches the fit.
    rng = np.random.default_rng(2)
    X = rng.normal(size=(150, 10)).astype(np.float32)
    a = compute_umap(X, _UMAP_CFG, compute_pca(X))
    b = compute_umap(X, _UMAP_CFG, (rng.normal(size=(150, 2)) * 50).astype(np.float32))
    assert not np.allclose(a, b, atol=1e-3)


def test_tsne_is_deterministic() -> None:
    X = _blob(150)
    init = (X[:, :2] / X[:, 0].std() * 1e-4).numpy().astype(np.float32)
    Y1 = _tsne_torch(X, init, perplexity=15.0, chunk_elems=1 << 20, n_iter=60, device="cpu")
    Y2 = _tsne_torch(X, init, perplexity=15.0, chunk_elems=1 << 20, n_iter=60, device="cpu")
    assert np.array_equal(Y1, Y2)


def _labelled_layout(n_per=40, n_cls=5, seed=0):
    """A 2D layout with well-separated per-class clusters -- distinct class CoMs are what both
    orientation routines align on."""
    rng = np.random.default_rng(seed)
    centers = np.array([[np.cos(2 * math.pi * i / n_cls), np.sin(2 * math.pi * i / n_cls)] for i in range(n_cls)]) * 5
    proj = np.concatenate([c + rng.normal(scale=0.2, size=(n_per, 2)) for c in centers])
    labels = [f"c{i}" for i in range(n_cls) for _ in range(n_per)]
    return proj, labels


def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def test_class_coms_equal_the_per_class_mask_mean_bitwise() -> None:
    # the CoMs drive the orientation transform, so the grouped computation must reproduce the per-class
    # boolean-mask mean exactly (not just closely) -- on interleaved labels, in both dtypes orientation sees
    rng = np.random.default_rng(0)
    labels = [f"c{i}" for i in rng.integers(0, 37, size=500)]
    vals, counts, rows = _class_rows(labels)
    assert list(vals) == sorted(set(labels)) and [len(r) for r in rows] == list(counts)
    for proj in (rng.normal(size=(500, 2)).astype(np.float32), rng.normal(size=(500, 2))):
        coms = _class_coms(proj, vals, rows)
        assert list(coms) == list(vals)
        for v in vals:
            assert np.array_equal(coms[v], proj[np.asarray(labels) == v].mean(axis=0))


def test_orient_proj_undoes_rotation_and_reflection() -> None:
    proj, labels = _labelled_layout()
    _, ref = orient_proj(proj, labels)  # first eval bootstraps the canonical frame
    # the same layout, rotated AND mirrored, must come back to the bootstrapped frame
    mangled = (proj @ _rot(1.1)) * np.array([-1.0, 1.0])
    oriented, _ = orient_proj(mangled, labels, ref, tau=1.0)
    base, _ = orient_proj(proj, labels, ref, tau=1.0)
    assert np.allclose(oriented, base, atol=1e-6)


def test_orient_pca_undoes_sign_flips_without_rotating() -> None:
    proj, labels = _labelled_layout()
    _, ref = orient_pca(proj, labels)
    for flip in ([-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]):
        oriented, _ = orient_pca(proj * np.array(flip), labels, ref, tau=1.0)
        assert np.allclose(oriented, proj, atol=1e-6)  # flip removed, layout otherwise untouched


def test_orient_pca_leaves_rotation_alone() -> None:
    # PCA's axes are meaningful: a rotated layout must NOT be rotated back (only signs are in play),
    # which is what separates orient_pca from orient_proj.
    proj, labels = _labelled_layout()
    _, ref = orient_pca(proj, labels)
    rotated = proj @ _rot(0.7)
    oriented, _ = orient_pca(rotated, labels, ref, tau=1.0)
    assert np.allclose(np.abs(oriented), np.abs(rotated), atol=1e-6)
    assert not np.allclose(oriented, proj, atol=1e-2)


def test_orient_dispatches_rigid_for_tsne_umap_and_sign_only_for_pca() -> None:
    proj, labels = _labelled_layout()
    rotated = proj @ _rot(0.9)
    refs = {m: _orient(m, proj, labels, None, 1.0)[1] for m in ("PCA", "t-SNE", "UMAP")}
    for method in ("t-SNE", "UMAP"):  # rigid: the rotation is undone -> lands where unrotated proj lands
        oriented, _ = _orient(method, rotated, labels, refs[method], 1.0)
        expected, _ = _orient(method, proj, labels, refs[method], 1.0)
        assert np.allclose(oriented, expected, atol=1e-6), method
    oriented, _ = _orient("PCA", rotated, labels, refs["PCA"], 1.0)  # sign-only: the rotation survives
    expected, _ = _orient("PCA", proj, labels, refs["PCA"], 1.0)
    assert not np.allclose(oriented, expected, atol=1e-2)


def test_orient_is_idempotent_on_an_already_aligned_layout() -> None:
    proj, labels = _labelled_layout()
    for method in ("PCA", "t-SNE", "UMAP"):
        oriented, ref = _orient(method, proj, labels, None, 1.0)
        again, _ = _orient(method, oriented, labels, ref, 1.0)
        assert np.allclose(again, oriented, atol=1e-6), method


def test_eval_label_marks_base_best_and_selected() -> None:
    # 'Eval <k>' off the eval dir's name, marked (base) at checkpoint 0 and (best) / (selected) at the chkpt record's
    # own-best / coord-selected indices (in that order when they coincide); unset (None) before the coord has selected
    chkpt = {"sel": 2, "best": 0}
    assert _eval_label("0", chkpt) == "Eval 0 (base, best)"
    assert _eval_label("1", chkpt) == "Eval 1"
    assert _eval_label("2", chkpt) == "Eval 2 (selected)"
    assert _eval_label("3", {"sel": 3, "best": 3}) == "Eval 3 (best, selected)"
    assert _eval_label("0", {"sel": None, "best": None}) == "Eval 0 (base)"


def test_save_gif_stream_holds_each_frame_for_its_duration(tmp_path) -> None:
    # one duration per streamed frame, in order -- render_evolution passes gif.frame-dur.long at the marked evals
    frames = [Image.new("RGB", (8, 8), c) for c in ("red", "green", "blue")]
    fpath = tmp_path / "evo.gif"
    _save_gif_stream(iter(frames), fpath, [3000, 1500, 3000])
    with Image.open(fpath) as im:
        durations = []
        for i in range(im.n_frames):
            im.seek(i)
            durations.append(im.info["duration"])
    assert durations == [3000, 1500, 3000]



@pytest.mark.parametrize("on", [("2panel",), ("7panel",), ("2panel", "7panel", "6panel"), ()])
def test_render_grids_emits_the_panel_groups_toggled_on(tmp_path, monkeypatch, on) -> None:
    # the plot-2panel / plot-7panel / plot-6panel toggles decide which panel groups an eval's render draws: each
    # group's outputs land under its own dir, for every method
    jobs = []
    monkeypatch.setattr(manifold_viz, "_parallel_render", jobs.extend)
    rng = np.random.default_rng(0)
    n_id, n_ood = 6, 4
    projs = {key: rng.normal(size=(n, 2)) for key, n in (("id", n_id), ("ood", n_ood), ("joint", n_id + n_ood))}
    color = lambda labels: {label: (0.1, 0.2, 0.3) for label in labels}
    cfg_manifold_viz = {"bg-color": "white", **{f"plot-{group}": group in on for group in ("2panel", "7panel", "6panel")}}

    manifold_viz._render_grids(
        {method: projs for method in manifold_viz._METHODS}, ["a", "b"] * 3, ["c", "d"] * 2, ["p"] * n_id, ["q"] * n_ood,
        color("abcd"), color("pq"), ["few"] * n_id, color(["few", manifold_viz._OOD_LABEL]), {},
        tmp_path, cfg_manifold_viz, manifold_viz.VizContext("arm", "coord", "cub", "main", "val"), "Eval 1",
    )

    fpaths = [next(arg for arg in args if isinstance(arg, Path)) for _, args in jobs]
    assert {fpath.relative_to(tmp_path).parts[0] for fpath in fpaths} == set(on)


def _canvas(kind, coord, tag="Eval 1"):
    """(figure, suptitle text) of a manifold grid titled for `coord`: a per-method leaf/penult pair ('pair'), the
    2x4 composite ('composite') or the cross-method grid ('cross')."""
    viz_context = manifold_viz.VizContext("Arm", coord, "cub", "main", "val")
    legend_by_role = {"leaf": ("text", "leaf"), "penult": ("text", "penult"), "nshot": ("legend", [("few", "black")])}
    box = ((-1.0, 1.0), (-1.0, 1.0))
    if kind == "cross":
        suptitle = manifold_viz._manifold_title(None, viz_context, "ID", tag)
        limits = {(method, stem): box for method in manifold_viz._METHODS for stem in ("id_leaf", "id_penult")}
        style = manifold_viz.RenderStyle(None, 1, legend_by_role, None)
        fig, _ = manifold_viz._6panel_canvas("id_leaf", "id_penult", limits, suptitle, manifold_viz._DPI, style)
    else:
        grid = [["id_leaf", "id_penult"]] if kind == "pair" else manifold_viz._GRID
        suptitle = manifold_viz._manifold_title("PCA", viz_context, "ID", tag)
        col_titles = None if kind == "pair" else manifold_viz._COMPOSITE_COL_TITLES
        style = manifold_viz.RenderStyle("PCA", 1, legend_by_role, None, col_titles)
        fig, _ = manifold_viz._composite_canvas(grid, {stem: box for stem in manifold_viz._stems_of(grid)}, suptitle,
                                                manifold_viz._DPI, style)
    fig.canvas.draw()
    return fig, suptitle


@pytest.mark.parametrize("kind", ["pair", "composite", "cross"])
def test_a_long_coord_name_wraps_inside_the_figure_and_clear_of_the_plots(kind) -> None:
    # a coord name wider than the figure wraps at its '_' separators, and the figure grows by the lines that adds:
    # the suptitle stays inside the figure and above the plots (and their column headers), whose cells keep their size
    coord_long = "_".join(f"Var{idx}--{idx}e-5" for idx in range(30))
    fig_short, _ = _canvas(kind, "LR--6e-5")
    fig, suptitle = _canvas(kind, coord_long)

    def check(fig):
        text = fig.texts[0]  # the suptitle
        box = text.get_window_extent()
        tops = [max(ax.get_window_extent().y1, ax.title.get_window_extent().y1) for ax in fig.axes if ax.axison]
        assert fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
        assert box.y0 >= max(tops)
        return text.get_text()

    assert check(fig_short).count("\n") == suptitle.count("\n")  # a title that fits is drawn as it is
    drawn = check(fig)
    assert drawn.count("\n") > suptitle.count("\n") and drawn.replace("_\n", "_") == suptitle
    cells = lambda fig: [ax.get_window_extent().size for ax in fig.axes if ax.axison]
    assert np.allclose(cells(fig), cells(fig_short))

    # an evolving GIF retitles its one canvas for every frame (the eval tag changes): the retitled frame holds too
    manifold_viz._set_suptitle(fig, manifold_viz._manifold_title(None if kind == "cross" else "PCA",
                               manifold_viz.VizContext("Arm", coord_long, "cub", "main", "val"), "ID", "Eval 12 (best, selected)"),
                               fig.subplotpars.left)
    fig.canvas.draw()
    assert check(fig).count("\n") == drawn.count("\n")
    plt.close(fig)
    plt.close(fig_short)
