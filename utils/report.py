"""
Study reporting/presentation: per-coord metric-stats aggregation + checkpoint selection
(_dataset/DATASET/_arm/ARM/_coord/COORD/coord_summary/), the per-eval-regime composite-score summary
tables + convergence plots at every cross-coord level -- per arm (_arm/ARM/arm_summary/performance/), per dataset
(_dataset/DATASET/dataset_summary/performance/, each arm at its best coord) -- each
{scores,convergence}.png + secondary/{scores,convergence}_REGIME.png (a screening arm's also scores-hpo2d_VAR1_VAR2.png:
its coords' Global mAP gridded over each pair of the variables hpo-coords sweeps), beside each level's logit-scale tables
({scale,logscale}/table.png one dir up over the 1-loss rows, {scale1,scale2,logscale1,logscale2}/table.png over the
rows under separate logit scalars: the trials' scale at its init / selected / best / final checkpoints), the phase
workbooks (phase_summary/{armcoords,arms}/CAMP_STUDY_PHASE-<kind>.xlsx + secondary/CAMP_STUDY_PHASE-<kind>_REGIME.xlsx,
mAP / Acc / scale / logscale (split alike) / HW sheets; arms/ only in the refine phase), the test
workbooks (artifacts/CAMP/_study/STUDY/_phase/test/phase_summary/arms/CAMP_STUDY_test-arms.xlsx + secondary/CAMP_STUDY_test-arms_REGIME.xlsx
+ per-dataset score tables
_dataset/DATASET/dataset_summary/performance/{scores,secondary/scores_REGIME}.png, from the score files test.py writes), per-trial
learning-curve plots, each arm's coords' logit-scale and pair-entropy panels stacked into strip figures
(_arm/ARM/arm_summary/coord_strips/) -- and, for an arm sweeping lr.init x loss.logits.scalars.scale.init, its coords'
logit scales overlaid on one axes coloured by lr (_arm/ARM/arm_summary/{scale,logscale}/{trials/TRIAL_IDX,agg}/convergence.png)
-- and each finished arm's best coord's copy of its
learning curves + eval/{best,sel}/ (_arm/ARM/arm_summary/best_coord/) -- all
under one phase dir of the study (artifacts/CAMP/_study/STUDY/_phase/PHASE/,
ArtifactManager.dpath_phase). The phase's phase_metadata.json 'matrix' ({dataset: {arm: [coords]}}) is the
planned (dataset, arm, coord) set every sweep gate and table row here keys off: every arm x coord in the
screening phase, each arm's picked coord in the refine phase; its 'coords' ({coord: overrides}) the planned
coords' hpo-coords overrides, which the hpo2d tables take their variables off. Everything here renders from artifacts already
on disk and reads its paths from ArtifactManager; trial/checkpoint state I/O lives in utils/train.py.
"""

import itertools
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"  # Computer Modern for math ylabels (LaTeX look)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from matplotlib.ticker import (
    AutoLocator,
    FixedLocator,
    FormatStrFormatter,
    LogFormatterSciNotation,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    ScalarFormatter,
)
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from utils.config import fmt_name_value, regime_path, load_snapshot, name_value, thaw_aliases
from utils.ddp import rank0
from utils.manifold_viz import VizContext, render_eval
from utils.train import ArtifactManager, arm_lock, copy_viz, dpath_eval_seq, dpath_viz_cache, fpath_eval_scores, viz_plot_dirs
from utils.utils import (
    save_json,
    save_json_listview,
    save_pickle,
    load_pickle,
    load_json,
    save_png,
    update_json,
    wrap_lines,
)
from utils.paths import paths, DATASET_ALIAS2NAME

import pdb


# Every entry point here takes `eval_regimes` -- {regime key: reported name} for the regimes the study
# has in play (utils.config.eval_regimes, off reporting.yaml's frozen `eval` block). The key is the scores
# regime key and places the regime's artifacts (utils.config.regime_path: native's at the plain name, every
# other regime's under secondary/), the value the name titles and banners carry; every stats
# table/xlsx/plot artifact is rendered once per regime. `native` is always in the map, so anything that
# just needs SOME regime's file on disk reads native's plain-named one.

# "HW" table columns; _HW_LABELS key the per-trial dicts built by _collect_hw,
# _HW_CRASH_LABELS the per-row crash totals summed from the coord_metadata.json n_crashes it reads
# (one counter per _CRASH_KINDS cause, in _HW_CRASH_LABELS order)
_HW_LABELS = ("Time Trial", "Mean Time Train", "Mean Time Eval", "Peak RAM", "Peak VRAM")
_HW_CRASH_LABELS = ("Total Crashes RAM", "Total Crashes VRAM", "Total Crashes Other")
_CRASH_KINDS = ("ram", "vram", "other")
# the logit-scale tables' columns, keying the per-trial readings _trial_scales builds (lowercased): the scale at
# checkpoint 0, at the coord's selected checkpoint, at the trial's own best and at the last recorded batch
_SCALE_LABELS = ("Init", "Sel", "Best", "Final")
# the logit scale's two parameterizations -- alpha, the scale the logits carry, and log alpha, the parameter the
# model learns -- the one record every table and figure of it keys off: (the TrialData series, the artifact name, the
# title heading, the y-axis label, the series of its target-implied bound trio, the symbol those bound lines are
# labelled by)
_SCALE_PARAMS = (("scale", "scale", "Logit Scale α", r"$\alpha$", "scale_req", r"\alpha"),
                 ("logit_scale", "logscale", "Logit Log-Scale log α", r"$\log \alpha$", "log_scale_req", r"\log \alpha"))
# the logit-scale tables (the series read, the png / sheet name, the title heading), as two sets: for the rows
# recording the primary logit scale alone (a 1-loss arm), and for those recording loss2's term's own as well (separate
# logit scalars, loss.logits.scalars.shared false: the scale2 / logit_scale2 series), the two then numbered. A scope mixing
# both kinds of row renders both sets, each over its own rows (_scale_row_sets)
_SCALE_TABLES = (tuple((key, name, heading) for key, name, heading, *_ in _SCALE_PARAMS),
                 tuple(table for key, name, heading, *_ in _SCALE_PARAMS
                       for table in ((key, f"{name}1", f"{heading}₁"), (f"{key}2", f"{name}2", f"{heading}₂"))))

# Learning-curve palette for the eval panels. Three visual families, so the two orthogonal rollups
# of the same quantity don't read as peers: maroon = the Global headline (also _mark_best's star
# color), grayscale = the partition rollups (ID/OOD), hue = the modality rollups. The modality hues
# sit ~120 deg apart and dark enough to stay legible where lines bunch; I2I keeps Okabe-Ito's
# vermillion, which is both far from maroon and the safest partner for the other two under
# red-green color blindness. Linestyle still carries partition (solid ID, dashed OOD), and the line
# weights rank the families so Global reads as the answer rather than one line among six.
_COLOR_COMP = "maroon"
_COLOR_PARTITION = "#707070"
_COLOR_I2T = "#26418F"  # deep indigo blue
_COLOR_I2I = "#D55E00"  # vermillion
_COLOR_T2I = "#1B7837"  # dark forest green
_LW_COMP = 2.2
_LW_PARTITION = 1.8
_LW_MODALITY = 1.5

# Max heatmap columns in an S/P/Q strip before adjacent ones are folded together. Each recorded batch
# contributes one histogram column; once there are more than this, every 2 consecutive columns are
# averaged into one (then every 4, every 8, ...) so the strip keeps a readable cell width instead of
# collapsing into a smear. Columns therefore oscillate between this and half of it as training runs.
P_HEATMAP_HORIZONTAL_THRESHOLD = 128
# density colormaps: blues for the predictions and purples for the targets, both rising off the
# white page so empty bins vanish into it. Deeper and more saturated than matplotlib's Blues/Purples,
# whose muted tops leave a sparse strip washed out. The purple stops are the blue ones hue-rotated
# at the same saturation and lightness, so the two strips read as one style in two hues.
# The similarities' teals sit on the S Stats panel's hue (#008080), the strip right above theirs -- darkened
# rather than rotated like the purples: at the blues' saturation and lightness a teal is a pale cyan, three
# times the blues' luminance, and the strip washes out against the page.
_P_CMAP = LinearSegmentedColormap.from_list("p_density", ["#FFFFFF", "#4C7FE8", "#0A1FB0"])
_Q_CMAP = LinearSegmentedColormap.from_list("q_density", ["#FFFFFF", "#9A4CE8", "#5D0AB0"])
_S_CMAP = LinearSegmentedColormap.from_list("s_density", ["#FFFFFF", "#33B0B0", "#005A5A"])
# The embedding energies' vermillions and variances' magentas (emb_energy.png's / emb_var.png's strips): the blue
# stops hue-rotated at the same saturation and lightness, as the purples are.
_E_CMAP = LinearSegmentedColormap.from_list("e_density", ["#FFFFFF", "#E8734C", "#B0340A"])
_V_CMAP = LinearSegmentedColormap.from_list("v_density", ["#FFFFFF", "#E84CB4", "#B00A79"])
# most of the mass sits in one bin (a BCE run starts with every pair near 0), so a linear ramp would
# leave the rest invisible -- sqrt scaling lifts the sparse bins into view
_HIST_NORM = PowerNorm(gamma=0.5, vmin=0.0, vmax=1.0)
# panel background for the learning curves' line plots (the heatmap strips paint over their own)
_BG_LINE_PANEL = "#FAF7F0"
# the dL/dscale strips' attributions, in series order: the whole term (*), then its positive- (+) and
# negative- (-) target-mass shares -- black for the total, Okabe-Ito blue / vermillion for the pair
# (legible together, and under red-green color blindness)
_DSCALE_ATTRIBUTIONS = (("(*)", "black"), ("(+)", "#0072B2"), ("(-)", "#D55E00"))
# the dL/dscale aggs in panel-block order (utils.loss.infonce_batch_stats): the signed sum, then each magnitude
# -- per pair (sum_abs, A), per anchor row (row_abs, C) -- followed by its coherence ratio |sum| / magnitude
_DSCALE_AGGS = ("sum", "sum_abs", "ratio", "row_abs", "ratio_row")
_DSCALE_RATIO_AGGS = ("ratio", "ratio_row")
# The residual family (the dscale res / ures / ires strips, the KL figure's E_R / E_UR / E_IR) is
# exp(-2 alpha)-small against the order-one entries of p* and y it is built from, so what a batch's values are
# worth is a matter of PROVENANCE (resid_paths: the row fractions [hard closed form, feasible exact zero, plain
# p* - y subtraction]) and never of the value: an unvalidated residual can read as a noise floor, as an exact
# zero, or as a perfectly plausible number. One mark, hatched, on EVERY batch with rows off the subtraction --
# the general solver path, which carries no validated error estimate -- whatever the value reads; a batch whose
# rows all came off an exact path carries none, however small it reads. There is deliberately no magnitude
# test beside it: the term against the full gradient's magnitude is not an error estimate in either direction
# (small is not inaccurate; and A_full shrinks with the fit while the subtraction's error, set by p* and y
# themselves, does not -- a fitted alpha-25 batch read kl_ir = 0 against a true 2.3e-22 and sailed under it).
# The curve is always drawn -- the mark says how far to trust it, not that it is missing
_DSCALE_RES_COMPS = ("res", "ures", "ires")
# each decomposition comp's caption superscript (the scale / logscale figures' dscale panels, the sim_grad_entropy figure)
_COMP_SUPERSCRIPTS = {"full": "", "struct": r"^{\text{U}}", "res": r"^{\text{R}}", "ures": r"^{\text{UR}}", "ires": r"^{\text{IR}}"}
_RESID_UNVALIDATED = dict(facecolor="none", edgecolor="#C4B99F", hatch="////", linewidth=0, zorder=0)  # under the curves

def _fold_hist_columns(cols, threshold):
    """(folded columns, group size) for a P heatmap strip: one histogram per recorded batch folded
    down to at most `threshold` columns. The group size is the smallest power of two that fits the
    budget -- so columns average 1, then 2, then 4, ... consecutive batches, halving the strip each
    time it would overflow -- and each column is the bin-wise mean over its group. Only FULL groups
    are returned: a trailing remainder of fewer than `stride` batches is dropped rather than drawn
    as a column averaging fewer batches than its neighbours."""
    cols = np.asarray(cols, dtype=float)
    stride = 1
    while len(cols) // stride > threshold:
        stride *= 2
    n_full = len(cols) // stride
    grid = np.array([cols[i * stride:(i + 1) * stride].mean(axis=0) for i in range(n_full)])
    return grid, stride


def _train_hist_columns(cols, x):
    """A train strip's (columns, x edges): the per-batch histograms folded to at most P_HEATMAP_HORIZONTAL_THRESHOLD
    columns (_fold_hist_columns), column i spanning batches [i*stride, (i+1)*stride), so its edges sit at those
    batches' x. The last edge lands one past the final batch only when the groups tile the run exactly; there it
    extends by one mean batch step."""
    grid, stride = _fold_hist_columns(cols, P_HEATMAP_HORIZONTAL_THRESHOLD)
    step = (x[-1] - x[0]) / max(1, len(x) - 1)
    x_edges = np.array([x[i] if i < len(x) else x[-1] + step for i in (c * stride for c in range(len(grid) + 1))])
    return grid, x_edges


def _eval_hist_columns(cols, x):
    """A val strip's (columns, x edges): one column per eval, spanning the midpoints to its neighbours -- the evals'
    [first, last] epoch span tiled with every eval centred in its own column and the two end columns half-width (the
    base eval's starting at epoch 0, the final eval's ending at the final epoch), so the strip spans the same epochs
    as the train strips with no eval dropped or merged. Past P_HEATMAP_HORIZONTAL_THRESHOLD evals, consecutive evals
    fold into power-of-two groups as the train strips do, each column the bin-wise mean over its group and spanning
    its evals; the trailing partial group is kept (it holds the final eval) rather than dropped."""
    cols = np.asarray(cols, dtype=float)
    x = np.asarray(x, dtype=float)
    stride = 1
    while -(-len(cols) // stride) > P_HEATMAP_HORIZONTAL_THRESHOLD:  # ceil(n / stride) columns
        stride *= 2
    grid = np.array([cols[i:i + stride].mean(axis=0) for i in range(0, len(cols), stride)])
    edges = np.concatenate(([x[0]], 0.5 * (x[:-1] + x[1:]), [x[-1]]))  # per eval, the midpoints to its neighbours
    return grid, edges[[*range(0, len(cols), stride), len(cols)]]


def _band_label(spread_type):
    """A spread band's legend entry, the spread type in caps: '± STD' / '± STE'."""
    return f"± {spread_type.upper()}"

def _agg_label(spread_type, grids):
    """The aggregation a table's cells carry, named in its title and in the workbook banners: 'mean ± std' /
    'mean ± ste' where a cell of `grids` (the cell grids it heads) shows a spread -- one aggregating several trials --
    and plain 'mean' where none does, every cell being a single trial's."""
    if any(" ± " in cell for grid in grids for row in grid for cell in row):
        return f"mean ± {spread_type}"
    return "mean"

def _spread(nums, spread_type):
    spread = nums.std(ddof=1)
    return spread / np.sqrt(len(nums)) if spread_type == "ste" else spread

def _fmt_num(num):
    """A number as the stats files and table cells report it -- a score in percent, a logit-scale reading: to three
    decimals where that reads below 10 in magnitude ('7.072'), to two from 10 up ('55.00')."""
    text = f"{num:.3f}"
    return text if abs(float(text)) < 10 else f"{num:.2f}"

def _aggregate_metric_stats(values, spread_type):
    first = values[0]
    if isinstance(first, dict):
        return {k: _aggregate_metric_stats([v[k] for v in values], spread_type) for k in first}
    if len(values) == 1:
        return _fmt_num(values[0] * 100)
    nums = np.array(values)
    mean = nums.mean()
    spread = _spread(nums, spread_type)
    return f"{_fmt_num(mean * 100)} ± {_fmt_num(spread * 100)}"

def _listview_metric_stats(values):
    first = values[0]
    if isinstance(first, dict):
        return {k: _listview_metric_stats([v[k] for v in values]) for k in first}
    return [_fmt_num(v * 100) for v in values]

@rank0
def update_metric_stats(eval_regimes, cfg_stats):
    dpath_coord = ArtifactManager.dpath_coord
    dpath_metrics = dpath_coord / "coord_summary"
    for regime_key in eval_regimes:
        metric_dicts = []
        for dpath_trial in _trial_dpaths(dpath_coord):
            # update_chkpt_selection runs first and (re)writes eval/sel/ for
            # exactly the completed trials, so their presence still marks the set to aggregate
            fpath_metrics = fpath_eval_scores(dpath_trial / "eval" / "sel", regime_key)
            if not fpath_metrics.exists():
                continue
            metric_dicts.append(load_json(fpath_metrics))

        if not metric_dicts:
            return

        n_trials = len(metric_dicts)
        stats = {
            "n_trials": n_trials,
            **_aggregate_metric_stats(metric_dicts, cfg_stats.spread_type),
        }
        listview = {
            "n_trials": n_trials,
            **_listview_metric_stats(metric_dicts),
        }
        fpath_agg = regime_path(dpath_metrics, regime_key, "scores_agg", ".json")
        fpath_agg.parent.mkdir(parents=True, exist_ok=True)
        save_json(stats, fpath_agg)
        save_json_listview(listview, regime_path(dpath_metrics, regime_key, "scores_trials", ".json"))

def _dpath_coord(dataset, arm, coord):
    """The coord dir holding (arm, coord)'s trials on `dataset`: _dataset/DATASET/_arm/ARM/_coord/COORD."""
    return ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm / "_coord" / coord

def _title_lines(dataset, arm=None, coord=None):
    """The lines a stacked figure title carries under its heading, one apiece: the arm and the coord where the figure
    has one, then the dataset's name -- so an arm-level title reads heading / arm / dataset, a coord-level one
    heading / arm / coord / dataset and a dataset-level one heading / dataset."""
    return "\n".join([*(line for line in (arm, coord) if line is not None), DATASET_ALIAS2NAME[dataset]])

def _wrap_text(artist, width):
    """Wrap the lines of a figure's text (`artist`: a title's, a caption's or a legend entry's Text) that run wider than `width` (px)
    (wrap_lines), so a long coord name wraps instead of running off the figure. Returns the number of lines added."""
    renderer = artist.figure.canvas.get_renderer()
    text = artist.get_text()
    wrapped = wrap_lines(text, lambda line: renderer.get_text_width_height_descent(
        line, artist.get_fontproperties(), ismath=False)[0] <= width)
    artist.set_text(wrapped)
    return wrapped.count("\n") - text.count("\n")

def _chkpt_dpaths(dpath_trial):
    """[eval/all/0 (the base eval), eval/all/1, .., eval/all/<n_chkpts>] once the trial's FINAL eval is on disk,
    else None -- the trial-completion signal for every coord-level aggregation here. trial_metadata.json
    records n_chkpts, so the highest-numbered eval dir says whether the final eval has landed. A killed
    trial (kill-thresh; trial_metadata.json's killed flag, written right after its kill eval, which is
    then its last) is complete at that eval instead. (trial_metadata.json's `complete` can't serve: the
    runner sets it only after the trial's subprocess -- the selection and aggregation included -- has
    exited, so the trial that just finished would leave itself out.)

    Any trial but this process's own (ArtifactManager.dpath_trial) must also have been through a checkpoint
    selection (trial_metadata.json's chkpt, which a trial's own end-of-trial aggregation is the first to set, under
    the phase's report lock): trials can finish side by side (a job chain's workers), and one whose final eval has
    landed -- or is landing -- but whose own aggregation is still to come is not complete for anyone else yet: it
    has no eval/sel/ for the cross-coord tables to read, and its last eval dir may still be filling."""
    dpaths_eval = sorted(dpath_eval_seq(dpath_trial).glob("*"),
                         key=lambda dpath: int(dpath.name))
    if not dpaths_eval:
        return None
    metadata = load_json(dpath_trial / "trial_metadata.json")
    if not (int(dpaths_eval[-1].name) == metadata["n_chkpts"] or metadata["killed"]):
        return None
    mine = dpath_trial == ArtifactManager.dpath_trial
    return dpaths_eval if mine or metadata["chkpt"]["sel"] is not None else None

def _trial_dpaths(dpath_coord):
    """The coord's trial dirs (_trial/TRIAL_IDX), in trial order."""
    return sorted((dpath_coord / "_trial").iterdir(), key=lambda dpath: int(dpath.name))

def _trial_complete(dataset, arm, coord, trial_num):
    return _chkpt_dpaths(_dpath_coord(dataset, arm, coord) / "_trial" / str(trial_num)) is not None

def _matrix():
    """The phase's planned matrix, phase_metadata.json's 'matrix' ({dataset: {arm: [coords]}}, datasets and arms in
    study order): the (dataset, arm, coord) combos every sweep gate and table row here keys off (every arm x
    coord in the screening phase, each arm's picked coord in the refine phase)."""
    return load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["matrix"]

def _matrix_arms(matrix, datasets):
    """The planned arms over `datasets`, in study order."""
    return list(dict.fromkeys(arm for dataset in datasets for arm in matrix[dataset]))

def _matrix_arm_coords(matrix, datasets):
    """The planned (arm, coord) pairs over `datasets` (their union): arms in study order, each arm's coords in
    first-seen order across `datasets`' lists."""
    return [(arm, coord) for arm in _matrix_arms(matrix, datasets)
            for coord in dict.fromkeys(coord for dataset in datasets for coord in matrix[dataset][arm])]

def arm_complete(dataset, arm):
    """True once EVERY planned trial of `arm` on `dataset` is complete -- all its coords (the phase's
    matrix) across all the phase's seeds (phase_metadata.json's 'seeds'). Gates the arm's arm_summary/best_coord/
    mirror (update_best_coord)."""
    metadata = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")
    return all(
        _trial_complete(dataset, arm, coord, trial_num)
        for coord in metadata["matrix"][dataset][arm]
        for trial_num in range(1, len(metadata["seeds"]) + 1)
    )

def coord_complete(dataset, arm, coord):
    """True once EVERY planned trial of `coord` under `arm` on `dataset` is complete (all the phase's seeds), so
    its checkpoint selection is final. Gates the (selected) mark in the manifold-viz titles (tools.regen_manifold_viz)."""
    n_seeds = len(load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["seeds"])
    return all(_trial_complete(dataset, arm, coord, trial_num) for trial_num in range(1, n_seeds + 1))

def seed_sweep_complete(trial_num):
    """True once trial `trial_num` (the trial dir _trial/<trial_num>) is complete in EVERY planned (dataset, arm,
    coord) of the phase -- i.e. one full pass of the matrix; gates the phase_summary/ workbooks' re-render
    (train.py). The arm's and dataset's pngs have no such gate: they refresh at every trial completion."""
    return all(
        _trial_complete(dataset, arm, coord, trial_num)
        for dataset, arms in _matrix().items()
        for arm, coords in arms.items()
        for coord in coords
    )

def _mark_selected(ax, x, y, idx, color):
    """The selected checkpoint on a mean curve: a diamond on its point, its score printed above, the legend naming
    the checkpoint's index."""
    ax.plot(x, y, marker="D", color=color, markersize=3, linestyle="none", zorder=5, label=f"selected (chkpt {idx})")
    ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", color=color, fontsize=9,
                fontweight="bold")

def _finish_curve_png(fig, ax, title, ylabel, fpath, dpi):
    """Finish a single-axes curve png the way every epoch-axis curve plot here is styled -- the stacked title bold
    and flush left, a line wider than the axes (a long coord name) wrapped, bold axis labels over 'Epochs' -- and
    save it bbox-tight (a legend hung outside the axes, and the lines a wrapped title adds, stay in frame)."""
    _wrap_text(ax.set_title(title, fontsize=11, fontweight="bold", pad=12, loc="left"), ax.get_window_extent().width)
    ax.set_xlabel("Epochs", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    fpath.parent.mkdir(parents=True, exist_ok=True)
    save_png(fig, fpath, dpi, bbox_inches="tight")
    plt.close(fig)

_N_EPOCH_TICKS = 11  # the most whole-epoch ticks a checkpoint-curve plot's epoch axis carries before thinning

def _epoch_ticks(epochs_by_row, log):
    """Tick positions for a checkpoint-curve plot's epoch axis, `epochs_by_row` the rows' checkpoint epochs (the base
    eval's 0 leading each): the whole epochs a checkpoint lands on -- every epoch where n_chkpts is a multiple of
    n_epochs, every checkpoint where n_epochs is a multiple of n_chkpts (TrainConfig lets nothing else through) --
    thinned past _N_EPOCH_TICKS of them to multiples of their spacing: on a linear axis a uniform step of 1 / 2 / 5
    x 10^k times it, on a log axis the 1 / 2 / 5 x 10^k values themselves (the decades' natural ticks), 0 kept at
    the front and the last epoch at the end."""
    whole = sorted({float(e) for epochs in epochs_by_row for e in epochs if float(e).is_integer()})
    if len(whole) <= _N_EPOCH_TICKS:
        return whole
    spacing = whole[1] - whole[0]
    nice = [m * 10 ** k for k in range(10) for m in (1, 2, 5)]
    if log:
        ticks = [v for v in nice if v <= whole[-1] and v % spacing == 0]
        return [0.0, *ticks, *([whole[-1]] if whole[-1] > ticks[-1] else [])]
    step = next(spacing * m for m in nice if whole[-1] / (spacing * m) < _N_EPOCH_TICKS)
    return [e for e in whole if e % step == 0]

def _plot_chkpt_means(epochs, means, spreads, idx_best, n_trials, spread_type, score_name, title, fpath, dpi):
    """The coord's across-trial mean curve -- one point per checkpoint, at its epoch (`epochs`), the axis ticked
    at whole epochs (_epoch_ticks) -- with its spread band and the regime's pick marked, the legend naming the
    picked checkpoint's index."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xticks(_epoch_ticks([epochs], log=False))
    ax.plot(epochs, means, color="blue", label=f"mean (n={n_trials})")
    ax.fill_between(epochs, means - spreads, means + spreads, color="blue", alpha=0.2, label=_band_label(spread_type))
    _mark_selected(ax, epochs[idx_best], means[idx_best], idx_best, "blue")
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=8)  # 'best' so the box dodges the curve and the selected-point marker
    _finish_curve_png(fig, ax, title, score_name, fpath, dpi)

@rank0
def _render_missing_stills(dpath_eval, chkpt, metadata):
    """Draw eval dir `dpath_eval`'s stills from its cached projections when the selection lands on an eval that
    has none: manifold_viz.yaml's `stills: marked` draws only the marked evals at render time, and the
    coord's pick can move to an unmarked one as later trials land. Deferred until the coord's pick is final, so
    a moving pick doesn't bake stale (selected) marks into the titles -- mid-coord, copy_viz below simply finds
    nothing, the transient state this resolves on the coord's last trial's completion. Skipped when the eval's
    UMAP isn't fit yet (the trial that just finished: its own detached render draws + re-copies,
    tools.regen_manifold_viz) or when the trial has no viz cache at all (outside the manifold_viz seed window)."""
    if viz_plot_dirs(dpath_eval):
        return
    fpath_projs = dpath_viz_cache(dpath_eval) / "projections.npz"
    if not fpath_projs.exists():
        return
    with np.load(fpath_projs) as npz:
        if "umap_joint" not in npz:
            return
    dpath_coord = ArtifactManager.dpath_coord
    arm, coord = dpath_coord.parent.parent.name, dpath_coord.name
    if not coord_complete(ArtifactManager.dataset, arm, coord):
        return
    # the render worker's config: the study's frozen one (tools.regen_manifold_viz's snapshot mode)
    cfg_manifold_viz = load_snapshot(ArtifactManager.dpath_phase.parents[1] / "study_baseline_config.json")["manifold_viz"]
    viz_context = VizContext(arm=arm, coord=coord, dataset=metadata["dataset"], split=metadata["split"],
                             eval_pt="val")
    dpath_evals = dpath_eval.parent
    render_eval(dpath_evals, dpath_eval.name, cfg_manifold_viz, viz_context, chkpt)

@rank0
def update_chkpt_selection(eval_regimes, cfg_stats):
    """Checkpoint selection for this coord/dataset: the ONE checkpoint index every one of its trials is
    scored at, argmaxed over the across-trial MEAN Native curve rather than per trial --
    argmax(mean(...)), not mean(argmax(...)). The curve is native's Global mAP score
    (scores.comp.map.global) at every checkpoint of every completed trial (_chkpt_dpaths); the base eval
    (checkpoint 0) competes like any other, the earliest taking ties. Native alone selects: every eval
    regime is scored at native's pick, so all of a trial's selected files (and its viz/) are one
    eval. Killed trials (kill-thresh: stopped at an earlier eval, so their curves are shorter) shape
    the mean curve only when every trial of the coord/dataset was killed; either way each is scored at
    its OWN native argmax, since it may have no eval at the coord's index.

    The selection MOVES as trials land, so all of this is rewritten from scratch at each trial
    completion, for every completed trial of the coord/dataset -- not just the one that finished:
      - eval/sel/ in each trial: every regime's metrics file of ITS eval/all/<idx_best>/ (a killed
        trial's eval at its own argmax), copied as-is into an eval dir's layout (scores.json,
        secondary/scores_REGIME.json: fpath_eval_scores); and that eval's manifold-viz dir
        stills under viz/ (copy_viz: the panel-group dirs, not cache/), drawn on demand first when
        stills: marked left that eval unrendered and the pick is final (_render_missing_stills)
      - eval/best/ in each trial: the same, at the trial's OWN native argmax (same base and tie
        rules) -- per-trial reference; nothing aggregates it
      - trial_metadata.json's chkpt ({'sel', 'best'}: the eval indices behind the two dirs)
      - coord_summary/chkpt_means.pkl ({'n_trials', 'chkpts', 'epochs', 'means', 'spreads', 'idx_best'}: 'epochs'
        each checkpoint's epoch, k * n_epochs / n_chkpts -- the eval thresholds' nominal positions, off
        trial_metadata.json's progress.n_epochs and n_chkpts -- the curve plots' x axis)
        + chkpt_means.png, per regime (utils.config.regime_path: the plain name for native,
        secondary/chkpt_means_REGIME.{pkl,png} for the rest): that regime's mean curve, mean +- spread
        band, and that regime's own pick marked -- the argmax of its own mean curve (native's is the
        selection; a secondary regime's is for reference only, scoring nothing)
      - coord_metadata.json's sel_chkpt ({'idx', 'n_trials', 'mean_score'}: native's pick and its mean)
    """
    dpath_coord = ArtifactManager.dpath_coord
    trials = []  # (trial dir, its eval dirs, {regime: its comp score at each checkpoint}, its trial_metadata.json), completed trials only
    for dpath_trial in _trial_dpaths(dpath_coord):
        dpaths_chkpt = _chkpt_dpaths(dpath_trial)
        if dpaths_chkpt is None:
            continue
        trials.append((dpath_trial, dpaths_chkpt, {
            regime_key: [load_json(fpath_eval_scores(dpath, regime_key))["comp"]["map"]["global"]
                        for dpath in dpaths_chkpt]
            for regime_key in eval_regimes
        }, load_json(dpath_trial / "trial_metadata.json")))

    if not trials:
        return

    # killed trials stopped short, so their curves are shorter than a full run's: they shape the
    # coord's selection only when every trial was killed (then all are equally short)
    live = [trial for trial in trials if not trial[3]["killed"]] or trials
    n_trials = len(live)
    # each checkpoint's epoch, the curve plots' x axis: the eval thresholds sit every n_epochs / n_chkpts epochs with
    # the final eval at n_epochs (TrainConfig's chkpt_interval) and the base eval leads at 0 -- the nominal
    # positions, not the stamps of the batches that crossed them
    epochs = np.arange(len(live[0][2]["native"])) * live[0][3]["progress"]["n_epochs"] / live[0][3]["n_chkpts"]
    means_native = np.array([curves["native"] for _, _, curves, _ in live]).mean(axis=0)
    idx_best = int(np.argmax(means_native))  # the base eval (index 0) competes like any checkpoint; argmax keeps the earliest tie

    # the render worker re-copies eval/{sel,best}/viz/ at the chkpt recorded here, and the arm's best_coord/ mirror
    # copies eval/{sel,best}/: both under the arm's lock (arm_lock)
    with arm_lock(dpath_coord.parent.parent):
        for dpath_trial, dpaths_chkpt, curves, metadata in trials:
            # sel: the trial's eval at the coord's selected checkpoint (what the stats read)
            # -- a killed trial, which may have no eval there, at its own best instead; best: at the
            # trial's OWN argmax, for reading a single trial on its own
            idx_trial_best = int(np.argmax(curves["native"]))  # the base eval competes here too
            idxs = {"sel": idx_trial_best if metadata["killed"] else idx_best, "best": idx_trial_best}
            for name, idx in idxs.items():
                dpath_dest = dpath_trial / "eval" / name
                for regime_key in eval_regimes:
                    fpath_dest = fpath_eval_scores(dpath_dest, regime_key)
                    fpath_dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(fpath_eval_scores(dpaths_chkpt[idx], regime_key), fpath_dest)
                _render_missing_stills(dpaths_chkpt[idx], idxs, metadata)
                copy_viz(dpaths_chkpt[idx], dpath_dest)
            with update_json(dpath_trial / "trial_metadata.json") as metadata_trial:  # re-read under its lock: `metadata` predates the arm lock
                metadata_trial["chkpt"] = idxs

    dpath_metrics = dpath_coord / "coord_summary"
    for regime_key, regime_name in eval_regimes.items():
        curves = np.array([trial_curves[regime_key] for _, _, trial_curves, _ in live])
        # a lone trial has no ddof=1 spread -> flat (invisible) band
        spreads = (np.zeros(curves.shape[1]) if n_trials == 1
                   else np.array([_spread(col, cfg_stats.spread_type) for col in curves.T]))
        means = curves.mean(axis=0)
        idx_regime = int(np.argmax(means))  # native's is idx_best itself
        fpath_means = regime_path(dpath_metrics, regime_key, "chkpt_means", ".pkl")
        fpath_means.parent.mkdir(parents=True, exist_ok=True)
        save_pickle(
            {
                "n_trials": n_trials,
                "chkpts": np.arange(curves.shape[1]),
                "epochs": epochs,
                "means": means,
                "spreads": spreads,
                "idx_best": idx_regime,
            },
            fpath_means,
        )
        title = f"Global mAP ({regime_name})\n{_title_lines(ArtifactManager.dataset, dpath_coord.parent.parent.name, dpath_coord.name)}"
        _plot_chkpt_means(epochs, means, spreads, idx_regime, n_trials, cfg_stats.spread_type, "Global mAP", title,
                          regime_path(dpath_metrics, regime_key, "chkpt_means", ".png"), cfg_stats.dpi)

    with update_json(dpath_coord / "coord_metadata.json") as metadata:
        metadata["sel_chkpt"] = {"idx": idx_best, "n_trials": n_trials, "mean_score": f"{means_native[idx_best]:.4f}"}

def _score_cells(score_maps, labels, spread_type, mult=100.0):
    """One data cell per label, aggregated across `score_maps` (one score dict per completed trial),
    each read by its label's lowercased key: '-' (0 trials, or none carrying the score), the mean
    (1 trial), or 'mean ± spread' (>1 trial), each number as _fmt_num spells it. `mult` scales the values first:
    the score fractions to percent; 1 for the logit-scale tables' readings, shown as they are."""
    cells = []
    for label in labels:
        key = label.lower()
        # an n-shot bucket with no classes in this dataset's eval partition is absent from its files
        nums = np.array([score_map[key] for score_map in score_maps if key in score_map]) * mult
        if len(nums) == 0:
            cells.append("-")
        elif len(nums) == 1:
            cells.append(_fmt_num(nums[0]))
        else:
            cells.append(f"{_fmt_num(nums.mean())} ± {_fmt_num(_spread(nums, spread_type))}")
    return cells

def _stats_table_grid(headers, labels, rows, score_key, spread_type, mult=100.0):
    """Build a composite-score table's cell grid from [(row key, [_collect_comps entry per completed
    trial]), ...]: a header row of the row-key column names in `headers` (e.g. ('Arm', 'Coord')) + one
    column per label in `labels`, then one row per entry -- its key's cells (the trial count appended
    to the last one: 'COORD (n_trials)', with the killed count when any: 'COORD (n_trials, n
    killed)') + each label's _score_cells cell over the entries' `score_key` score maps (`mult` as
    there: the logit-scale tables pass _collect_scales' entries and 1). Also returns
    the indices of the grid rows holding a killed trial (kill-thresh), which the renderers shade
    yellow in place of the heatmap ramp."""
    grid = [[*headers, *labels]]
    killed_rows = set()
    for row_key, comps in rows:
        n_killed = sum(comp["killed"] for comp in comps)
        count = f"{len(comps)}, {n_killed} killed" if n_killed else f"{len(comps)}"
        grid.append([*row_key[:-1], f"{row_key[-1]} ({count})",
                     *_score_cells([comp[score_key] for comp in comps], labels, spread_type, mult)])
        if n_killed:
            killed_rows.add(len(grid) - 1)
    return grid, killed_rows

def _comp_entry(scores_regime):
    """One trial's {'map': ..., 'acc': ..., 'nshot': [...]} entry from a metrics file (one eval regime's
    scores subtree) -- 'map'/'acc' flat label->score dicts merging the comp scores with the
    per-partition primitives ('id i2t' ... 'ood t2i') and the ID partition's n-shot bucket scores
    (keyed by lowercased bucket name), so table labels map to keys by lowercasing; 'nshot' the
    trial's bucket names in the file's (split) order. The eval writes the 'n-shot' dicts only for
    buckets with classes in the eval partition (the dev split drops some), so a bucket can be
    absent from a dataset's files."""
    nshot_map = scores_regime["id"]["map"].get("n-shot", {})
    nshot_acc = scores_regime["id"]["acc"].get("n-shot", {})
    return {
        "map": {**scores_regime["comp"]["map"],
                **{f"{p} {m}": scores_regime[p]["map"][m] for p in ("id", "ood") for m in ("i2t", "i2i", "t2i")},
                **{b.lower(): v for b, v in nshot_map.items()}},
        "acc": {**scores_regime["comp"]["acc"],
                **{f"{p} i2t": scores_regime[p]["acc"]["i2t"] for p in ("id", "ood")},
                **{b.lower(): v for b, v in nshot_acc.items()}},
        "nshot": [b.lower() for b in {**nshot_map, **nshot_acc}],
    }

def _has_sel(dpath_trial):
    """Whether the trial has an eval/sel/ -- found by LISTING its eval/ dir, never by stat-ing the path: trials can
    finish on different nodes of a shared filesystem (a job chain's workers), where a node that looked for a path
    before it existed can go on answering "no such file" for it after another node has created it, while opening a
    directory to list it shows what the server has (as utils.chkpt finds a trial's generations) and puts this
    node's view of what is under it right. A trial that never got as far as an eval/ dir has none."""
    try:
        return "sel" in os.listdir(dpath_trial / "eval")
    except FileNotFoundError:
        return False

def _collect_comps(regime_keys, arm_coords, datasets):
    """Per eval regime in `regime_keys`, each (arm, coord) x dataset's completed-trial score maps, keyed
    by trial number (the trial dir name; empty dict -> no trials yet):
    comps_all[regime_key][((arm, coord), dataset)][trial_num] is a _comp_entry plus 'killed' (trial_metadata.json's
    flag: the trial was killed, kill-thresh). Each regime reads its own selected-checkpoint metrics file
    (eval/sel/, looked for by a listing first: _has_sel), whose presence is also the completion signal, same as
    update_metric_stats."""
    comps_all = {regime_key: {} for regime_key in regime_keys}
    for arm, coord in arm_coords:
        for dataset in datasets:
            dpath_coord = _dpath_coord(dataset, arm, coord)
            comps = {regime_key: {} for regime_key in regime_keys}
            if (dpath_coord / "_trial").exists():
                for dpath_trial in _trial_dpaths(dpath_coord):
                    if not _has_sel(dpath_trial):
                        continue
                    for regime_key in regime_keys:
                        fpath_metrics = fpath_eval_scores(dpath_trial / "eval" / "sel", regime_key)
                        if fpath_metrics.exists():
                            killed = load_json(dpath_trial / "trial_metadata.json")["killed"]
                            comps[regime_key][dpath_trial.name] = {**_comp_entry(load_json(fpath_metrics)), "killed": killed}
            for regime_key in regime_keys:
                comps_all[regime_key][((arm, coord), dataset)] = comps[regime_key]
    return comps_all

def _nshot_names(comps_all):
    """The n-shot bucket names (_collect_comps' 'nshot' lists) seen across every collected trial of
    comps_all ({regime_key: comps_by}), in the files' bucket order. A dataset's files
    may lack a bucket (no classes there), so the per-trial lists are merged: each unseen name is
    inserted right after its predecessor in that trial's list."""
    names = []
    for comps_by in comps_all.values():
        for comps in comps_by.values():
            for comp in comps.values():
                for i, name in enumerate(comp["nshot"]):
                    if name not in names:
                        names.insert(names.index(comp["nshot"][i - 1]) + 1 if i else 0, name)
    return names

def _collect_hw(arm_coords, datasets):
    """Each (arm, coord) x dataset's completed-trial hardware/wall-clock readings, parsed from
    trial_metadata.json and keyed by trial number (the trial dir name, like _collect_comps): one
    {_HW_LABELS label -> float} dict per trial -- runtime.trial / runtime.train.mean /
    runtime.eval.mean are float-seconds strings, memory.ram / memory.vram are 'used/total GB'
    strings (numerator taken) -- plus 'killed', the file's flag: whether the trial was killed
    (kill-thresh). A written selected-checkpoint
    (eval/sel/) metrics file is the completion signal, same as _collect_comps (native's scores.json
    stands in for the set -- all per-regime files are materialized together at trial end). Also each
    (arm, coord) x dataset's n_crashes ({'ram'/'vram'/'other' -> int}, summed across its seeds, completed
    or not) from its coord_metadata.json (_dataset/DATASET/_arm/ARM/_coord/COORD/; zeros for a
    dataset the coord never launched in), whose counters survive the trial-dir wipes that reset
    trial_metadata's."""
    hw_by, crashes_by = {}, {}
    for arm, coord in arm_coords:
        for dataset in datasets:
            dpath_coord = _dpath_coord(dataset, arm, coord)
            trials = {}
            if (dpath_coord / "_trial").exists():
                for dpath_trial in _trial_dpaths(dpath_coord):
                    if _has_sel(dpath_trial) and (dpath_trial / "eval/sel/scores.json").exists():
                        meta = load_json(dpath_trial / "trial_metadata.json")
                        trials[dpath_trial.name] = {
                            "Time Trial": float(meta["runtime"]["trial"]),
                            "Mean Time Train": float(meta["runtime"]["train"]["mean"]),
                            "Mean Time Eval": float(meta["runtime"]["eval"]["mean"]),
                            "Peak RAM": float(meta["memory"]["ram"].split("/")[0]),
                            "Peak VRAM": float(meta["memory"]["vram"].split("/")[0]),
                            "killed": meta["killed"],
                        }
            hw_by[((arm, coord), dataset)] = trials
            fpath_meta = dpath_coord / "coord_metadata.json"
            crashes_by[((arm, coord), dataset)] = (
                load_json(fpath_meta)["n_crashes"] if fpath_meta.exists() else {kind: 0 for kind in _CRASH_KINDS}
            )
    return hw_by, crashes_by

def _trial_scales(dpath_trial):
    """A completed trial's logit-scale readings, {'scale': {'init', 'sel', 'best', 'final'}, 'logit_scale': {the
    same}, 'scale2': ..., 'logit_scale2': ...} (_SCALE_TABLES' series, _SCALE_LABELS' keys), off its
    data_trial.pkl: each series at checkpoint 0, at the coord's selected checkpoint and at the trial's own best
    (trial_metadata.json's chkpt, update_chkpt_selection; a killed trial's sel is its own best, as its scores are)
    and at the last recorded batch. The series are stamped per batch BEFORE its step
    (TrainPipeline._logit_scalar_values), so a checkpoint reads as the batch that reached it -- its eval's
    n_examps_seen is that batch's stamp (TrainPipeline.train) -- the value one optimizer step short of the
    checkpointed parameter, which is never recorded; checkpoint 0 (the base eval, no batch behind it) reads the
    first batch's, the parameter as initialized. The second pair, loss2's term's own scale, is recorded under
    separate logit scalars only (loss.logits.scalars.shared false; TrialData): an empty series reads as no readings, {}."""
    data = load_pickle(dpath_trial / "data_trial.pkl")
    n_examps = np.asarray(data["epoch"]["n_examps_seen"])
    idxs = {name: max(int(np.searchsorted(n_examps, data["eval"]["n_examps_seen"][k], side="right")) - 1, 0)
            for name, k in load_json(dpath_trial / "trial_metadata.json")["chkpt"].items()}
    return {key: {"init": series[0], "sel": series[idxs["sel"]], "best": series[idxs["best"]], "final": series[-1]}
            if series else {}
            for key, series in ((key, data["epoch"][key]) for key in ("scale", "logit_scale", "scale2", "logit_scale2"))}

def _scale_row_sets(rows, trials_of):
    """Split a scope's `rows` by the logit scales their trials record (trials_of(row) -> the row's _trial_scales
    dicts, every dataset's): [(tables, rows)] pairing _SCALE_TABLES' one-scale set with the rows recording the
    primary scale alone and its two-scale set with those recording loss2's term's own too (any trial of the row),
    each in `rows`' order, a set with no rows left out -- so a scope mixing 1-loss and 2-loss arms renders
    scale / logscale over the former and scale1 / scale2 / logscale1 / logscale2 over the latter."""
    two = {row for row in rows if any(trial["scale2"] for trial in trials_of(row))}
    sets = [(tables, [row for row in rows if (row in two) == bool(sep)]) for sep, tables in enumerate(_SCALE_TABLES)]
    return [(tables, rows_set) for tables, rows_set in sets if rows_set]

def _collect_scales(arm_coords, datasets):
    """Each (arm, coord) x dataset's completed-trial logit-scale readings, keyed by trial number like
    _collect_comps' entries: scales_by[((arm, coord), dataset)][trial_num] is a _trial_scales dict plus
    'killed' (trial_metadata.json's flag). A written selected-checkpoint (eval/sel/) metrics file is the
    completion signal, as in _collect_hw."""
    scales_by = {}
    for arm, coord in arm_coords:
        for dataset in datasets:
            dpath_coord = _dpath_coord(dataset, arm, coord)
            trials = {}
            if (dpath_coord / "_trial").exists():
                for dpath_trial in _trial_dpaths(dpath_coord):
                    if _has_sel(dpath_trial) and (dpath_trial / "eval/sel/scores.json").exists():
                        trials[dpath_trial.name] = {**_trial_scales(dpath_trial),
                                                    "killed": load_json(dpath_trial / "trial_metadata.json")["killed"]}
            scales_by[((arm, coord), dataset)] = trials
    return scales_by

def _score_labels(supp_scores, nshot_names):
    """(mAP labels, acc labels) for the stats tables: the composite columns, then the enabled
    supplemental groups (supp-scores: {'primitive', 'n-shot'} -> bool) -- primitive appends the
    per-partition primitive score columns (ID/OOD x modality), n-shot the ID-partition n-shot
    bucket columns (one per name in nshot_names: the bucket's composite mAP / I2T accuracy)."""
    map_labels = ("Global", "ID", "OOD", "I2T", "I2I", "T2I")
    acc_labels = ("I2T",)
    if supp_scores["primitive"]:
        map_labels += ("ID I2T", "ID I2I", "ID T2I", "OOD I2T", "OOD I2I", "OOD T2I")
        acc_labels += ("ID I2T", "OOD I2T")
    if supp_scores["n-shot"]:
        map_labels += tuple(nshot_names)
        acc_labels += tuple(nshot_names)
    return map_labels, acc_labels

def _cross_dataset_means(rows, datasets, comps_by, score_key, labels, mult=100.0):
    """xmeans[(row, label)]: arithmetic mean, across datasets with completed trials, of that
    row/label's per-dataset mean comp score (percent), read from comp[score_key][label.lower()]
    (score_key: 'map' or 'acc'; comps_by keyed (row, dataset)); None when no dataset's trials carry
    the score. `mult` as _score_cells': 1 for the logit-scale sheets' readings."""

    def dataset_means(row, label):
        key = label.lower()
        means = []
        for dataset in datasets:
            # an n-shot bucket absent from a dataset's files (no classes there) leaves it out of the mean
            vals = [comp[score_key][key] for comp in comps_by[(row, dataset)].values() if key in comp[score_key]]
            if vals:
                means.append(np.mean(vals) * mult)
        return means

    xmeans = {}
    for row in rows:
        for label in labels:
            vals = dataset_means(row, label)
            xmeans[(row, label)] = np.mean(vals) if vals else None
    return xmeans

def _order_rows(rows, xmeans, label):
    # order table rows by the mean for `label`, descending (ties keep study order); callers
    # filter out rows with no completed trials before ordering, so every mean is numeric
    return sorted(rows, key=lambda row: xmeans[(row, label)], reverse=True)

def _best_coords(arm_coords, datasets, comps_by):
    """best[(arm, dataset)]: the arm's best coord on that dataset for one eval regime -- the
    coord with the highest across-trial mean Global mAP (the same figure the convergence plots
    pick their winner by) among the arm's planned coords (arm_coords: (arm, coord) pairs in study
    order) with completed trials there (comps_by[((arm, coord), dataset)] non-empty), ties to the
    first; no entry when none has any."""
    means = {}  # (arm, dataset) -> [(coord, mean)], study order
    for arm, coord in arm_coords:
        for dataset in datasets:
            comps = comps_by[((arm, coord), dataset)]
            if comps:
                mean = np.mean([comp["map"]["global"] for comp in comps.values()])
                means.setdefault((arm, dataset), []).append((coord, mean))
    return {key: max(cms, key=lambda cm: cm[1])[0] for key, cms in means.items()}  # max keeps the first of equals

def _arm_rows(arms, arm_coords, datasets, comps_by):
    """The best-coord-per-arm row set for one eval regime: (rows, comps_arms, best) -- rows
    the (arm,) keys of the arms with a best coord (_best_coords over arm_coords) in some dataset, study
    order; comps_arms[((arm,), dataset)] the best coord's score maps there ({} where the arm has none); and
    best itself."""
    best = _best_coords(arm_coords, datasets, comps_by)
    rows = [(arm,) for arm in arms if any((arm, dataset) in best for dataset in datasets)]
    comps_arms = {
        ((arm,), dataset): comps_by[((arm, best[(arm, dataset)]), dataset)] if (arm, dataset) in best else {}
        for (arm,) in rows
        for dataset in datasets
    }
    return rows, comps_arms, best

def pick_best_coords():
    """{(arm, dataset): coord} over the current phase tree: each arm's best planned coord per dataset by Native
    Global mAP -- eval regime 'native' (_best_coords: the highest across-trial mean at
    the selected checkpoint among the arm's coords with completed trials there, ties to the first in study
    order); no entry where none has any. The refine phase's selection (campaign_runner._refine_picks)."""
    matrix = _matrix()
    datasets = list(matrix)
    arm_coords = _matrix_arm_coords(matrix, datasets)
    comps_by = _collect_comps(("native",), arm_coords, datasets)["native"]
    return _best_coords(arm_coords, datasets, comps_by)

def _curve(dataset, arm, coord, regime_key):
    """(epochs, means, idx_best) of the coord's across-trial mean curve on `dataset` for one eval
    regime -- update_chkpt_selection's coord_summary/{chkpt_means,secondary/chkpt_means_REGIME}.pkl, written for
    exactly the coords with completed trials there."""
    chkpt_means = load_pickle(regime_path(_dpath_coord(dataset, arm, coord) / "coord_summary", regime_key, "chkpt_means", ".pkl"))
    return chkpt_means["epochs"], chkpt_means["means"], chkpt_means["idx_best"]

def _col_styles(grid, bold_high, n_keys):
    """Per-column data-cell styling for one rendered table, shared by the png and xlsx tables:
    styles[c] for each score-label column c (the first n_keys columns are the row keys) -- row ->
    mean for numeric cells ('-' and the hw sheet's 'X' skipped) and the bold-winner rows (highest
    mean, ties included; empty unless bold_high)."""
    styles = {}
    for c in range(n_keys, len(grid[0])):
        means = {r: float(grid[r][c].split(" ± ")[0]) for r in range(1, len(grid)) if grid[r][c] not in ("-", "X")}
        winners = set()
        if bold_high and means:
            top = max(means.values())
            winners = {r for r, m in means.items() if m == top}
        styles[c] = (means, winners)
    return styles

# heatmap shade of a table row holding a killed trial (kill-thresh): a sickly yellow in place of the
# white -> red score ramp, so the scores still read but visibly come from a run cut short
_KILLED_HEX = "DCE06E"

def _heat_hex(mean):
    """Heatmap cell color as 'RRGGBB': linear white (#ffffff) -> #ff5533 interpolation over a
    fixed 0.00 -> 100.00."""
    frac = max(0.0, min(1.0, mean / 100.0))
    g = round(255 - (255 - 0x55) * frac)
    b = round(255 - (255 - 0x33) * frac)
    return f"FF{g:02X}{b:02X}"

def _draw_table(grid, n_keys, title, fpath, means, winners, killed, heatmap, dpi):
    """Draw one table png: `grid`'s header row and first n_keys columns bold on grey (the row keys left-aligned), every
    other cell styled by its (row, col): means[(row, col)] its numeric value (no entry for a '-' / 'X' cell), bold where
    in `winners`, and under `heatmap` shaded white -> #ff5533 by that value (_heat_hex) -- the cells in `killed` (a
    killed trial's, kill-thresh) in the killed yellow instead. The `title` -- stacked, a heading over the arm and
    dataset lines (or the dataset's alone) -- sits flush left, its lines left-aligned as a block. The png is cropped
    to the table and its title, a 0.1in pad around them."""
    # matplotlib lays table rows out at a fixed 10pt * 1.2 = 1/6in apiece whatever the figure size
    # (1/4in after the 1.5x scale below), so the axes is made exactly that tall and fills the
    # figure: the table then spans it edge to edge for any row count and the title's pad is the
    # whole gap above it, instead of a tall table overflowing the axes and running over the title. Built at the
    # save dpi: the auto column widths shift slightly with it, and the title is placed off a draw.
    fig, ax = plt.subplots(figsize=(1.2 + 1.5 * (len(grid[0]) - 1), 0.25 * len(grid)), dpi=dpi)
    fig.subplots_adjust(bottom=0, top=1)
    ax.axis("off")
    text_title = ax.set_title(title, fontsize=11, fontweight="bold", pad=12, loc="left")
    table = ax.table(cellText=grid, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    table.auto_set_column_width(list(range(len(grid[0]))))
    for (row, col), cell in table.get_celld().items():
        if row == 0 or col < n_keys:
            cell.set_text_props(fontweight="bold", ha="left" if col < n_keys and row > 0 else "center")  # row keys left-aligned
            cell.set_facecolor("#eaeaea")
            continue
        if (row, col) in winners:
            cell.set_text_props(fontweight="bold")
        if heatmap and (row, col) in means:
            cell.set_facecolor(f"#{_KILLED_HEX if (row, col) in killed else _heat_hex(means[(row, col)])}")
    # flush with the table's left edge, where the auto column widths -- the bold cells' included, so measured once
    # every cell is styled -- place it
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_table = table.get_window_extent(renderer)
    text_title.set_x(ax.transAxes.inverted().transform((bbox_table.x0, 0))[0])
    # cropped to the table and its title: a "tight" bbox takes in the axes' whole width, blank either side of the table
    bbox = Bbox.union([bbox_table, text_title.get_window_extent(renderer)])
    save_png(fig, fpath, dpi, bbox_inches=bbox.transformed(fig.dpi_scale_trans.inverted()).padded(0.1))
    plt.close(fig)

def _render_stats_table(grid, n_keys, title, fpath, bold_high, heatmap, killed_rows, dpi):
    """A stats table png (_draw_table) styled per column (_col_styles): under bold_high each score column's
    highest-mean cell bold (ties included), the grid rows in `killed_rows` in the killed yellow across."""
    styles = _col_styles(grid, bold_high, n_keys)
    means = {(row, col): mean for col, (col_means, _) in styles.items() for row, mean in col_means.items()}
    winners = {(row, col) for col, (_, col_winners) in styles.items() for row in col_winners}
    _draw_table(grid, n_keys, title, fpath, means, winners, {rc for rc in means if rc[0] in killed_rows}, heatmap, dpi)

_CONVERGENCE_LEGEND_W = 0.5  # the share of the axes' width a legend entry's line may take before the row's name wraps

def _plot_convergence(curves, idx_win, score_name, title, fpath, dpi):
    """[(row key, its checkpoints' epochs, mean curve, its selected index), ...] overlaid on one log-x epoch
    axes -- one point per checkpoint, at its epoch, the axis ticked at whole epochs (_epoch_ticks): every row grey,
    curves[idx_win] redrawn in black on top (legend: its key's cells joined by '/', e.g. 'hp/LR--1e-5', a name
    wider than _CONVERGENCE_LEGEND_W of the axes wrapped at its '_' separators: _wrap_text)
    with its selection marked by a diamond and a red dashed line across the plot at its score.
    Checkpoint 0 (the base eval, epoch 0) is a selection candidate like any other but has no place on a log
    axis, so the axis is symlog: its linear stretch below the first checkpoint's epoch holds checkpoint 0, and
    the curves start there."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xscale("symlog", linthresh=min(epochs[1] for _, epochs, _, _ in curves), linscale=0.5)
    # whole-epoch ticks, printed plain -- not the symlog default's decades in 10^k notation and their minor ticks
    ax.set_xticks(_epoch_ticks([epochs for _, epochs, _, _ in curves], log=True))
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlim(0, max(epochs[-1] for _, epochs, _, _ in curves))  # no margin below epoch 0
    for i, (_, epochs, means, _) in enumerate(curves):  # every row grey, one legend entry for the pack
        ax.plot(epochs, means, color="grey", alpha=0.6, linewidth=1, label=f"all ({len(curves)})" if i == 0 else None)

    row, epochs, means, idx_best = curves[idx_win]
    ax.axhline(means[idx_best], color="red", linestyle="--", linewidth=1)
    ax.plot(epochs, means, color="black", linewidth=1, zorder=4, label="/".join(row))
    _mark_selected(ax, epochs[idx_best], means[idx_best], idx_best, "black")
    ax.set_ylim(0, 1)
    legend = ax.legend(loc="best", fontsize=8)  # 'best' so the box dodges the curves and the selected-point marker
    for entry in legend.get_texts():
        _wrap_text(entry, _CONVERGENCE_LEGEND_W * ax.get_window_extent().width)
    _finish_curve_png(fig, ax, title, score_name, fpath, dpi)

def _render_stats_pngs(dpath_stats, headers, rowset_of, dataset, subject, eval_regimes, labels, cfg_stats):
    """Render one score table + one convergence plot per eval regime for ONE
    dataset: dpath_stats/scores.png for native, dpath_stats/secondary/scores_REGIME.png for
    the rest -- the comp mAP table (Global/ID/OOD/I2T/I2I/T2I score columns, plus the enabled
    supplemental columns: labels, the mAP labels per _score_labels) at the selected checkpoints
    (eval/sel/) -- and convergence.png (likewise secondary/convergence_REGIME.png). rowset_of(regime_key) -> (rows, comps_by, curves): the table's row keys
    (tuples of len(headers) cells, e.g. (arm, coord) under headers ('Arm', 'Coord')), comps_by[(row,
    dataset)] their completed-trial score maps by trial number (_collect_comps entries), and curves [(row,
    epochs, means, idx_best)] their across-trial mean curves (_curve) for the convergence plot.

    Tables: one '<key cells> (n_trials)' row per row key, stats aggregated across its completed
    trials, titled 'mAP (<regime name>; mean ± <spread>)' -- _agg_label: plain 'mean' over single-trial cells -- over
    `subject`'s lines (the arm and the dataset, or the dataset alone), the convergence plot 'Global mAP (<regime name>)
    Log-Compute' over the same. cfg_stats (StatsConfig, stats.yaml's) styles them: bold_high bolds each score column's
    highest-mean cell (ties included; '-' cells ignored), ordered orders the rows by their mean mAP
    'Global' over THIS dataset's completed trials -- localized per dataset and per regime, independent of the cross-dataset
    order used in the workbooks -- heatmap shades score cells white->#ff5533 over a fixed
    0.00->100.00 (as in update_phase_metrics), rows holding a killed trial (kill-thresh) in the
    killed yellow instead. Convergence plots overlay every row's curve on one
    log-scaled checkpoint axis, all grey, with the winner -- the highest mean at its OWN selected
    checkpoint, ties to the first row -- black on top, its selection marked (_plot_convergence, from
    checkpoint 0, the base eval); no plot when there are no curves."""
    for regime_key, regime_name in eval_regimes.items():
        rows, comps_by, curves = rowset_of(regime_key)
        if cfg_stats.ordered:
            # localized order: this dataset's per-row trial means (single-dataset degenerate
            # case of _cross_dataset_means), not the cross-dataset means backing the workbook order
            means = _cross_dataset_means(rows, (dataset,), comps_by, "map", (labels[0],))
            rows = _order_rows(rows, means, labels[0])
        fpath_scores = regime_path(dpath_stats, regime_key, "scores", ".png")
        fpath_scores.parent.mkdir(parents=True, exist_ok=True)
        grid, killed_rows = _stats_table_grid(
            headers,
            labels,
            [(row, list(comps_by[(row, dataset)].values())) for row in rows],
            "map",
            cfg_stats.spread_type,
        )
        _render_stats_table(grid, len(headers), f"mAP ({regime_name}; {_agg_label(cfg_stats.spread_type, [grid])})\n{subject}",
                            fpath_scores, cfg_stats.bold_high, cfg_stats.heatmap, killed_rows, cfg_stats.dpi)
        if curves:
            idx_win = max(range(len(curves)), key=lambda i: curves[i][2][curves[i][3]])
            _plot_convergence(curves, idx_win, "Global mAP", f"Global mAP ({regime_name}) Log-Compute\n{subject}",
                              regime_path(dpath_stats, regime_key, "convergence", ".png"), cfg_stats.dpi)

def _render_scale_tables(dpath, headers, rows, comps_native, scales_by, dataset, subject, cfg_stats):
    """Render the logit-scale tables for ONE dataset beside its score tables: dpath/scale/table.png, the alpha the
    logits carry, and dpath/logscale/table.png, the log alpha parameter the model learns, over the score tables'
    `rows` recording the primary logit scale alone, and dpath/{scale1,scale2,logscale1,logscale2}/table.png over
    those recording loss2's term's own too (separate logit scalars) -- each set only where it has rows
    (_scale_row_sets) -- one
    '<key cells> (n_trials)' row per row key, its trials' readings at the four checkpoints (_SCALE_LABELS,
    _trial_scales; scales_by[(row, dataset)] the _collect_scales entries) aggregated across them like the score
    cells (mean ± spread). One figure, not one per eval regime: the readings are the trials', every regime being
    scored at native's pick, so the rows are native's -- ordered as native's scores.png orders them (comps_native
    its score maps) under cfg_stats.ordered, so the two read row for row. No winner bold and no heatmap: a scale is not a
    score. Titled '<heading> (mean ± <spread>)' -- the table's _SCALE_TABLES entry ('Logit Scale α', 'Logit Log-Scale
    log α', the 2-loss ones subscripted) -- over `subject`'s lines (the arm and the dataset, or the dataset alone)."""
    if cfg_stats.ordered:
        rows = _order_rows(rows, _cross_dataset_means(rows, (dataset,), comps_native, "map", ("Global",)), "Global")
    for tables, rows_set in _scale_row_sets(rows, lambda row: scales_by[(row, dataset)].values()):
        entries = [(row, list(scales_by[(row, dataset)].values())) for row in rows_set]
        for key, name, heading in tables:
            grid, killed_rows = _stats_table_grid(headers, _SCALE_LABELS, entries, key, cfg_stats.spread_type, mult=1.0)
            (dpath / name).mkdir(parents=True, exist_ok=True)
            _render_stats_table(grid, len(headers), f"{heading} ({_agg_label(cfg_stats.spread_type, [grid])})\n{subject}",
                                dpath / name / "table.png", False, False, killed_rows, cfg_stats.dpi)

def _render_hpo2d_tables(dpath_stats, dataset, arm, coords, comps_all, eval_regimes, subject, cfg_stats):
    """Render the arm's coords' Global mAP on `dataset` as 2-D grids over the variables hpo-coords sweeps: one
    grid per PAIR of them and per eval regime -- dpath_stats/scores-hpo2d_VAR1_VAR2.png for native,
    dpath_stats/secondary/scores-hpo2d_VAR1_VAR2_REGIME.png for the rest, VAR a variable's alias or its key where it has
    none. Variables and values alike go by the study's FROZEN aliases (study_baseline_config.json's, the tables its arm /
    coord names were built from), so a grid's file name and labels never part from the coord dirs and the scores
    tables' rows when config/harness/aliases.yaml is edited while the campaign runs.

    The variables and their values are the PLAN's: phase_metadata.json's `coords`, the planned coords' overrides,
    whose keys and values keep the study yaml's order and which the runner rewrites whenever it applies an edit of
    the yaml (campaign_runner._phase_metadata). So a variable given a second value mid-run gets its grids at the
    next render, its coords that have not launched yet reading '-'. A variable with a single value is pinned, not
    swept: it is no axis, and nothing a maximum is taken over. Fewer than two swept variables leave nothing to grid
    (a one-variable sweep is scores.png's Global column already).

    A grid has its earlier-listed variable down the rows and the later across the columns, the values spelled as the
    coord names spell them (name_value), the corner cell naming the
    two. A cell stands for the coords at its (row, column) -- one per combination of the OTHER swept variables'
    values -- and shows the best of them: the _score_cells cell, over its completed trials, of the coord with the
    highest mean (ties to the first in the plan's order; '-' where none has a completed trial). The title says what
    the maximum is taken over. Cells are heatmap-shaded like the scores tables (the killed yellow where the coord
    shown holds a killed trial) with, under bold_high, the highest mean of the WHOLE grid in bold (ties included),
    not one per column as the scores tables bold.

    Screening phase only (the refine phase has one coord per arm: nothing to grid). Every grid is redrawn at each
    call, and those of a pair the plan no longer sweeps (a value taken out of the yaml) are deleted."""
    if ArtifactManager.dpath_phase.name != "screen":
        return
    for dpath in (dpath_stats, dpath_stats / "secondary"):
        for fpath in dpath.glob("scores-hpo2d*.png"):
            fpath.unlink(missing_ok=True)  # trials finishing side by side render the same arm
    payloads = load_json(ArtifactManager.dpath_phase / "phase_metadata.json")["coords"]
    payloads = {coord: payloads[coord] for coord in coords}
    values = {key: list(dict.fromkeys(payload[key] for payload in payloads.values())) for key in payloads[coords[0]]}
    swept = [key for key in values if len(values[key]) > 1]
    if len(swept) < 2:
        return
    tables = thaw_aliases(load_snapshot(ArtifactManager.dpath_phase.parents[1] / "study_baseline_config.json")["aliases"])["config"]
    aliases = {key: tables["param"].get(key, key) for key in swept}
    spell = lambda key, val: name_value(key, val, tables["param-value"], tables["universal-value"])
    for key_v, key_h in itertools.combinations(swept, 2):
        others = [aliases[key] for key in swept if key not in (key_v, key_h)]
        for regime_key, regime_name in eval_regimes.items():
            grid, killed = [[f"{aliases[key_v]} \\ {aliases[key_h]}", *(spell(key_h, val_h) for val_h in values[key_h])]], set()
            for r, val_v in enumerate(values[key_v], 1):
                grid.append([spell(key_v, val_v)])
                for c, val_h in enumerate(values[key_h], 1):
                    # the coords at this (row, column) with a completed trial, each as its trials' score maps
                    comps_cell = [comps for coord, payload in payloads.items() if (payload[key_v], payload[key_h]) == (val_v, val_h)
                                  and (comps := list(comps_all[regime_key][((arm, coord), dataset)].values()))]
                    best = max(comps_cell, key=lambda comps: np.mean([comp["map"]["global"] for comp in comps]), default=[])
                    grid[r].append(_score_cells([comp["map"] for comp in best], ("Global",), cfg_stats.spread_type)[0])
                    if any(comp["killed"] for comp in best):
                        killed.add((r, c))
            means = {(r, c): mean for c, (col_means, _) in _col_styles(grid, False, 1).items() for r, mean in col_means.items()}
            top = max(means.values(), default=None)
            winners = {rc for rc, mean in means.items() if cfg_stats.bold_high and mean == top}
            heading = _agg_label(cfg_stats.spread_type, [grid]) + (f"; max over {', '.join(others)}" if others else "")
            fpath = regime_path(dpath_stats, regime_key, f"scores-hpo2d_{aliases[key_v]}_{aliases[key_h]}", ".png")
            fpath.parent.mkdir(parents=True, exist_ok=True)
            _draw_table(grid, 1, f"Global mAP ({regime_name}; {heading})\n{subject}", fpath, means, winners, killed,
                        cfg_stats.heatmap, cfg_stats.dpi)

@rank0
def update_arm_metrics(dataset, arm, eval_regimes, cfg_stats):
    """Render `arm`'s cross-coord tables/plots for `dataset`:
    _dataset/DATASET/_arm/ARM/arm_summary/performance/{scores,convergence}.png (+ secondary/, see
    _render_stats_pngs) -- one 'Coord' row per planned coord of the arm (the phase's matrix) with >= 1
    completed trial in this dataset (coords without local trials are omitted: no blank rows in the pngs), titled
    'mAP (REGIME; mean ± <spread>)' / ARM / DATASET, a line each -- in the screening phase the coords' Global mAP gridded over
    each pair of the variables hpo-coords sweeps as well, performance/scores-hpo2d_VAR1_VAR2.png (+ secondary/, _render_hpo2d_tables) -- and, over
    the same rows, the logit-scale tables
    arm_summary/{scale,logscale}/table.png (_render_scale_tables). An arm with no dir on this dataset (no trial of it
    launched there) is skipped. Rendered at every completion of a trial of the arm on this dataset (train.py) --
    over whatever trials are in, so mid-sweep the rows carry different trial counts -- and by the runner on exit /
    tools.regen_stats. The arm's arm_summary/best_coord/ mirror, its coord strips and its logit-scale convergence
    plots ride along on the same calls (update_best_coord, update_coord_strips, update_scale_convergence)."""
    dpath_arm = ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm
    if not dpath_arm.exists():
        return
    coords = _matrix()[dataset][arm]
    arm_coords = [(arm, coord) for coord in coords]
    comps_all = _collect_comps(eval_regimes, arm_coords, (dataset,))
    # update_chkpt_selection materializes every completed trial's sel/ files, all regimes
    # together, so row presence is regime-independent
    comps_ref = next(iter(comps_all.values()))
    rows = [(coord,) for coord in coords if comps_ref[((arm, coord), dataset)]]

    def rowset(regime_key):
        comps_by = {((coord,), dataset): comps_all[regime_key][((arm, coord), dataset)] for (coord,) in rows}
        curves = [((coord,), *_curve(dataset, arm, coord, regime_key)) for (coord,) in rows]
        return rows, comps_by, curves

    subject = _title_lines(dataset, arm)  # every title's lines under its heading
    _render_stats_pngs(dpath_arm / "arm_summary" / "performance", ("Coord",), rowset, dataset, subject, eval_regimes,
                       _score_labels(cfg_stats.supp_scores, _nshot_names(comps_all))[0], cfg_stats)
    _render_hpo2d_tables(dpath_arm / "arm_summary" / "performance", dataset, arm, coords, comps_all, eval_regimes, subject,
                         cfg_stats)
    scales_by = _collect_scales(arm_coords, (dataset,))
    _render_scale_tables(dpath_arm / "arm_summary", ("Coord",), rows,
                         {((coord,), dataset): comps_all["native"][((arm, coord), dataset)] for (coord,) in rows},
                         {((coord,), dataset): scales_by[((arm, coord), dataset)] for (coord,) in rows},
                         dataset, subject, cfg_stats)
    update_best_coord(dataset, arm)
    update_coord_strips(dataset, arm, cfg_stats)
    update_scale_convergence(dataset, arm, cfg_stats)

@rank0
def update_best_coord(dataset, arm):
    """Mirror the learning curves and selected evals of `arm`'s best coord on `dataset` to
    _dataset/DATASET/_arm/ARM/arm_summary/best_coord/TRIAL_IDX/{learning_curves,eval/{best,sel}}/ -- every trial of that
    coord, its learning_curves/ ({optim,sim_targ_train,sim_targ_val_{id,ood,comb},emb_energy,emb_var,scale,logscale,KL,scores}.png + secondary/scores_REGIME.png) and
    eval/{best,sel}/ dirs copied whole -- so the arm's answer reads off one dir without first working out which coord won.

    Best is the coord with the highest across-trial mean Native Global mAP at its selected
    checkpoint (_best_coords on eval regime 'native' -- the figure the refine phase picks
    its arms' coords by, pick_best_coords), ties to the first in study order.

    The dir stands for a FINISHED arm, so it exists only while every planned trial of the arm is in
    (arm_complete: all its coords x all the phase's seeds). It is rebuilt from scratch on each call and
    dropped whenever the arm is short of its plan again -- a coord or a seed added to it -- to be written
    once more when the arm completes over the new plan; the runner drops it at the moment such an edit is
    applied (campaign_runner._apply_plan) rather than at the arm's next completed trial. In the refine phase
    the arm has just its screening-picked coord, so that one is mirrored. Not in
    the trainval phase, which runs no evals to rank coords by.

    Called from the train process (trial end), the runner (plan edits, phase end) and the detached render worker
    (once it has re-copied a trial's eval/{sel,best}/viz/: the trial end's rebuild ran before the stills were drawn),
    so all of it runs under the arm's lock (arm_lock), which update_chkpt_selection's rewrite of eval/{sel,best}/ also
    holds. The copy is built beside the mirror (best_coord.tmp/) and renamed into place, so a holder killed mid-copy
    (an interrupted render) leaves no half-mirror, only a stray tmp dir the next rebuild clears."""
    if ArtifactManager.dpath_phase.name == "trainval":
        return
    dpath_arm = ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm
    if not dpath_arm.exists():  # no trial of the arm launched on this dataset: nothing mirrored, nothing to mirror
        return
    dpath_best = dpath_arm / "arm_summary" / "best_coord"
    dpath_tmp = dpath_best.with_name("best_coord.tmp")
    with arm_lock(dpath_arm):
        if dpath_tmp.exists():
            shutil.rmtree(dpath_tmp)
        if not arm_complete(dataset, arm):
            if dpath_best.exists():
                shutil.rmtree(dpath_best)
            return
        arm_coords = [(arm, coord) for coord in _matrix()[dataset][arm]]
        comps_by = _collect_comps(("native",), arm_coords, (dataset,))["native"]
        coord = _best_coords(arm_coords, (dataset,), comps_by)[(arm, dataset)]
        for dpath_trial in _trial_dpaths(_dpath_coord(dataset, arm, coord)):
            for sub in ("learning_curves", "eval/best", "eval/sel"):
                shutil.copytree(dpath_trial / sub, dpath_tmp / dpath_trial.name / sub)
        if dpath_best.exists():
            shutil.rmtree(dpath_best)
        dpath_tmp.rename(dpath_best)

@rank0
def update_test_best_coord(dataset, arm):
    """The test tree's update_best_coord (ArtifactManager.dpath_phase = the test dir): mirror the test evals of
    `arm`'s one coord on `dataset` -- its trainval pick, the test matrix's single coord per arm -- to
    _dataset/DATASET/_arm/ARM/arm_summary/best_coord/TRIAL_IDX/eval/sel/: every scored trial's score files and
    viz/ stills, not its viz/cache/ (the embs/projections the stills are drawn from), so the arm's test answer
    reads off one dir like its screening one. No selection and no completeness gate: the arm has one coord, and
    test.py scores every trial before it renders anything. Rebuilt from scratch on each call -- test.py at the
    end of a run, tools.regen_manifold_viz once it has re-rendered a trial's stills."""
    (coord,) = _matrix()[dataset][arm]
    dpath_best = ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm / "arm_summary" / "best_coord"
    if dpath_best.exists():
        shutil.rmtree(dpath_best)
    for dpath_trial in _trial_dpaths(_dpath_coord(dataset, arm, coord)):
        shutil.copytree(dpath_trial / "eval" / "sel", dpath_best / dpath_trial.name / "eval" / "sel",
                        ignore=shutil.ignore_patterns("cache"))

# the learning-curve strip figures (update_coord_strips): (the series it plots, its target-implied bound trio --
# None where the series has none -- and the symbol those bound lines are labelled by, the series' legend label,
# its line colour, whether it is a fraction on [0, 1] -- pinned there as the trial figure's panel is, else
# autoscaled -- the figure's name and its title heading). The logit scale in both parameterizations
# (_SCALE_PARAMS), and the pair-level entropy of the similarity gradient the towers received (the sim_grad_entropy
# figure's top panel)
_STRIP_FIGURES = (*((key, req_key, sym, label, "tab:purple", False, name, heading)
                    for key, name, heading, label, req_key, sym in _SCALE_PARAMS),
                  ("sim_grad_entropy_pair_actual", None, None, r"$\tilde{H}_{S,\text{pair}}$ (actual)", "red", True,
                   "sim_grad_ent", "Similarity-Gradient Entropy (pair, actual)"))

def _req_labels(reqs, sym):
    """{stat: legend label} for a scale panel's target-implied bound trio (`reqs`: {stat: values}),
    naming only the stats with something to draw -- a stat non-finite on every batch draws nothing, and
    an entry for a line that is nowhere on the panel is one the reader cannot place. The min and max
    bracket the band in the same solid style, so one entry covers the pair, naming whichever of the two
    draws and riding on that line (the other goes unlabelled, and an unlabelled line is left out of the
    legend); an empty map means the trio draws nothing at all. Shared by plot_scale_curves' panels and
    the strip figures."""
    drawn = [stat for stat, vals in reqs.items() if np.isfinite(vals).any()]
    band = [stat for stat in ("min", "max") if stat in drawn]
    labels = {band[0]: rf"${sym}_{{\text{{req}}}}$ ({', '.join(band)})"} if band else {}
    if "mean" in drawn:
        labels["mean"] = rf"${sym}_{{\text{{req}}}}$ (mean)"
    return labels

def _pin_flat_yaxis(ax):
    """The y axis of a scale panel whose every drawn value is the one number -- a frozen logit scale with no
    bound line beside it (none recorded, all of them at infinity, or an agg strip, which draws no trio), or
    the flat zero of the (actual) gradient panel under it. There is no range there for autoscale to
    work with: matplotlib pads the value by +-5% and ticks the padding, which reads as a scale the data never
    had while leaving the one value that matters off every tick. So that value becomes the panel's only
    tick, labelled with it, the line centred on it. A panel with any spread at all -- a learnable scale, or a
    frozen one read against its target-implied bounds, which is the comparison the panel is kept for -- is
    left to autoscale. Shared by plot_scale_curves' panels and the strip figures.
    One number up to float noise, that is: a spread under 1e-6 of the values' magnitude is rounding, not
    signal. A scale frozen at 100 under a softmax target mapping pinned to it draws its bound trio ON it, but
    in log units the two are derived apart -- the float32 parameter holds log(100) rounded up by 6.4e-8, the
    bounds the float64 log of an scale_req that comes out exactly 100 -- and autoscale would zoom into that
    one rounding step until it filled the panel, the scale at the top and the trio at the bottom."""
    vals = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()])
    vals = vals[np.isfinite(vals)]
    if vals.size and np.ptp(vals) <= 1e-6 * np.abs(vals).max():
        ax.set_ylim(vals[0] - 1.0, vals[0] + 1.0)
        ax.set_yticks([vals[0]], [f"{vals[0]:.4g}"])

def _strip_data(panels, key, req_key, spread_type):
    """One coord's strip, off its `panels` [(x_train, data_epoch)] -- (x, series, reqs): `series` the
    (values, spread) of the `key` series and `reqs` {stat: values} its target-implied bound trio
    (`req_key`; None for a series with none). With `spread_type` None (the per-trial figures, one trial
    apiece) the spread is None and the values are that trial's own; otherwise (the agg figure) the series
    is the mean over the coord's trials and its spread their _spread band, flat for a lone trial as the
    chkpt-mean curves' is. The trio is the per-trial figures' alone (and empty where the trial doesn't
    record it -- a BCE-family loss): the agg figure draws the series by itself. Series are truncated to
    the shortest, so a trial the kill threshold stopped early shortens its coord's strip rather than
    dropping out of it."""
    n = min(len(x) for x, _ in panels)

    def agg(k):
        vals = np.array([np.asarray(data[k], dtype=float)[:n] for _, data in panels])
        if spread_type is None:
            return vals[0], None
        spread = np.zeros(n) if len(vals) == 1 else np.array([_spread(col, spread_type) for col in vals.T])
        return vals.mean(axis=0), spread

    reqs = {}
    if req_key is not None and spread_type is None and all(len(data[f"{req_key}_max"]) == len(data[key]) for _, data in panels):
        reqs = {stat: agg(f"{req_key}_{stat}")[0] for stat in ("min", "mean", "max")}
    return panels[0][0][:n], agg(key), reqs

_STRIP_CAPTION_W = 0.3  # the share of a strip figure's width a caption's line may take before the coord name wraps

def _render_strips(strips, fpath_plot, best, label, sym, color, unit, plot_title, spread_type, fontsize_axes,
                   fontsize_ticks, fontsize_legend, subplot_border_width, fig_width, height_fixed, height_panel, dpi):
    """One figure of strips, `strips` [(coord, score, x, series, reqs)] top to bottom (_strip_data): the
    panel the trial's own figure gives one series (_STRIP_FIGURES: `label` its legend entry, `color` its
    line) -- a logit scale in purple, on the per-trial figures over its bound trio in red, the min and max
    solid and the mean dashed (the agg figure's reqs are empty; `sym` names them), or the pair entropy in
    red -- one per coord of an arm, over one shared epoch axis. A spread (the agg figure's) shades its
    across-trial '± <spread_type>' band around the line. A `unit` series -- a fraction on [0, 1] -- is
    pinned there, the limits padded past the ends as the trial figure's panel is; any other autoscales, a
    flat one ticked at its value (_pin_flat_yaxis).

    Each strip is captioned by its coord's name over its `score` -- the strip's Native Global mAP in
    parentheses, left-aligned under the name; a name wider than _STRIP_CAPTION_W of the figure wraps at its '_'
    separators (_wrap_text), so the captions leave the strips their room -- the figure's `best` coord's caption in bold, the captions
    alternating left / right down the figure with each strip's y ticks on its caption's side, so neither
    margin carries every label; the captions on a side start at a common x (their pads make up the
    difference between each strip's tick labels and the widest block that side has to clear). The
    coords' top-level dimension -- a coord's name joins its variables' pairs with '_' and
    the first-listed variable varies slowest, so LR--5.0e-6_Scale0--{100,10,1} groups under its LR -- boxes each run of
    strips sharing it in a double-width border (_finish_curves' axes_blocks). The legend is the figure's,
    not a panel's (the strips draw the same series), pooled by label and laid out in one row above the top
    strip, right-aligned opposite the title."""
    fig = plt.figure(figsize=(fig_width, height_fixed + len(strips) * height_panel))
    gs = gridspec.GridSpec(len(strips), 1, hspace=0)
    axes = []

    for coord, score, x, (vals, spread), reqs in strips:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        # the scale rides above its bound lines (zorder): a softmax target mapping pinned to the scale
        # (utils.loss.InfoNCECriterion._tsm) makes the bound the scale itself wherever a row's targets
        # span the full similarity range, and the panel is about the scale -- drawn under, it would
        # vanish beneath the trio exactly where they coincide
        ax.plot(x, vals, color=color, label=label, zorder=3)
        if spread is not None:
            ax.fill_between(x, vals - spread, vals + spread, color=color, alpha=0.2, label=_band_label(spread_type))
        labels_req = _req_labels(reqs, sym)
        for stat, linestyle in (("min", "-"), ("mean", "--"), ("max", "-")):
            if stat in reqs:
                ax.plot(x, reqs[stat], color="red", linestyle=linestyle, linewidth=1.0, label=labels_req.get(stat))
        if unit:  # both ends readings in their own right: at exactly (0, 1) the curve lies under the border
            ax.set_ylim(-0.05, 1.05)
            ax.set_yticks([0.0, 0.5, 1.0])
        else:
            _pin_flat_yaxis(ax)  # a frozen scale with no bound beside it: one tick, at its value
        # the coord names the strip, horizontal (a coord name reads badly rotated) over its score, bold for
        # the arm's best coord, on the side its y ticks take -- alternating down the figure, so one margin
        # doesn't carry every label. Sided first: positioning a y label sets its vertical alignment for the
        # rotated one (bottom / top), and this one is centred on its strip
        side = "left" if len(axes) % 2 == 0 else "right"
        ax.yaxis.set_label_position(side)
        ax.yaxis.set_ticks_position(side)
        ax.set_ylabel(f"{coord}\n({score})", rotation=0, ha="left", va="center", ma="left", fontsize=fontsize_axes,
                      fontweight="bold" if coord == best else "normal")
        _wrap_text(ax.yaxis.label, _STRIP_CAPTION_W * fig.get_figwidth() * fig.dpi)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    # the names on a side start at a common x. A name sits labelpad points beyond its own tick labels, so
    # the pads make up each strip's difference from the widest block that side must clear -- the tick
    # labels alone on the right, where the name runs away from the panel, the tick labels plus the name on
    # the left, where it runs back toward one. The draw is what fills the tick labels in and lays them
    # out; widths are read off an explicit renderer and converted to points, labelpad's unit (so the save
    # dpi is moot).
    fig.canvas.draw()
    renderer, to_points = fig.canvas.get_renderer(), 72 / fig.dpi
    ticks = [max((t.get_window_extent(renderer).width for t in ax.get_yticklabels()), default=0.0) * to_points
             for ax in axes]
    names = [ax.yaxis.label.get_window_extent(renderer).width * to_points for ax in axes]
    for side, idxs in (("left", range(0, len(axes), 2)), ("right", range(1, len(axes), 2))):
        idxs = list(idxs)
        if idxs:
            span = max(ticks[i] + names[i] * (side == "left") for i in idxs)
            for i in idxs:
                axes[i].yaxis.labelpad = span - ticks[i] + 6

    handles = {}  # label -> handle, first strip to draw it winning: a coord whose loss records no bounds
    for ax in axes:                              # leaves them to a coord whose loss does
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    axes[0].legend(handles=list(handles.values()), loc="lower right", bbox_to_anchor=(1.0, 1.0),
                   ncol=len(handles), fontsize=fontsize_legend)
    _finish_curves(fig, axes, [], {}, plot_title, fpath_plot, fontsize_legend, subplot_border_width, dpi,
                   axes_blocks=_strip_blocks(strips, axes), box_blocks=True, alternate_sides=False)

def _strip_blocks(strips, axes):
    """The strip runs to box, grouped by the coords' top-level dimension: a coord's name joins its variables'
    pairs with '_' and the study crosses the first-listed variable slowest, so the component before the first '_'
    is the coarsest sweep the names carry -- LR--5.0e-6_Scale0--{100,10,1}, LR--5.0e-5_Scale0--{100,10,1} groups under
    its LR. A coord set with no such level (one variable, so every name its own group) gets no boxes rather
    than a box per strip."""
    blocks, level = [], None
    for (coord, *_), ax in zip(strips, axes):
        if coord.split("_")[0] != level:
            level = coord.split("_")[0]
            blocks.append([])
        blocks[-1].append(ax)
    return [] if len(blocks) == len(axes) else blocks

def _coord_panels(dataset, arm, coords):
    """{coord: {trial_num: (x_train, data_epoch)}} over `coords`' completed trials on `dataset` -- study coord
    order, a coord with none absent: each trial's data_trial.pkl per-batch series under its epoch axis, rebuilt the
    way the trial figures' is (n_examps_seen / examps_per_epoch), reading examps_per_epoch off the recorded artifacts
    -- coord_metadata.json's horizon -- rather than rebuilding a TrainConfig for it. What the strip figures and the
    logit-scale convergence plots draw (update_coord_strips, update_scale_convergence)."""
    panels = {}
    for coord in coords:
        dpath_coord = _dpath_coord(dataset, arm, coord)
        if not (dpath_coord / "_trial").exists():
            continue
        for dpath_trial in _trial_dpaths(dpath_coord):
            if _chkpt_dpaths(dpath_trial) is None:
                continue
            # read off the trial's own completion, not the coord dir: that exists from the moment a trial
            # launches, whereas coord_metadata.json is the subprocess's to write and a crash can precede it
            examps_per_epoch = load_json(dpath_coord / "coord_metadata.json")["horizon"]["examps_per_epoch"]
            data_epoch = load_pickle(dpath_trial / "data_trial.pkl")["epoch"]
            # as plot_metrics builds it: each batch's metrics are measured on the pre-step model, so the
            # curve anchors at 0 and the last stamp is dropped
            x_train = np.array([0.0, *(v / examps_per_epoch for v in data_epoch["n_examps_seen"][:-1])])
            panels.setdefault(coord, {})[dpath_trial.name] = (x_train, data_epoch)
    return panels

def _plot_scale_convergence(curves, lrs, label, title, spread_type, fpath, dpi):
    """`curves` [(coord, x, vals, spread)] -- every coord of an arm's logit scale (`label` names the
    parameterization on the y axis) over the epoch axis -- on one axes, each line coloured by its coord's lr.init
    (`lrs` {coord: value}: one colour per distinct value, in `curves`' order, so the yaml's) with the legend naming
    the values, not the coords, so the sweep's other dimension -- the scale's init -- reads off the lines sharing a
    colour. A spread (the agg figure's) shades its line's across-trial band, which one grey legend entry names by
    its type ('± STD' / '± STE', after `spread_type`). The `title` is stacked like the logit-scale tables' --
    heading / arm / dataset -- and sits flush left."""
    colors = {lr: f"C{i}" for i, lr in enumerate(dict.fromkeys(lrs[coord] for coord, *_ in curves))}
    fig, ax = plt.subplots(figsize=(8, 5))
    labelled = set()
    for coord, x, vals, spread in curves:
        lr = lrs[coord]
        ax.plot(x, vals, color=colors[lr], linewidth=1, label=None if lr in labelled else f"LR {fmt_name_value(lr)}")
        labelled.add(lr)
        if spread is not None:
            ax.fill_between(x, vals - spread, vals + spread, color=colors[lr], alpha=0.2)
    ax.set_xlim(left=0)
    ax.grid(True)
    handles, _ = ax.get_legend_handles_labels()
    if any(spread is not None for *_, spread in curves):
        handles.append(Patch(color="grey", alpha=0.2, label=_band_label(spread_type)))
    # outside the axes, hung off their top-right corner, so no line runs under it (the save is bbox-tight)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=8)
    _finish_curve_png(fig, ax, title, label, fpath, dpi)

@rank0
def update_scale_convergence(dataset, arm, cfg_stats):
    """Render `arm`'s logit-scale convergence plots for `dataset` --
    _dataset/DATASET/_arm/ARM/arm_summary/{scale,logscale}/{trials/TRIAL_IDX,agg}/convergence.png: every planned
    coord of the arm (the phase's matrix) with a completed trial there as one line -- the alpha the logits carry
    (scale/) or the log-scale parameter the model learns (logscale/) over the epoch axis (_coord_panels) -- coloured
    by the coord's lr.init, one legend entry per value (_plot_scale_convergence). trials/TRIAL_IDX/ draws trial n per
    coord, agg/ the mean over the coord's trials with a '± <spread_type>' band, series truncated to the shortest as
    the strips' are (_strip_data). Only for an arm sweeping BOTH lr.init and loss.logits.scalars.scale.init -- every
    coord drawn declaring both on the coord side of its overrides.json (a coord's params are read off its dir,
    written at its first trial's launch): with either fixed there is nothing to colour by, or one line per colour,
    which the strips draw already. Rendered with the arm's tables (update_arm_metrics)."""
    panels = _coord_panels(dataset, arm, _matrix()[dataset][arm])
    payloads = {coord: load_json(_dpath_coord(dataset, arm, coord) / "overrides.json")["coord"] for coord in panels}
    # no completed trial on this dataset yet, or not the sweep this figure is for
    if not panels or not all({"lr.init", "loss.logits.scalars.scale.init"} <= payload.keys() for payload in payloads.values()):
        return
    lrs = {coord: payload["lr.init"] for coord, payload in payloads.items()}
    dpath_arm = ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm / "arm_summary"
    subject = _title_lines(dataset, arm)
    for key, name, heading, label, *_ in _SCALE_PARAMS:
        def curve(coord, trial_panels, spread_type):
            x, (vals, spread), _ = _strip_data(trial_panels, key, None, spread_type)
            return coord, x, vals, spread

        for trial_num in sorted({trial_num for by_trial in panels.values() for trial_num in by_trial}, key=int):
            curves = [curve(coord, [by_trial[trial_num]], None) for coord, by_trial in panels.items() if trial_num in by_trial]
            _plot_scale_convergence(curves, lrs, label, f"{heading} (trial {trial_num})\n{subject}", cfg_stats.spread_type,
                                    dpath_arm / name / "trials" / trial_num / "convergence.png", cfg_stats.dpi)
        curves = [curve(coord, list(by_trial.values()), cfg_stats.spread_type) for coord, by_trial in panels.items()]
        _plot_scale_convergence(curves, lrs, label, f"{heading}\n{subject}", cfg_stats.spread_type,
                                dpath_arm / name / "agg" / "convergence.png", cfg_stats.dpi)

@rank0
def update_coord_strips(dataset, arm, cfg_stats, fontsize_axes=12, fontsize_ticks=8, fontsize_legend=8,
                      subplot_border_width=1, fig_width=10, height_fixed=1.8, height_panel=0.8):
    """Render `arm`'s strip figures for `dataset` --
    _dataset/DATASET/_arm/ARM/arm_summary/coord_strips/{trials/TRIAL_IDX,agg}/{scale,logscale,sim_grad_ent}.png:
    one panel of every planned coord of the arm (the phase's matrix) with a completed trial there, stacked
    into one figure per series (_STRIP_FIGURES: scale, the alpha the logits carry; logscale, the log-scale
    parameter the model learns; sim_grad_ent, the pair-level entropy of the similarity
    gradient the towers received -- the sim_grad_entropy figure's top panel), so an arm's coords read
    against each other on one epoch axis instead of one figure apiece. trials/TRIAL_IDX/ draws trial n per coord
    (a scale over its target-implied bound trio), agg/ the series alone -- no trio -- as the mean over the
    coord's trials with a spread band (_strip_data, _render_strips). A coord whose trials don't record a
    series (the pair entropy is an InfoNCE trial's with sim-grad-sums on) drops out of that figure, and an
    arm with none gets no such figure. Each strip's caption carries its Native Global mAP at the
    selected checkpoint under the coord's name -- on trials/TRIAL_IDX/ the trial's own, on agg/ the mean ± spread
    over the strip's trials, the cell the arm's scores table prints (_score_cells) -- and one caption is
    bold: on agg/ the arm's best coord's by the across-trial mean (_best_coords, as best_coord/ picks it), on
    trials/TRIAL_IDX/ that of the coord scoring highest in trial n, which need not be the same coord. Each figure is
    titled '<heading> (trial <n>)' / '<heading>' (_STRIP_FIGURES') over the arm and dataset lines, as the arm's
    logit-scale convergence plots are. The style
    defaults match plot_metrics', so a strip is the size its panel has in the trial's own figure.

    The epoch axis is the recorded artifacts' (_coord_panels). A coord with a frozen
    logit scale keeps its strip -- a flat line, read against its bound trio where there is one and otherwise
    ticked at its one value (_pin_flat_yaxis). Rendered with the arm's tables (update_arm_metrics)."""
    dpath_strips = (ArtifactManager.dpath_phase / "_dataset" / dataset / "_arm" / arm / "arm_summary"
                    / "coord_strips")
    coords = _matrix()[dataset][arm]
    panels = _coord_panels(dataset, arm, coords)
    if not panels:  # no completed trial on this dataset yet
        return
    # the captions' scores -- each trial's Native Global mAP at the selected checkpoint, as the arm's
    # scores table reads them -- and the bold caption: the agg figure's is the arm's best coord by their
    # across-trial mean (best_coord/'s pick), a trial's figure's the coord scoring highest in that trial
    arm_coords = [(arm, coord) for coord in coords]
    comps_by = _collect_comps(("native",), arm_coords, (dataset,))["native"]
    best_agg = _best_coords(arm_coords, (dataset,), comps_by)[(arm, dataset)]

    def score(coord, trial_nums):
        return _score_cells([comps_by[((arm, coord), dataset)][t]["map"] for t in trial_nums], ("Global",), cfg_stats.spread_type)[0]

    def best_at(trial_num):  # ties to the first in study order, as _best_coords breaks them
        scores = {coord: comps_by[((arm, coord), dataset)][trial_num]["map"]["global"]
                  for coord in coords if trial_num in comps_by[((arm, coord), dataset)]}
        return max(scores, key=scores.get)

    for key, req_key, sym, label, color, unit, name, heading in _STRIP_FIGURES:
        # the trials recording the series, per batch (every trial its logit scale; the pair entropy an InfoNCE
        # trial's with sim-grad-sums on, empty otherwise): a coord without it drops out of this figure
        recorded = {coord: {trial_num: panel for trial_num, panel in by_trial.items() if len(panel[1][key]) == len(panel[0])}
                    for coord, by_trial in panels.items()}
        recorded = {coord: by_trial for coord, by_trial in recorded.items() if by_trial}
        if not recorded:
            continue
        lines = _title_lines(dataset, arm)
        style = (cfg_stats.spread_type, fontsize_axes, fontsize_ticks, fontsize_legend, subplot_border_width, fig_width,
                 height_fixed, height_panel, cfg_stats.dpi)
        for trial_num in sorted({trial_num for by_trial in recorded.values() for trial_num in by_trial}, key=int):
            strips = [(coord, score(coord, [trial_num]), *_strip_data([by_trial[trial_num]], key, req_key, None))
                      for coord, by_trial in recorded.items() if trial_num in by_trial]
            _render_strips(strips, dpath_strips / "trials" / trial_num / f"{name}.png", best_at(trial_num), label, sym,
                           color, unit, f"{heading} (trial {trial_num})\n{lines}", *style)
        strips = [(coord, score(coord, by_trial), *_strip_data(list(by_trial.values()), key, req_key, cfg_stats.spread_type))
                  for coord, by_trial in recorded.items()]
        _render_strips(strips, dpath_strips / "agg" / f"{name}.png", best_agg, label, sym, color, unit,
                       f"{heading}\n{lines}", *style)

@rank0
def update_dataset_metrics(dataset, eval_regimes, cfg_stats):
    """Render `dataset`'s cross-arm tables/plots:
    _dataset/DATASET/dataset_summary/performance/{scores,convergence}.png (+ secondary/, see _render_stats_pngs):
    one ('Arm', 'Coord') row per planned arm (the phase's matrix), each at its BEST coord for this dataset, named in
    the row's Coord cell -- per regime, the coord with the highest across-trial mean Global mAP among the arm's
    coords with completed trials here, ties to the first in study order (_best_coords) -- so both its table row
    and its convergence curve are that coord's; arms with no completed trial here are omitted. Beside them, over the
    same rows (native's picks), the logit-scale tables dataset_summary/{scale,logscale}/table.png (_render_scale_tables).
    A dataset with no dir (no trial launched on it) is skipped.
    Rendered at every completion of a trial on this dataset (train.py) -- over whatever trials are in, so
    mid-sweep the rows carry different trial counts -- and by the runner on exit / tools.regen_stats."""
    dpath_dataset = ArtifactManager.dpath_phase / "_dataset" / dataset
    if not dpath_dataset.exists():
        return
    matrix = _matrix()
    arms = list(matrix[dataset])
    arm_coords = _matrix_arm_coords(matrix, (dataset,))
    comps_all = _collect_comps(eval_regimes, arm_coords, (dataset,))
    labels = _score_labels(cfg_stats.supp_scores, _nshot_names(comps_all))[0]
    subject = _title_lines(dataset)
    dpath_stats = dpath_dataset / "dataset_summary"

    def rowset_arms(regime_key):
        best = _best_coords(arm_coords, (dataset,), comps_all[regime_key])
        rows = [(arm, best[(arm, dataset)]) for arm in arms if (arm, dataset) in best]
        curves = [(row, *_curve(dataset, *row, regime_key)) for row in rows]
        return rows, comps_all[regime_key], curves

    scales_by = _collect_scales(arm_coords, (dataset,))
    _render_stats_pngs(dpath_stats / "performance", ("Arm", "Coord"), rowset_arms, dataset, subject, eval_regimes,
                       labels, cfg_stats)
    _render_scale_tables(dpath_stats, ("Arm", "Coord"), rowset_arms("native")[0], comps_all["native"], scales_by,
                         dataset, subject, cfg_stats)

def _override_value(config, key):
    """Effective value of dot-path `key` in a row's config.json dict; '-' when a segment is absent --
    the signal that the param is inert under that configuration (save_metadata_coord prunes it)."""
    node = config
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return "-"
        node = node[part]
    return str(node)

def _band_keys(side, rows, declared, config_by):
    """The params declared on `side` ('arm' / 'coord') across `rows`' overrides.json dicts
    (declared[row]), first-seen order (study order); a param whose effective value
    (config_by[row], _override_value) is identical across every row differentiates nothing -- drop
    the column (and with it the whole band when no column survives)."""
    keys = []
    for row in rows:
        for key in declared[row][side]:
            if key not in keys:
                keys.append(key)
    return [key for key in keys if len({_override_value(config_by[row], key) for row in rows}) > 1]

def _band_grids(band_specs, rows, config_by):
    """[(title, grid)] for the bands ([(title, keys)]) with surviving params: a header of param
    names only -- no key columns; the rows align with (and are labeled by) the aggregate Mean
    table's rows."""
    return [(title, [list(keys)] + [[_override_value(config_by[row], key) for key in keys] for row in rows])
            for title, keys in band_specs if keys]

def _map_groups(supp_scores, nshot_names):
    """The mAP sheets' merged group headers, [(group_title, n_group_cols), ...]: with supplemental
    columns enabled, banners split into title + 'Composite Scores' + one group header per enabled
    supplemental group; None (composite columns only) keeps full-width title banners, as the
    accuracy sheet always does."""
    groups = [("Composite Scores", 6)]
    if supp_scores["primitive"]:
        groups.append(("Primitive Scores", 6))
    if supp_scores["n-shot"] and nshot_names:
        groups.append(("N-Shot Scores", len(nshot_names)))
    return groups if len(groups) > 1 else None

def _write_sheet(ws, blocks, groups, bands, banner, n_keys, bold_high, heatmap, styled=True):
    """Lay one workbook sheet out from its blocks ((label, [(title, cell grid, killed row indices),
    ...]) -- the aggregate block labeled None, then the per-trial blocks), side by side one blank separator
    column apart, under the study banner cell '<repo-parent-dir> - CAMP/STUDY (<banner>)'.
    groups: None -> each table's banner is its title merged across the full table width;
    else [(group_title, n_group_cols), ...] -> the title sits over the block's n_keys key
    columns (merged across them when there are several), followed by one grey merged
    group-header cell per group (e.g. 'Composite Scores' over the composite columns,
    'Primitive Scores' over the primitive columns). bands ([(title, grid)], each grid a header
    + one-value-row-per-key grid in the sheet's row order; [] for none) render as the config
    column bands at the left, one blank separator column after each, with the score blocks all
    shifted right past them -- vertically aligned with the aggregate block's bottom Mean table
    so the Mean's key columns label their rows; band cells likewise get no winner-bold/heatmap
    styling. styled=False skips the winner-bold/heatmap styling of data cells altogether (the
    hardware sheet's readings aren't scores). A table's killed rows (those holding a killed trial,
    kill-thresh) take the killed yellow in place of the heatmap ramp."""
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")
    header_fill = PatternFill("solid", fgColor="EAEAEA")
    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    widths = {}  # col idx -> longest header/data cell text (banner/label cells overflow instead)

    dpath_study = ArtifactManager.dpath_phase.parents[1]  # CAMP/_study/STUDY/_phase/PHASE/
    study = ws.cell(row=1, column=1, value=f"{paths['root'].parent.name} - {dpath_study.parents[1].name}/{dpath_study.name} ({banner})")
    study.font = bold
    study.alignment = left

    offset = sum(len(g[0]) + 1 for _, g in bands)  # left bands + their separator columns
    col0 = 1 + offset  # blocks side by side, one blank separator column apart
    for block_label, tables in blocks:
        if block_label is not None:
            label_cell = ws.cell(row=1, column=col0, value=block_label)  # study-banner row, atop the block
            label_cell.font = bold
            label_cell.alignment = left
        # banner row + blank row above the tables; dataset tables lead in every block, so they
        # sit in the same rows across blocks (only the aggregate has the trailing Mean table)
        row = 3
        for title_text, grid, killed_rows in tables:
            n_cols = len(grid[0])  # key columns + one col per label (the hw Mean table carries extra crash columns)
            title = ws.cell(row=row, column=col0, value=title_text)
            title.font = bold
            title.alignment = left
            for c in range(col0, col0 + n_cols):  # border every cell of the banner so the merged ranges' edges all render
                ws.cell(row=row, column=c).border = border
            if groups is None:
                ws.merge_cells(start_row=row, start_column=col0, end_row=row, end_column=col0 + n_cols - 1)
            else:
                widths[col0] = max(widths.get(col0, 0), len(title_text))  # the title must fit its (key) column(s)
                if n_keys > 1:
                    ws.merge_cells(start_row=row, start_column=col0, end_row=row, end_column=col0 + n_keys - 1)
                gcol = col0 + n_keys
                for group_title, n_group in groups:
                    for c in range(gcol, gcol + n_group):  # fill every cell so the merged range renders grey
                        ws.cell(row=row, column=c).fill = header_fill
                    gcell = ws.cell(row=row, column=gcol, value=group_title)
                    gcell.font = bold
                    gcell.alignment = center
                    ws.merge_cells(start_row=row, start_column=gcol, end_row=row, end_column=gcol + n_group - 1)
                    gcol += n_group
            row += 1

            styles = _col_styles(grid, bold_high and styled, n_keys)
            for r, grid_row in enumerate(grid):
                for c, val in enumerate(grid_row):
                    cell = ws.cell(row=row, column=col0 + c, value=val)
                    cell.alignment = left if c < n_keys and r > 0 and val != "-" else center  # key cells left-aligned; '-' placeholders centered
                    cell.border = border
                    widths[col0 + c] = max(widths.get(col0 + c, 0), len(val))
                    if r == 0 or c < n_keys:
                        cell.font = bold
                        cell.fill = header_fill
                        continue
                    means, winners = styles[c]
                    if r in winners:
                        cell.font = bold
                    if heatmap and styled and r in means:
                        cell.fill = PatternFill("solid", fgColor=_KILLED_HEX if r in killed_rows else _heat_hex(means[r]))
                row += 1
            row += 1  # blank spacer row between tables
        # widest table decides the block's width (the hw Mean table carries extra crash columns)
        col0 += max(len(grid[0]) for _, grid, _ in tables) + 1

    # banner row of the aggregate block's bottom Mean table (dataset tables precede it)
    band_row = 3 + sum(len(grid) + 2 for _, grid, _ in blocks[0][1][:-1])
    band_col = 1
    for band_title, band_grid in bands:
        b_cols = len(band_grid[0])
        title = ws.cell(row=band_row, column=band_col, value=band_title)
        title.font = bold
        title.alignment = left
        for c in range(band_col, band_col + b_cols):
            ws.cell(row=band_row, column=c).border = border
        ws.merge_cells(start_row=band_row, start_column=band_col, end_row=band_row, end_column=band_col + b_cols - 1)
        row = band_row + 1
        for r, grid_row in enumerate(band_grid):
            for c, val in enumerate(grid_row):
                cell = ws.cell(row=row, column=band_col + c, value=val)
                cell.alignment = center
                cell.border = border
                widths[band_col + c] = max(widths.get(band_col + c, 0), len(val))
                if r == 0:  # header row (param names)
                    cell.font = bold
                    cell.fill = header_fill
            row += 1
        band_col += b_cols + 1

    for c in range(1, max(widths) + 1):
        # snug fit to each column's longest cell; blank separator columns get a small ~square width
        ws.column_dimensions[get_column_letter(c)].width = widths[c] + 2 if c in widths else 3

def fpath_workbook(dpath_phase, kind, regime_key):
    """Where the `kind` (armcoords / arms) workbook of the phase at `dpath_phase` (artifacts/CAMP/_study/STUDY/_phase/PHASE)
    lives for eval regime `regime_key`: phase_summary/<kind>/CAMP_STUDY_PHASE-<kind>.xlsx for native, the primary
    regime; phase_summary/<kind>/secondary/CAMP_STUDY_PHASE-<kind>_REGIME.xlsx for every other."""
    stem = f"{dpath_phase.parents[3].name}_{dpath_phase.parents[1].name}_{dpath_phase.name}-{kind}"
    dpath = dpath_phase / "phase_summary" / kind
    return dpath / f"{stem}.xlsx" if regime_key == "native" else dpath / "secondary" / f"{stem}_{regime_key}.xlsx"

@rank0
def update_phase_metrics(eval_regimes, cfg_stats):
    """Write the phase's workbooks, one per eval regime under
    artifacts/CAMP/_study/STUDY/_phase/PHASE/phase_summary/{armcoords,arms}/: CAMP_STUDY_PHASE-<kind>.xlsx for native,
    secondary/CAMP_STUDY_PHASE-<kind>_REGIME.xlsx for the rest (fpath_workbook). The armcoords/
    workbooks have one row per planned (arm, coord) (the phase's matrix), keyed by two columns 'Arm' + 'Coord'; the arms/ workbooks
    one row per arm, each arm shown at its BEST coord per dataset -- the coord with the highest
    across-trial mean Global mAP among the arm's coords with completed
    trials in that dataset, ties to the first in study order (_best_coords; a per-regime
    pick, so the workbook's mAP and accuracy sheets show the same coord) -- keyed by 'Arm' + 'Coord'
    too, the Coord cell naming that pick: a per-(arm, dataset) value, so every dataset table (aggregate
    and trial blocks alike, all three sheets) carries it ('-' where the arm has no completed trial in
    that dataset) and the cross-dataset Mean table shows '-'. The refine phase writes arms/ only: each arm
    there has the single coord per dataset screening picked for it, so an armcoords/ workbook would repeat
    arms/ row for row. Every table below is laid out identically in both, over its own rows.

    Each workbook has the sheets 'mAP' (comp map scores, Global/ID/OOD/I2T/I2I/T2I score
    columns), 'Acc' (comp acc, single I2T column), 'scale' / 'logscale' and/or their numbered 1 / 2 pairs (by
    the rows' logit scales, see below) and 'HW' -- both score sheets source the selected checkpoints (eval/sel/), so the accuracy
    sheet holds the acc scores at the best-mAP checkpoint. supp_scores ({'primitive', 'n-shot'} -> bool) appends the
    enabled supplemental score columns (_score_labels: the per-partition primitive scores, then the
    ID-partition n-shot bucket scores -- one column per bucket, '-' where a dataset's files lack the
    bucket) to the right of both sheets' tables, and splits each mAP-sheet table banner into the
    title (over the key columns) plus grey merged 'Composite Scores' / 'Primitive Scores' / 'N-Shot
    Scores' group headers over their column groups (the accuracy sheet keeps full-width merged title
    banners). Each sheet opens with a bold '<repo-parent-dir> - CAMP/STUDY (<eval regime name>; mean ± <spread>)'
    title cell (e.g. 'bc_dev - dev/dev (Standard; mean ± std)'; _agg_label over the mAP sheet's cells) and a blank row, then
    stacks one table per study dataset vertically -- a bold left-aligned title banner, then a
    table of header row (key columns + one column per score label) and one '<key cells> (n_trials)'
    row per row key, then a blank spacer row before the next dataset -- with the always-shown 'Mean'
    summary table at the bottom: one row per key, each cell the arithmetic mean, across datasets with
    completed trials, of that row/label's per-dataset mean (a point value, no spread). Cells are '-'
    (0 trials), the mean (1 trial) or 'mean ± spread' (>1 trial), aggregated
    across the row's completed trials' scores.comp for the workbook's eval regime. A row appears only
    once it has >= 1 completed trial in some dataset -- it then appears in every table of both sheets,
    with blank '-' rows in dataset tables lacking its trials; rows with no completed trials anywhere
    are omitted entirely. When bold_high is True, the highest-mean cell in each score column is
    bolded (ties included; '-' cells ignored). When ordered is True, each sheet's rows are ordered by
    its own metric's Mean-table first score column -- 'Global' for mAP, 'I2T' for accuracy -- descending;
    when False, rows keep the fixed matrix order (arms, then coords within each arm).
    Within a sheet one row order is shared across all tables, but the two sheets' orders may differ.
    heatmap shades each score cell white->#ff5533 by value over a fixed 0.00->100.00 (False leaves
    cells unshaded). '-' cells are never shaded. To the right of this aggregate block sit per-trial
    blocks (one blank separator column apart): a 'trial <n>' label in the study-banner row,
    then the per-dataset tables only (no Mean summary) built from trial n alone,
    sitting in the same rows as the aggregate block's dataset tables -- plain key cells (no trial
    counts), single-trial cells, '-' where that trial hasn't completed -- sharing the
    aggregate block's rows/order.

    overrides adds the config bands -- 'Arm Overrides' and 'Coord Overrides' -- to each
    sheet, in a left column band that the score blocks shift right past (one blank separator column
    between each), vertically aligned with the aggregate block's bottom Mean table so the Mean's key
    columns label their rows: one column per param declared on that side of the study matrix
    (ablation-arms for the arm band, hpo-coords for the coord band: the union of the rows' overrides.json
    'arm' / 'coord' keys, first-seen order), each cell the row's effective value resolved from its
    config.json (an arms/ row reads its best coord's; the arms/ workbooks carry the coord band only
    while every row's best coord is the same in each dataset it has trials in -- a row whose pick differs
    between datasets has no single coord config to show, and the band is dropped) -- '-' when the param is
    absent there, the signal that it is inert under that configuration (e.g. loss2.* with loss.blend.lambda
    0.0). Params whose effective value is identical across every row of the workbook are omitted
    (they differentiate nothing); a band all of whose params are uniform is omitted entirely. These
    tables get no winner-bold/heatmap styling. The third sheet, 'HW', mirrors the
    score sheets' layout (same study banner, aggregate block of per-dataset tables + bottom Mean
    table, per-trial blocks, overrides bands, and the mAP sheet's row order) with hardware readings in
    place of scores: Time Trial / Mean Time Train / Mean Time Eval (whole seconds) and Peak RAM /
    Peak VRAM (whole GB) columns, per-trial readings parsed from trial_metadata.json (float-seconds
    runtime strings; 'used/total GB' memory strings, numerator taken), every cell rounded to the
    nearest int. Each table aggregates the same trials as its score-sheet counterpart: dataset tables
    the mean across that dataset's completed trials ('<key cells> (n_trials)' labels, '-' rows where
    the row has none there), trial-block tables that trial's single-trial readings ('-' where its trial
    hasn't completed), and the Mean table the mean across datasets with completed trials of the row's
    per-dataset trial means -- plus Total Crashes RAM / VRAM / Other columns (Mean table only, since
    they don't decompose per dataset/trial), each cell the row's crash total of that cause across all
    its trials (seeds + datasets, completed or not; an arms/ row sums its best coords'), read from
    coord_metadata.json's n_crashes. A row holding a killed trial (kill-thresh; the score sheets'
    yellow rows) reads 'X' across its readings -- a run cut short, its wall-clock not comparable --
    in every table it is killed in (its trial's block, its dataset's table, the Mean table), the crash
    totals still counted. Hardware cells get no winner-bold/heatmap styling. The 'scale' and 'logscale'
    sheets, between the score sheets and 'HW', are laid out the same way again (the mAP sheet's rows, overrides
    bands, no styling) over the trials' logit-scale readings (_collect_scales, _trial_scales): Init / Sel / Best /
    Final columns -- the alpha the logits carry ('scale') or the log alpha parameter ('logscale') at checkpoint 0,
    at the coord's selected checkpoint, at the trial's own best and at the last recorded batch -- aggregated
    exactly as the score cells are ('mean ± spread' across a row's trials, the Mean table averaging the
    per-dataset means), an arms/ row reading its best coords' trials. The rows split by the scales they record
    (_scale_row_sets): 'scale' / 'logscale' carry the rows recording the primary logit scale alone (1-loss arms),
    and 'scale1', 'scale2', 'logscale1', 'logscale2' -- after them, before 'HW' -- those recording loss2's term's
    own as well (separate logit scalars, loss.logits.scalars.shared false), each set written only where it has rows.
    Column widths
    hug each column's longest header/data cell (banner/label text overflows); blank separator columns
    get a small ~square width. Regenerated at the end of each full seed sweep of the matrix (train.py,
    seed_sweep_complete) and unconditionally by the runner on exit / tools.regen_stats."""
    spread_type, bold_high, ordered, heatmap, supp_scores, overrides = (
        cfg_stats.spread_type, cfg_stats.bold_high, cfg_stats.ordered, cfg_stats.heatmap, cfg_stats.supp_scores,
        cfg_stats.overrides)
    matrix = _matrix()
    datasets = list(matrix)
    arms = _matrix_arms(matrix, datasets)
    arm_coords = _matrix_arm_coords(matrix, datasets)

    comps_all = _collect_comps(eval_regimes, arm_coords, datasets)
    # update_chkpt_selection materializes every completed trial's sel/ files, all regimes
    # together, so row presence and trials are regime-independent. an (arm, coord) gets
    # rows only once it has >= 1 completed trial in some dataset; it then appears in every dataset
    # table (blank '-' row where that dataset has no trials for it yet)
    comps_ref = next(iter(comps_all.values()))
    rows_ac = [row for row in arm_coords if any(comps_ref[(row, dataset)] for dataset in datasets)]
    trial_nums = sorted({trial_num for comps in comps_ref.values() for trial_num in comps}, key=int)
    hw_by, crashes_by = _collect_hw(arm_coords, datasets)
    scales_by = _collect_scales(arm_coords, datasets)

    declared_ac, config_ac = {}, {}
    if overrides:
        # an (arm, coord) row's overrides.json / config.json are written per dataset
        # (_dataset/DATASET/_arm/ARM/_coord/COORD/) but identical across them, so each row reads its
        # from the first dataset it has completed trials in
        dpaths = {row: _dpath_coord(next(d for d in datasets if comps_ref[(row, d)]), *row) for row in rows_ac}
        declared_ac = {row: load_json(dpaths[row] / "overrides.json") for row in rows_ac}  # {'arm': {...}, 'coord': {...}}
        config_ac = {row: load_json(dpaths[row] / "config.json") for row in rows_ac}

    def build_blocks(headers, rows, key_cells, comps_by, score_key, labels, mult=100.0, reorder=True):
        """A score sheet's blocks, left to right: (label, [(title, cell grid), ...]) -- the aggregate
        block (label None): one table per study dataset, then the always-shown 'Mean'
        cross-dataset summary table at the bottom; then one block per completed trial (label
        'trial <n>'): the per-dataset tables only (no Mean summary), built from that
        trial alone -- plain key cells (no trial counts), single-trial cells, '-'
        where that trial hasn't completed. key_cells(row, dataset) -> the row's key cells
        (one per header) in that dataset's tables, dataset None the Mean table's: the row itself in
        the armcoords workbooks, the arm + its best coord there in the arms ones. Rows are shared
        across all blocks -- when ordered (and `reorder`), pinned to the aggregate Mean-table's first score column
        (labels[0]), descending. Each table carries the indices of its rows holding a killed trial
        (kill-thresh; in the Mean table, one from any dataset) for _write_sheet's yellow
        shading. Also returns the sheet's row order. The logit-scale sheets build the same blocks off
        _collect_scales' entries (`mult` 1, as _score_cells'), over the mAP sheet's rows as given (reorder False)."""
        xmeans = _cross_dataset_means(rows, datasets, comps_by, score_key, labels, mult)
        rows = _order_rows(rows, xmeans, labels[0]) if ordered and reorder else rows

        tables = []
        for dataset in datasets:
            grid, killed_rows = _stats_table_grid(
                headers,
                labels,
                [(key_cells(row, dataset), list(comps_by[(row, dataset)].values())) for row in rows],
                score_key,
                spread_type,
                mult,
            )
            tables.append((DATASET_ALIAS2NAME[dataset], grid, killed_rows))
        xgrid = [[*headers, *labels]]
        xkilled = set()
        for r, row in enumerate(rows, 1):
            xgrid.append([*key_cells(row, None)]
                         + ["-" if xmeans[(row, label)] is None else _fmt_num(xmeans[(row, label)]) for label in labels])
            if any(comp["killed"] for dataset in datasets for comp in comps_by[(row, dataset)].values()):
                xkilled.add(r)
        tables.append(("Mean", xgrid, xkilled))
        blocks = [(None, tables)]

        for trial_num in trial_nums:
            stables = []
            for dataset in datasets:
                grid = [[*headers, *labels]]
                killed_rows = set()
                for r, row in enumerate(rows, 1):
                    comp = comps_by[(row, dataset)].get(trial_num)
                    grid.append([*key_cells(row, dataset)]
                                + ["-" if comp is None or label.lower() not in comp[score_key]
                                   else _fmt_num(comp[score_key][label.lower()] * mult)
                                   for label in labels])
                    if comp is not None and comp["killed"]:
                        killed_rows.add(r)
                stables.append((DATASET_ALIAS2NAME[dataset], grid, killed_rows))
            blocks.append((f"trial {trial_num}", stables))
        return blocks, rows

    def build_hw_blocks(headers, rows, key_cells, hw_by, crash_totals):
        """The 'HW' sheet's blocks, structured like build_blocks' (aggregate
        block of per-dataset tables + Mean table, then per-trial blocks; key_cells as there) over
        the hw readings (hw_by[(row, dataset)][trial_num]): header key columns + _HW_LABELS (the Mean
        table appends the _HW_CRASH_LABELS crash totals, crash_totals[row]), cells the rounded mean
        of the row's per-trial readings ('-' when the row has none there; 'X' across the readings when
        the row holds a killed trial, kill-thresh -- the score sheets' yellow rows -- a run cut
        short, its readings not comparable; the Mean table's crash totals stand); the Mean table means
        the per-dataset trial means across datasets."""

        def hw_row(cells, readings, killed):
            if not readings:
                return [*cells] + ["-"] * len(_HW_LABELS)
            if killed:
                return [*cells] + ["X"] * len(_HW_LABELS)
            return [*cells] + [str(round(np.mean([r[hw_label] for r in readings]))) for hw_label in _HW_LABELS]

        tables = []
        for dataset in datasets:
            grid = [[*headers, *_HW_LABELS]]
            for row in rows:
                readings = list(hw_by[(row, dataset)].values())
                cells = key_cells(row, dataset)
                grid.append(hw_row([*cells[:-1], f"{cells[-1]} ({len(readings)})"], readings, any(r["killed"] for r in readings)))
            tables.append((DATASET_ALIAS2NAME[dataset], grid, set()))
        xgrid = [[*headers, *_HW_LABELS, *_HW_CRASH_LABELS]]
        for row in rows:
            dataset_means = [
                {hw_label: np.mean([r[hw_label] for r in hw_by[(row, dataset)].values()]) for hw_label in _HW_LABELS}
                for dataset in datasets if hw_by[(row, dataset)]
            ]
            killed = any(r["killed"] for dataset in datasets for r in hw_by[(row, dataset)].values())
            xgrid.append(hw_row(key_cells(row, None), dataset_means, killed) + [str(crash_totals[row][kind]) for kind in _CRASH_KINDS])
        tables.append(("Mean", xgrid, set()))
        blocks = [(None, tables)]

        for trial_num in trial_nums:
            stables = []
            for dataset in datasets:
                grid = [[*headers, *_HW_LABELS]]
                for row in rows:
                    trial = hw_by[(row, dataset)].get(trial_num)
                    grid.append(hw_row(key_cells(row, dataset), [] if trial is None else [trial], trial is not None and trial["killed"]))
                stables.append((DATASET_ALIAS2NAME[dataset], grid, set()))
            blocks.append((f"trial {trial_num}", stables))
        return blocks

    nshot_names = _nshot_names(comps_all)
    map_labels, acc_labels = _score_labels(supp_scores, nshot_names)
    map_groups = _map_groups(supp_scores, nshot_names)

    def write_workbook(fpath, headers, rows, key_cells, comps_by, hw_by, scales_by, crash_totals, band_specs, config_by,
                       regime_name):
        wb = Workbook()
        ws_map = wb.active
        ws_map.title = "mAP"
        map_blocks, map_rows = build_blocks(headers, rows, key_cells, comps_by, "map", map_labels)
        banner = f"{regime_name}; {_agg_label(spread_type, [grid for _, tables in map_blocks for _, grid, _ in tables])}"
        _write_sheet(ws_map, map_blocks, map_groups, _band_grids(band_specs, map_rows, config_by), banner, len(headers),
                     bold_high, heatmap)
        acc_blocks, acc_rows = build_blocks(headers, rows, key_cells, comps_by, "acc", acc_labels)
        _write_sheet(wb.create_sheet("Acc"), acc_blocks, None, _band_grids(band_specs, acc_rows, config_by),
                     banner, len(headers), bold_high, heatmap)
        # the logit-scale and hardware sheets share the mAP sheet's row order (and so its overrides bands); the
        # scale sheets split the rows by the scales they record, one-scale rows then two-scale ones
        for tables, rows_set in _scale_row_sets(map_rows, lambda row: [trial for dataset in datasets
                                                                       for trial in scales_by[(row, dataset)].values()]):
            for key, name, _ in tables:
                blocks, _ = build_blocks(headers, rows_set, key_cells, scales_by, key, _SCALE_LABELS, mult=1.0, reorder=False)
                _write_sheet(wb.create_sheet(name), blocks, None, _band_grids(band_specs, rows_set, config_by), banner,
                             len(headers), bold_high, heatmap, styled=False)
        _write_sheet(wb.create_sheet("HW"), build_hw_blocks(headers, map_rows, key_cells, hw_by, crash_totals),
                     None, _band_grids(band_specs, map_rows, config_by), banner, len(headers), bold_high, heatmap, styled=False)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        wb.save(fpath)

    band_specs_ac = [("Arm Overrides", _band_keys("arm", rows_ac, declared_ac, config_ac)),
                     ("Coord Overrides", _band_keys("coord", rows_ac, declared_ac, config_ac))] if overrides else []
    crash_totals_ac = {
        row: {kind: sum(crashes_by[(row, dataset)][kind] for dataset in datasets) for kind in _CRASH_KINDS}
        for row in rows_ac
    }
    for regime_key, regime_name in eval_regimes.items():
        comps_by = comps_all[regime_key]
        if ArtifactManager.dpath_phase.name != "refine":
            write_workbook(fpath_workbook(ArtifactManager.dpath_phase, "armcoords", regime_key),
                           ("Arm", "Coord"), rows_ac, lambda row, dataset: row, comps_by, hw_by, scales_by,
                           crash_totals_ac, band_specs_ac, config_ac, regime_name)
        # arms: each arm at its best coord per dataset under this regime, the pick
        # named in the row's Coord cell -- '-' where the arm has no trials in that dataset, and in the
        # Mean table (dataset None: no single pick there)
        rows, comps_arms, best = _arm_rows(arms, arm_coords, datasets, comps_by)

        def key_cells_arms(row, dataset):
            return (row[0], best[(row[0], dataset)] if (row[0], dataset) in best else "-")

        hw_arms, scales_arms = ({
            ((arm,), dataset): by[((arm, best[(arm, dataset)]), dataset)] if (arm, dataset) in best else {}
            for (arm,) in rows
            for dataset in datasets
        } for by in (hw_by, scales_by))
        crash_totals_arms = {
            (arm,): {kind: sum(crashes_by[((arm, best[(arm, dataset)]), dataset)][kind]
                               for dataset in datasets if (arm, dataset) in best)
                     for kind in _CRASH_KINDS}
            for (arm,) in rows
        }
        band_specs_arms, config_arms = [], {}
        if overrides:
            # an arms/ row reads its first best coord's overrides.json / config.json: the arm's params are the same
            # in every coord of it, and the coord band is written only while every row's picks agree on one coord
            # across its datasets -- a row picked differently per dataset has no single coord config to show
            picks = {(arm,): list(dict.fromkeys((arm, best[(arm, dataset)]) for dataset in datasets if (arm, dataset) in best))
                     for (arm,) in rows}
            declared_arms = {row: declared_ac[picks[row][0]] for row in rows}
            config_arms = {row: config_ac[picks[row][0]] for row in rows}
            band_specs_arms = [("Arm Overrides", _band_keys("arm", rows, declared_arms, config_arms))]
            if all(len(picks[row]) == 1 for row in rows):
                band_specs_arms.append(("Coord Overrides", _band_keys("coord", rows, declared_arms, config_arms)))
        write_workbook(fpath_workbook(ArtifactManager.dpath_phase, "arms", regime_key),
                       ("Arm", "Coord"), rows, key_cells_arms, comps_arms, hw_arms, scales_arms, crash_totals_arms,
                       band_specs_arms, config_arms, regime_name)


def _collect_test_scores(regime_keys, arm_coords, datasets):
    """(comps_all, chkpts) over the test tree (ArtifactManager.dpath_phase): per eval regime, each
    (arm, coord) x dataset's scored-trial score maps keyed by trial number (the trial dir name; empty
    dict -> no scored trials yet) -- comps_all[regime_key][((arm, coord), dataset)][trial_num] is a
    _comp_entry (+ 'killed': False, as _collect_comps' entries) read from the trial's _trial/TRIAL_IDX/eval/sel/ score file (scores.json for native,
    secondary/scores_REGIME.json for the rest; test.py writes all regimes
    together, so any regime's presence marks the trial scored) -- and chkpts[((arm, coord), dataset)]
    the checkpoint index the combo's trainval models were saved at: the chkpt_stop of the coord's
    config.json copy (test._seed_test_tree); no entry where the combo has no scored trials."""
    comps_all = {regime_key: {} for regime_key in regime_keys}
    chkpts = {}
    for arm, coord in arm_coords:
        for dataset in datasets:
            dpath_coord = _dpath_coord(dataset, arm, coord)
            comps = {regime_key: {} for regime_key in regime_keys}
            if (dpath_coord / "_trial").exists():
                for dpath_trial in _trial_dpaths(dpath_coord):
                    for regime_key in regime_keys:
                        fpath_scores = fpath_eval_scores(dpath_trial / "eval" / "sel", regime_key)
                        if fpath_scores.exists():
                            # never killed: trainval runs no evals, so kill-thresh never fires
                            comps[regime_key][dpath_trial.name] = {**_comp_entry(load_json(fpath_scores)), "killed": False}
                            chkpts[((arm, coord), dataset)] = load_json(dpath_coord / "config.json")["chkpt-stop"]
            for regime_key in regime_keys:
                comps_all[regime_key][((arm, coord), dataset)] = comps[regime_key]
    return comps_all, chkpts

def _build_test_blocks(rows, datasets, trial_nums, comps_by, chkpts, score_key, labels, spread_type, ordered):
    """A test score sheet's blocks, laid out like update_phase_metrics' build_blocks (aggregate
    block of per-dataset tables + bottom 'Mean' cross-dataset summary, then one per-trial block of
    the per-dataset tables alone) with a third 'Chkpt' key column after 'Arm'/'Coord': the
    checkpoint index the combo's trainval models were saved at -- a per-(row, dataset) value, so the
    dataset tables (aggregate and trial blocks alike) carry it and the cross-dataset Mean table shows
    '-'. Rows are shared across all blocks -- when ordered, pinned to the aggregate Mean-table's
    first score column (labels[0]), descending. Also returns the sheet's row order."""
    xmeans = _cross_dataset_means(rows, datasets, comps_by, score_key, labels)
    rows = _order_rows(rows, xmeans, labels[0]) if ordered else rows
    headers = ("Arm", "Coord", "Chkpt")

    def chkpt_cell(row, dataset):
        return str(chkpts[(row, dataset)]) if (row, dataset) in chkpts else "-"

    tables = []
    for dataset in datasets:
        grid = [[*headers, *labels]]
        for row in rows:
            score_maps = [comp[score_key] for comp in comps_by[(row, dataset)].values()]
            grid.append([row[0], f"{row[1]} ({len(score_maps)})", chkpt_cell(row, dataset),
                         *_score_cells(score_maps, labels, spread_type)])
        tables.append((DATASET_ALIAS2NAME[dataset], grid, set()))
    xgrid = [[*headers, *labels]]
    for row in rows:
        xgrid.append([*row, "-"] + ["-" if xmeans[(row, label)] is None else _fmt_num(xmeans[(row, label)]) for label in labels])
    tables.append(("Mean", xgrid, set()))
    blocks = [(None, tables)]

    for trial_num in trial_nums:
        stables = []
        for dataset in datasets:
            grid = [[*headers, *labels]]
            for row in rows:
                comp = comps_by[(row, dataset)].get(trial_num)
                grid.append([*row, chkpt_cell(row, dataset)]
                            + ["-" if comp is None or label.lower() not in comp[score_key]
                               else _fmt_num(comp[score_key][label.lower()] * 100)
                               for label in labels])
            stables.append((DATASET_ALIAS2NAME[dataset], grid, set()))
        blocks.append((f"trial {trial_num}", stables))
    return blocks, rows

@rank0
def update_test_stats(eval_regimes, cfg_stats):
    """Write the test workbooks, one per eval regime under artifacts/CAMP/_study/STUDY/_phase/test/phase_summary/arms/:
    CAMP_STUDY_test-arms.xlsx for native, secondary/CAMP_STUDY_test-arms_REGIME.xlsx for the rest (fpath_workbook)
    (ArtifactManager.dpath_phase = the test dir; every trainval model already sits at its refine-selected
    best-mAP checkpoint). Each workbook is laid out like the phase_summary/armcoords/ ones --
    'mAP' + 'Acc' sheets of stacked per-dataset tables + bottom Mean
    summary, per-trial blocks, and the 'Arm Overrides' / 'Coord Overrides' config bands (read from
    the test tree's coord config.json/overrides.json copies), with all of stats.yaml's styling
    (spread-type/bold-high/ordered/heatmap/supp-scores/overrides/dpi) applied the same way -- except
    that a third 'Chkpt' key column carries each (row, dataset)'s saved-checkpoint index
    (_build_test_blocks) and there is no 'HW' sheet (the readings describe
    training trials; test runs none). Rows and scores come from the test tree's per-trial score
    files (_collect_test_scores) over the recorded matrix, same row-presence rule as the phase
    workbooks: a planned (arm, coord) appears once it has >= 1 scored trial in some dataset.
    Alongside, each dataset's score tables, like the phase's dataset_summary/ ones:
    _dataset/DATASET/dataset_summary/performance/{scores,secondary/scores_REGIME}.png (_render_stats_pngs), one
    ('Arm', 'Coord') row per row with >= 1 scored trial in the dataset -- trainval runs each arm at its one
    refine pick, so no best-coord selection -- and no convergence.png (test scores a single checkpoint)."""
    spread_type, bold_high, ordered, heatmap, supp_scores, overrides, dpi = (
        cfg_stats.spread_type, cfg_stats.bold_high, cfg_stats.ordered, cfg_stats.heatmap, cfg_stats.supp_scores,
        cfg_stats.overrides, cfg_stats.dpi)
    matrix = _matrix()
    datasets = list(matrix)
    arm_coords = _matrix_arm_coords(matrix, datasets)
    comps_all, chkpts = _collect_test_scores(eval_regimes, arm_coords, datasets)
    comps_ref = next(iter(comps_all.values()))
    rows = [row for row in arm_coords if any(comps_ref[(row, dataset)] for dataset in datasets)]
    trial_nums = sorted({trial_num for comps in comps_ref.values() for trial_num in comps}, key=int)

    band_specs, config_by = [], {}
    if overrides:
        # a row's config.json/overrides.json copies are per dataset but identical across them, so
        # each row reads its from the first dataset it has scored trials in
        dpaths = {row: _dpath_coord(next(d for d in datasets if comps_ref[(row, d)]), *row) for row in rows}
        declared = {row: load_json(dpaths[row] / "overrides.json") for row in rows}  # {'arm': {...}, 'coord': {...}}
        config_by = {row: load_json(dpaths[row] / "config.json") for row in rows}
        band_specs = [("Arm Overrides", _band_keys("arm", rows, declared, config_by)),
                      ("Coord Overrides", _band_keys("coord", rows, declared, config_by))]

    nshot_names = _nshot_names(comps_all)
    map_labels, acc_labels = _score_labels(supp_scores, nshot_names)
    map_groups = _map_groups(supp_scores, nshot_names)

    for regime_key, regime_name in eval_regimes.items():
        comps_by = comps_all[regime_key]
        wb = Workbook()
        ws_map = wb.active
        ws_map.title = "mAP"
        map_blocks, map_rows = _build_test_blocks(rows, datasets, trial_nums, comps_by, chkpts, "map", map_labels,
                                                  spread_type, ordered)
        banner = f"{regime_name}; test; {_agg_label(spread_type, [grid for _, tables in map_blocks for _, grid, _ in tables])}"
        _write_sheet(ws_map, map_blocks, map_groups, _band_grids(band_specs, map_rows, config_by), banner, 3,
                     bold_high, heatmap)
        acc_blocks, acc_rows = _build_test_blocks(rows, datasets, trial_nums, comps_by, chkpts, "acc", acc_labels,
                                                  spread_type, ordered)
        _write_sheet(wb.create_sheet("Acc"), acc_blocks, None, _band_grids(band_specs, acc_rows, config_by),
                     banner, 3, bold_high, heatmap)
        fpath = fpath_workbook(ArtifactManager.dpath_phase, "arms", regime_key)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        wb.save(fpath)

    for dataset in datasets:
        rows_dataset = [row for row in rows if comps_ref[(row, dataset)]]
        if rows_dataset:
            _render_stats_pngs(ArtifactManager.dpath_phase / "_dataset" / dataset / "dataset_summary" / "performance",
                               ("Arm", "Coord"), lambda regime_key, rows=rows_dataset: (rows, comps_all[regime_key], []),
                               dataset, _title_lines(dataset), eval_regimes, map_labels, cfg_stats)


@rank0
def plot_metrics(
        data_tracker,
        dpath_trial,
        nshot_bucket_names,
        epoch_size,
        hpsm,
        eval_regimes,
        dpi,
        fontsize_axes=12,
        fontsize_ticks=8,
        fontsize_legend=8,
        subplot_border_width=1,
        fig_width=10,
        height_panel_scores=1.83,
        height_panel_general=0.8,
    ):
    data = data_tracker.data
    data_epoch = data["epoch"]
    data_eval = data["eval"]
    # three title lines: arm, coord, then the dataset (plus, per eval regime, the regime's name)
    dpath_coord = ArtifactManager.dpath_coord
    title_prefix = _title_lines(ArtifactManager.dataset, dpath_coord.parent.parent.name, dpath_coord.name)

    # eval panels (retrieval / n-shot / accuracy) are drawn only when eval ran;
    # train panels (loss / grad norm / lr) plot whenever train data is present (e.g. train_pt=trainval).
    has_eval = "scores" in data_eval

    # tracked in examples under the hood; plotted in epoch units
    x_eval = [v / epoch_size for v in data_eval["n_examps_seen"]]
    # n_examps_seen is stamped post-batch, but each batch's metrics (loss, grads, stats, lr) are
    # measured on the pre-step model -- stamp at batch start so the train curves anchor at 0
    x_train = [0.0, *(v / epoch_size for v in data_epoch["n_examps_seen"][:-1])]

    # under learning_curves/: the five eval-score panels go to scores.png for the native regime and to
    # secondary/scores_REGIME.png for each other eval regime, the evals' similarity / target diagnostics
    # to sim_targ_val_{id,ood,comb}.png and their per-dim embedding energies / variances to emb_energy.png /
    # emb_var.png (a trial with no eval data -- the trainval phase -- gets none of these),
    # and the rest, the same for every regime,
    # to optim.png (loss, its variance and decorrelation penalties under loss.vicreg, model gradient and step norms, LR),
    # sim_targ_train.png (the train batches' similarity /
    # target diagnostics: the sim-grad sums, hard-pair margins and S / P / Q panels), scale.png / logscale.png (the logit scale, as
    # the alpha the logits carry / as the log alpha parameter the model learns, over its InfoNCE
    # gradient decomposition), KL.png (the InfoNCE KL decomposition), sim_grad_entropy.png (the InfoNCE
    # similarity-gradient entropies), bias.png (the learnable logit biases) and unitless_loss_blend.png (a unitless
    # loss blend's effective lambda) -- every figure but optim.png only for a trial recording its series. Within a figure every panel is
    # the same height (in; height_panel_scores for the scores, height_panel_general for the rest), and
    # the figure is as tall as its panels plus the ~1.8 in its title and x label take -- so a panel is
    # the same size however many the figure holds.
    height_fixed = 1.8
    if has_eval:
        for regime_key, regime_name in eval_regimes.items():
            plot_score_curves(
                data_eval,
                x_eval,
                nshot_bucket_names,
                fontsize_axes,
                fontsize_ticks,
                fontsize_legend,
                subplot_border_width,
                fig_width,
                height_fixed,
                height_panel_scores,
                dpi,
                regime_key=regime_key,
                plot_title=f"{title_prefix} ({regime_name})",
                fpath_plot=regime_path(dpath_trial / "learning_curves", regime_key, "scores", ".png"),
            )
    plot_optim_curves(
        data_epoch,
        data_eval,
        x_train,
        x_eval,
        dpath_trial,
        has_eval,
        fontsize_axes,
        fontsize_ticks,
        fontsize_legend,
        subplot_border_width,
        fig_width,
        height_fixed,
        height_panel_general,
        dpi,
        plot_title=title_prefix,
        output_filename="learning_curves/optim.png",
    )
    plot_sim_targ_curves(
        data_epoch,
        x_train,
        lambda cols: _train_hist_columns(cols, x_train),
        dpath_trial,
        fontsize_axes,
        fontsize_ticks,
        fontsize_legend,
        subplot_border_width,
        fig_width,
        height_fixed,
        height_panel_general,
        dpi,
        hpsm,
        plot_title=title_prefix,
        output_filename="learning_curves/sim_targ_train.png",
    )
    if has_eval:
        # the evals' own, per partition and combined (EvaluationPipeline.loss_metrics' sim_targ): one point per
        # eval, the base eval included, at its epoch, the strips one column per eval (_eval_hist_columns). A
        # partition without one full loss chunk reads None at every eval (a list of them here) and gets no figure
        labels = {"id": "ID Val", "ood": "OOD Val", "comb": "ID+OOD Val"}
        for partition, stats in data_eval["sim_targ"].items():
            if not isinstance(stats, dict):
                continue
            plot_sim_targ_curves(
                stats,
                x_eval,
                lambda cols: _eval_hist_columns(cols, x_eval),
                dpath_trial,
                fontsize_axes,
                fontsize_ticks,
                fontsize_legend,
                subplot_border_width,
                fig_width,
                height_fixed,
                height_panel_general,
                dpi,
                hpsm,
                plot_title=f"{title_prefix} ({labels[partition]})",
                output_filename=f"learning_curves/sim_targ_val_{partition}.png",
            )
        for stat, label, cmap in (("energy", "Emb. Energy", _E_CMAP), ("var", "Emb. Variance", _V_CMAP)):
            plot_emb_curves(
                data_eval["emb"],
                stat,
                cmap,
                x_eval,
                dpath_trial,
                fontsize_axes,
                fontsize_ticks,
                fontsize_legend,
                subplot_border_width,
                fig_width,
                height_fixed,
                height_panel_general,
                dpi,
                plot_title=f"{title_prefix} ({label})",
                output_filename=f"learning_curves/emb_{stat}.png",
            )
    for scale_key, prefix, sym, name in (("scale", "dscale", r"\alpha", "scale"),
                                         ("logit_scale", "dlogscale", r"\log \alpha", "logscale")):
        plot_scale_curves(
            data_epoch,
            x_train,
            dpath_trial,
            fontsize_axes,
            fontsize_ticks,
            fontsize_legend,
            subplot_border_width,
            fig_width,
            height_fixed,
            height_panel_general,
            dpi,
            scale_key,
            prefix,
            sym,
            plot_title=title_prefix,
            output_filename=f"learning_curves/{name}.png",
        )
    plot_kl_curves(
        data_epoch,
        x_train,
        dpath_trial,
        fontsize_axes,
        fontsize_ticks,
        fontsize_legend,
        subplot_border_width,
        fig_width,
        height_fixed,
        height_panel_general,
        dpi,
        plot_title=title_prefix,
        output_filename="learning_curves/KL.png",
    )
    plot_sim_grad_entropy_curves(
        data_epoch,
        x_train,
        dpath_trial,
        fontsize_axes,
        fontsize_ticks,
        fontsize_legend,
        subplot_border_width,
        fig_width,
        height_fixed,
        height_panel_general,
        dpi,
        plot_title=title_prefix,
        output_filename="learning_curves/sim_grad_entropy.png",
    )
    for name, panels in (
        # each tracked logit bias (TrialData bias series; empty when untracked: a BCE-family loss with a learnable
        # bias only) -- bias2 is loss2's term's own under separate logit scalars (loss.logits.scalars.shared false). The
        # logit scales have their own figures (plot_scale_curves)
        ("bias", [("bias", r"$b$", dict(color="blue")), ("bias2", r"$b_2$", dict(color="blue"))]),
        # the effective lambda (sim-targ-stats on; loss.unitless over a live loss blend only): loss2's term's share
        # of the unitless blend coefficients, lambda L_1 / (lambda L_1 + (1 - lambda) L_2)
        # (utils.loss.Criterion.term_coeffs) -- where unitless moves the blend off the nominal loss.blend.lambda,
        # batch by batch
        ("unitless_loss_blend", [("lambda_eff", r"$\lambda_{\mathrm{eff}}$", dict(color="tab:olive", linewidth=1.0))]),
    ):
        plot_scalar_curves(
            data_epoch,
            x_train,
            dpath_trial,
            fontsize_axes,
            fontsize_ticks,
            fontsize_legend,
            subplot_border_width,
            fig_width,
            height_fixed,
            height_panel_general,
            dpi,
            panels,
            plot_title=title_prefix,
            output_filename=f"learning_curves/{name}.png",
        )

def plot_score_curves(
    data_eval,
    x_eval,
    bucket_comp_keys,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    regime_key,
    plot_title,
    fpath_plot,
):
    fig = plt.figure(figsize=(fig_width, height_fixed + 5 * height_panel))
    gs = gridspec.GridSpec(5, 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled

    ax0 = fig.add_subplot(gs[0, 0])

    retrieval_specs = (
        ("i2t", "I2T", _COLOR_I2T),
        ("i2i", "I2I", _COLOR_I2I),
        ("t2i", "T2I", _COLOR_T2I),
    )
    comp_scores = data_eval["scores"][regime_key]["comp"]
    comp_map = comp_scores["map"]
    # Global is the series checkpoint selection argmaxes -- heaviest and on top
    ax0.plot(x_eval, comp_map["global"], label="Global", color=_COLOR_COMP, linewidth=_LW_COMP, zorder=4)
    ax0.plot(x_eval, comp_map["id"], label="ID", color=_COLOR_PARTITION, linewidth=_LW_PARTITION)
    ax0.plot(x_eval, comp_map["ood"], label="OOD", color=_COLOR_PARTITION, linestyle="--", linewidth=_LW_PARTITION)
    for metric_name, metric_label, color in retrieval_specs:
        ax0.plot(x_eval, comp_map[metric_name], label=metric_label, color=color, linewidth=_LW_MODALITY)
    _mark_best(ax0, x_eval, comp_map["global"], fontsize_legend)
    ax0.set_ylabel("mAP Composite", fontsize=fontsize_axes)
    ax0.set_ylim(0, 1)
    legend_handles[ax0] = ax0.get_legend_handles_labels()[0]
    ax0.grid(True)
    ax0.tick_params(labelbottom=False, labelsize=fontsize_ticks)

    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    for partition, partition_label, linestyle in (("id", "ID", "-"), ("ood", "OOD", "--")):
        partition_map = data_eval["scores"][regime_key][partition]["map"]
        for metric_name, metric_label, color in retrieval_specs:
            ax1.plot(
                x_eval,
                partition_map[metric_name],
                label=f"{partition_label} {metric_label}",
                color=color,
                linestyle=linestyle,
                linewidth=_LW_MODALITY,
            )

    ax1.set_ylabel("mAP Primitive", fontsize=fontsize_axes)
    ax1.set_ylim(0, 1)
    legend_handles[ax1] = ax1.get_legend_handles_labels()[0]
    ax1.grid(True)
    ax1.tick_params(labelbottom=False, labelsize=fontsize_ticks)

    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    id_mode_scores = data_eval["scores"][regime_key]["id"]
    comp_nshot = id_mode_scores["map"].get("n-shot", {})
    if bucket_comp_keys:
        for key in reversed(bucket_comp_keys):
            maybe_plot(ax2, x_eval, comp_nshot, key, key)
        if comp_nshot:
            legend_handles[ax2] = ax2.get_legend_handles_labels()[0]
    ax2.set_ylabel("n-shot mAP (ID)", fontsize=fontsize_axes)
    ax2.set_ylim(0, 1)
    ax2.grid(True)
    ax2.tick_params(labelbottom=False, labelsize=fontsize_ticks)

    ax3 = fig.add_subplot(gs[3, 0], sharex=ax0)
    for partition, partition_label, linestyle in (("id", "ID", "-"), ("ood", "OOD", "--")):
        ax3.plot(
            x_eval,
            data_eval["scores"][regime_key][partition]["acc"]["i2t"],
            label=partition_label,
            color=_COLOR_I2T,  # this panel is all-I2T, so it keeps that modality's hue
            linestyle=linestyle,
            linewidth=_LW_MODALITY,
        )
    comp_acc = comp_scores["acc"]["i2t"]
    ax3.plot(x_eval, comp_acc, label="Comp", color=_COLOR_COMP, linewidth=_LW_COMP, zorder=4)
    _mark_best(ax3, x_eval, comp_acc, fontsize_legend)
    ax3.set_ylabel("I2T Acc.", fontsize=fontsize_axes)
    ax3.set_ylim(0, 1)
    legend_handles[ax3] = ax3.get_legend_handles_labels()[0]
    ax3.grid(True)
    ax3.tick_params(labelbottom=False, labelsize=fontsize_ticks)

    ax4 = fig.add_subplot(gs[4, 0], sharex=ax0)
    comp_nshot_acc = id_mode_scores["acc"].get("n-shot", {})
    if bucket_comp_keys:
        for key in reversed(bucket_comp_keys):
            maybe_plot(ax4, x_eval, comp_nshot_acc, key, key)
        if comp_nshot_acc:
            legend_handles[ax4] = ax4.get_legend_handles_labels()[0]
    ax4.set_ylabel("n-shot Acc.\n(ID I2T)", fontsize=fontsize_axes)
    ax4.set_ylim(0, 1)
    ax4.set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    ax4.grid(True)
    ax4.tick_params(labelsize=fontsize_ticks)

    _finish_curves(fig, [ax0, ax1, ax2, ax3, ax4], [], legend_handles, plot_title, fpath_plot, fontsize_legend, subplot_border_width, dpi)

def plot_optim_curves(
    data_epoch,
    data_eval,
    x_train,
    x_eval,
    dpath_trial,
    has_eval,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    plot_title,
    output_filename,
):
    # the optimizer's own view of the run, batch by batch: the loss (the evals' raw val losses overlaid), the
    # variance and decorrelation penalties it carries (loss.vicreg), the whole-model gradient it was handed, the step it
    # took and the step size. A reporting.batch-diagnostics component that was off never recorded its series, and its
    # panel is omitted outright: model grad norm, ||delta theta|| -- as is a penalty's while the penalty is off
    has_var_penalty = len(data_epoch["var_penalty"]) == len(x_train)
    has_decorr_penalty = len(data_epoch["decorr_penalty"]) == len(x_train)
    has_grad_norm = len(data_epoch["grad_norm_model"]) == len(x_train)
    has_delta_norm = len(data_epoch["delta_norm_model"]) == len(x_train)

    # every panel is the loss panel's height, one grid row each: the loss and LR panels, which are
    # always drawn, plus the optional ones between them
    n_panels = 2 + has_var_penalty + has_decorr_penalty + has_grad_norm + has_delta_norm
    fig = plt.figure(figsize=(fig_width, height_fixed + n_panels * height_panel))
    gs = gridspec.GridSpec(n_panels, 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled

    ax0 = fig.add_subplot(gs[0, 0])
    if len(data_epoch["loss_train"]) == len(x_train):
        ax0.plot(x_train, data_epoch["loss_train"], label="Train", color="tab:orange", zorder=3)
    if len(data_epoch["loss_raw_train"]) == len(x_train):
        ax0.plot(x_train, data_epoch["loss_raw_train"], label="Train (Raw)", color="tab:blue")
    if has_eval:
        for partition, partition_label, loss_color in (("id", "ID", "tab:green"), ("ood", "OOD", "tab:red")):
            ax0.plot(x_eval, data_eval["loss_raw"][partition], label=f"{partition_label} Val", color=loss_color)
    ax0.set_ylabel(r"$\mathcal{L}$", fontsize=fontsize_axes + 4)
    ax0.set_yscale("log")
    ax0.minorticks_on()
    ax0.grid(which="minor", axis="y")
    legend_handles[ax0] = ax0.get_legend_handles_labels()[0]
    ax0.grid(True)
    ax0.tick_params(labelbottom=False, labelsize=fontsize_ticks)

    axes = [ax0]

    if has_var_penalty:
        # the variance penalty as observed, unweighted (utils.loss.variance_penalty: no lambda, no batch size), a
        # line per modality -- which tower is short of its threshold -- in Okabe-Ito blue / vermillion.
        # A hinge: exactly zero once every dimension clears its threshold, where a log axis has no place to draw
        # it -- so this panel is linear from zero, the penalty's floor, like the decorrelation one below
        ax0b = fig.add_subplot(gs[len(axes), 0], sharex=ax0)
        vals = np.asarray(data_epoch["var_penalty"])  # [batch, (image, text)]
        for idx_val, (val_label, color) in enumerate((("Image", "#0072B2"), ("Text", "#D55E00"))):
            ax0b.plot(x_train, vals[:, idx_val], label=val_label, color=color, linewidth=1.0)
        ax0b.set_ylim(bottom=0.0)
        ax0b.set_ylabel("Var. Penalty", fontsize=fontsize_axes)
        legend_handles[ax0b] = ax0b.get_legend_handles_labels()[0]
        ax0b.grid(True)
        ax0b.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax0b)

    if has_decorr_penalty:
        # the decorrelation penalty as observed, unweighted (utils.loss.decorr_penalty: no lambda_decorr, no batch
        # size), a line per modality in the variance panel's colours -- over the dashed isotropic reference,
        # (D - 1) / B: the off-diagonal covariance a finite batch of uniformly spread embeddings shows, which is
        # what an observed value reads against. Linear from zero, the penalty's floor
        ax0c = fig.add_subplot(gs[len(axes), 0], sharex=ax0)
        vals = np.asarray(data_epoch["decorr_penalty"])  # [batch, (image, text, isotropic reference)]
        for idx_val, (val_label, color) in enumerate((("Image", "#0072B2"), ("Text", "#D55E00"))):
            ax0c.plot(x_train, vals[:, idx_val], label=val_label, color=color, linewidth=1.0)
        ax0c.plot(x_train, vals[:, 2], label="Isotropic", color="black", linewidth=1.0, linestyle="--")
        ax0c.set_ylim(bottom=0.0)
        ax0c.set_ylabel("Decorr. Penalty", fontsize=fontsize_axes)
        legend_handles[ax0c] = ax0c.get_legend_handles_labels()[0]
        ax0c.grid(True)
        ax0c.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax0c)

    if has_grad_norm:
        ax6 = fig.add_subplot(gs[len(axes), 0], sharex=ax0)
        ax6.plot(x_train, data_epoch["grad_norm_model"], color="tab:orange")
        ax6.set_ylabel(r"$\|\nabla_{\theta}\mathcal{L}\|$", fontsize=fontsize_axes + 4)
        ax6.set_yscale("log")
        ax6.minorticks_on()
        ax6.grid(which="minor", axis="y")
        ax6.grid(True)
        ax6.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax6)

    if has_delta_norm:
        # the step the optimizer actually took, directly under the gradient that produced it: Adam
        # rescales per parameter, so the two need not track each other
        ax6b = fig.add_subplot(gs[len(axes), 0], sharex=ax0)
        ax6b.plot(x_train, data_epoch["delta_norm_model"], color="tab:brown")
        ax6b.set_ylabel(r"$\|\Delta\theta\|$", fontsize=fontsize_axes + 4)
        ax6b.set_yscale("log")
        ax6b.minorticks_on()
        ax6b.grid(which="minor", axis="y")
        ax6b.grid(True)
        ax6b.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax6b)

    ax10 = fig.add_subplot(gs[len(axes), 0], sharex=ax0)
    if len(data_epoch["lr"]) == len(x_train):
        ax10.plot(x_train, data_epoch["lr"], color="red")
    ax10.set_ylabel("η", fontsize=fontsize_axes + 6)
    ax10.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax10.yaxis.set_offset_position("right")
    ax10.yaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    ax10.yaxis.get_offset_text().set_visible(False)
    ax10.set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    ax10.grid(True)
    ax10.tick_params(labelsize=fontsize_ticks)
    axes.append(ax10)

    _finish_curves(fig, axes, [], legend_handles, plot_title, dpath_trial / output_filename, fontsize_legend, subplot_border_width, dpi)

def plot_sim_targ_curves(
    data,
    x,
    hist_columns,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    hpsm,
    plot_title,
    output_filename,
):
    # the similarity / target diagnostics of one series of batches -- the train batches (sim_targ_train.png: `data`
    # the TrialData epoch series, `x` the batches' epochs) or the evals' loss chunks (sim_targ_val_<partition>.png:
    # `data` a partition's chunk-averaged eval stats, EvaluationPipeline.loss_metrics', `x` the evals' epochs) --
    # top to bottom: the sim-grad sums, the mean hard-pair margin strips, then S Stats over the S Hist. strip
    # filling its point stats in, P Hist. (a BCE-family loss) and Q Hist. `hist_columns` turns a series of
    # per-point histograms into a strip's (columns, x edges) (_train_hist_columns / _eval_hist_columns). A series
    # the source doesn't hold at every point -- a reporting.batch-diagnostics component that was off, a BCE-only
    # stat under InfoNCE -- gets no panel, and a source holding none of them gets no figure.
    def recorded(key):
        return key in data and len(data[key]) == len(x)

    has_grad_sum_sim = recorded("grad_sum_sim")
    has_sim_stats = recorded("sim_min")
    # the S Hist. strip, the similarities' per-batch distribution over [-1, 1], directly under the S Stats
    # panel whose point stats it fills in, in that panel's teal
    sim_panels = [("sim_hist", "S Hist.")] if recorded("sim_hist") else []
    # the Q Hist. strip, the blended targets' per-batch distribution over [0, 1] -- for every target, a lone
    # sp / mp one included (a 0/1 indicator: its two end bins, the strip reading the batch's positive share)
    targ_panels = [("targ_hist", "Q Hist.")] if recorded("targ_hist") else []
    # the P Hist. strip (sigmoid(logits), the predicted pair probabilities) sits between S Hist. and Q Hist., on
    # Q's [0, 1] axis so predictions and targets read against each other. Recorded only for a BCE-family loss,
    # so under InfoNCE there is no series and no panel.
    p_panels = [("p_hist", "P Hist.")] if recorded("p_hist") else []
    # the mean hard-pair similarity margin strips (sim-targ-stats on) sit directly above the S panels,
    # each drawing one line per reporting.learning-curves.hpsm.kappas value: with
    # hpsm.multimodal the I2T and T2I directions and then their mean, else the mean alone
    hpsm_kappas = hpsm["kappas"]
    margin_dirs = [("_i2t", "I2T "), ("_t2i", "T2I ")] if hpsm["multimodal"] else []
    margin_panels = [
        (f"sim_margin{suffix}", rf"{prefix}$\overline{{\Delta S}}_{{\kappa}}$")
        for suffix, prefix in (*margin_dirs, ("", ""))
        if recorded(f"sim_margin{suffix}")
    ]

    # every panel the same height, one grid row each
    n_panels = (
        has_grad_sum_sim + has_sim_stats + len(sim_panels) + len(p_panels) + len(targ_panels) + len(margin_panels)
    )
    if n_panels == 0:
        return
    fig = plt.figure(figsize=(fig_width, height_fixed + n_panels * height_panel))
    gs = gridspec.GridSpec(n_panels, 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled
    axes = []
    axes_hist = []  # the heatmap strips, which keep the colormap's own background

    if has_grad_sum_sim:
        ax7 = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        ax7.plot(x, data["grad_sum_sim"], color="tab:orange", linewidth=1.0)
        ax7.axhline(0.0, color="gray", linewidth=0.5)
        ax7.set_ylabel(r"$\sum \nabla_S \mathcal{L}$", fontsize=fontsize_axes - 1)
        ax7.grid(True)
        ax7.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax7)

    for key, label in margin_panels:
        # mean hard-pair similarity margin (hard_pair_similarity_margin): per row, the hardness-weighted
        # mean sim of the positives minus that of the negatives, averaged over rows; kappa 0 is the plain
        # mean-separation margin, larger kappas weight each side toward its hard pairs
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        margins = np.array(data[key])  # [point, kappa]
        colors = plt.cm.viridis(np.linspace(0.0, 0.75, len(hpsm_kappas)))
        for idx_kappa in reversed(range(len(hpsm_kappas))):  # drawn last-to-first, so a smaller kappa sits on top
            ax.plot(x, margins[:, idx_kappa], color=colors[idx_kappa], linewidth=1.0, label=rf"$\kappa = {_kappa_label(hpsm_kappas[idx_kappa])}$")
        ax.axhline(0.0, color="gray", linewidth=0.5)
        ax.set_ylabel(label, fontsize=fontsize_axes + 4)
        legend_handles[ax] = ax.get_legend_handles_labels()[0][::-1]  # legend in config order
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

    # the S Stats panel: min/max solid,
    # mean dashed; teal/rose is a dark, mutually contrasting pair that also stays
    # clear of the orange gradient panels above and the purple scale panels below.

    def add_stat_panel(stat_prefix, stat_ylabel, stat_ylim, stat_color):
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        legend_styles = [
            Line2D([0], [0], color=stat_color, lw=1.0, linestyle=stat_linestyle, label=stat_label)
            for stat_linestyle, stat_label in (("-", "Min/Max"), ("--", "Mean"))
        ]
        for stat_name, stat_linestyle in (("min", "-"), ("max", "-"), ("mean", "--")):
            stat_key = f"{stat_prefix}_{stat_name}"
            if recorded(stat_key):
                ax.plot(x, data[stat_key], color=stat_color, linestyle=stat_linestyle, linewidth=1.0)
        ax.set_ylabel(stat_ylabel, fontsize=fontsize_axes)
        ax.set_ylim(*stat_ylim)
        legend_handles[ax] = legend_styles
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

    def add_hist_panel(hist_key, ylabel, ylim, cmap):
        """The per-point distribution histograms as a density heatmap strip, their bins spanning `ylim`."""
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        axes_hist.append(ax)
        grid, x_edges = hist_columns(data[hist_key])
        ax.pcolormesh(x_edges, np.linspace(*ylim, grid.shape[1] + 1), grid.T,
                      cmap=cmap, norm=_HIST_NORM, shading="flat")
        ax.set_ylabel(ylabel, fontsize=fontsize_axes)
        ax.set_ylim(*ylim)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

    if has_sim_stats:
        add_stat_panel("sim", "S Stats", (-1.0, 1.0), "#008080")
    for hist_key, label in sim_panels:
        add_hist_panel(hist_key, label, (-1.0, 1.0), _S_CMAP)
    for hist_key, label in p_panels:
        add_hist_panel(hist_key, label, (0.0, 1.0), _P_CMAP)
    for hist_key, label in targ_panels:
        add_hist_panel(hist_key, label, (0.0, 1.0), _Q_CMAP)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    _finish_curves(fig, axes, axes_hist, legend_handles, plot_title, dpath_trial / output_filename, fontsize_legend, subplot_border_width, dpi)

def plot_emb_curves(
    emb,
    stat,
    cmap,
    x_eval,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    plot_title,
    output_filename,
):
    # one per-dim statistic of the evals' embeddings (`emb` the evals' series, EvaluationPipeline.loss_metrics',
    # `x_eval` their epochs; `stat` energy for emb_energy.png, var for emb_var.png), nine heatmap strips of one column
    # per eval (_eval_hist_columns), a block of three apiece for the ID, the OOD and the combined (both partitions'
    # embeddings pooled) eval sets: the image embeddings, over their paired text embeddings (one text per image, a
    # class weighing in by its image count), over the class text embeddings (one per class). A column runs the
    # embedding's dims bottom to top in reporting.learning-curves.hist-bins.emb equal groups, each bin its group's
    # mean per-dim energy (element squared, averaged over the embeddings) or variance (over them) -- drawn as the
    # group's total, on the S / P / Q strips' ramp (_HIST_NORM) against the unit-norm embedding's energy, 1: a
    # group's energy is its share of that -- white where it holds none, full color where it holds it all, a flat
    # spectrum an even 1 / bins throughout -- and its variance the part of that share the embeddings differ by, the
    # rest being their mean's (per dim, energy = variance + mean^2), so a variance column totals 1 less the mean
    # embedding's energy. The one scale in every strip, trial and both figures, so they all read against each other.
    dim = emb["dim"][0]
    strips = [
        (partition, modality, f"{partition_label}\n{modality_label}")
        for partition, partition_label in (("id", "ID"), ("ood", "OOD"), ("comb", "Combined"))
        for modality, modality_label in (("img", "Image"), ("txt", "Text\nper image"), ("txt_class", "Text\nper class"))
    ]
    fig = plt.figure(figsize=(fig_width, height_fixed + len(strips) * height_panel))
    gs = gridspec.GridSpec(len(strips), 1, hspace=0)
    axes = []

    for partition, modality, label in strips:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        grid, x_edges = _eval_hist_columns(emb[partition][modality][stat], x_eval)
        n_bins = grid.shape[1]
        ax.pcolormesh(x_edges, np.linspace(0, dim, n_bins + 1), grid.T * (dim / n_bins),
                      cmap=cmap, norm=_HIST_NORM, shading="flat")
        ax.set_ylabel(label, fontsize=fontsize_axes)
        ax.set_ylim(0, dim)
        ax.set_yticks([0, dim // 2, dim])
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    # each eval set's three strips are ruled off as a block
    _finish_curves(fig, axes, axes, {}, plot_title, dpath_trial / output_filename, fontsize_legend, subplot_border_width, dpi,
                   axes_blocks=[axes[i:i + 3] for i in range(0, len(axes), 3)])

def plot_scalar_curves(
    data_epoch,
    x_train,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    panels,
    plot_title,
    output_filename,
):
    # a figure of per-batch scalar series, one line panel apiece: `panels` its (series, caption, line style),
    # top to bottom, each drawn only where recorded. A trial recording none of them gets no figure.
    panels = [panel for panel in panels if len(data_epoch[panel[0]]) == len(x_train)]
    if not panels:
        return

    fig = plt.figure(figsize=(fig_width, height_fixed + len(panels) * height_panel))
    gs = gridspec.GridSpec(len(panels), 1, hspace=0)
    axes = []

    for key, label, style in panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        ax.plot(x_train, data_epoch[key], **style)
        ax.set_ylabel(label, fontsize=fontsize_axes + 4)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    _finish_curves(fig, axes, [], {}, plot_title, dpath_trial / output_filename, fontsize_legend, subplot_border_width, dpi)

def _resid_unvalidated(data_epoch):
    """Per batch, whether any of its rows' residual family came off the plain p* - y subtraction
    (resid_paths' third fraction): numerically unvalidated, whatever the values read (_RESID_UNVALIDATED)."""
    return np.asarray(data_epoch["resid_paths"], dtype=float)[:, 2] > 0


def _mark_unvalidated(ax, x_train, mask):
    """Hatch a panel's `mask` batches as unvalidated (_RESID_UNVALIDATED), one span per contiguous run, each
    carried half an example either way so a lone batch still shows. Only the first span is labelled, the
    rest riding along out of the legend."""
    x = np.asarray(x_train, dtype=float)
    half = 0.5 * (x[-1] - x[0]) / max(1, len(x) - 1)
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax.axvspan(x[s] - half, x[e] + half, label="unvalidated" if i == 0 else "_nolegend_", **_RESID_UNVALIDATED)


def plot_scale_curves(
    data_epoch,
    x_train,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    scale_key,
    prefix,
    sym,
    plot_title,
    output_filename,
):
    # one figure per parameterization of the logit scale (`scale_key` / `prefix` its series, `sym` its
    # symbol): scale / dscale*, the alpha the logits carry (pinned at 100 while logits.scalars.scale.clamp
    # holds), and logit_scale / dlogscale*, the log alpha parameter the model learns, as the model
    # holds it. A trial recording none of a figure's series gets no figure.
    # On top, each scale gets a panel -- the "2" series is loss2's term's own under separate logit scalars
    # (loss.logits.scalars.shared false), empty otherwise. A frozen scale (loss.logits.scalars.scale.freeze) keeps its panel:
    # a flat line, but the alpha the bound lines on it and the gradient decomposition below read against.
    # Its caption says so -- frozen is read off the parameter's .grad series, recorded for a learnable scale
    # only (TrainPipeline._tracked_logit_scalars)
    scale_panels = [
        (f"{scale_key}{suffix}", rf"${sym}{sub}$"
         + ("" if len(data_epoch[f"logit_scale{suffix}_grad"]) == len(x_train) else "\n(frozen)"))
        for suffix, sub in (("", ""), ("2", "_2"))
        if len(data_epoch[f"{scale_key}{suffix}"]) == len(x_train)
    ]
    req_key = {"scale": "scale_req", "logit_scale": "log_scale_req"}[scale_key]  # the bounds in this figure's units
    # under each scale panel, the gradient the scale actually received. On the LOGSCALE figure -- log alpha being
    # the parameter the model learns -- the parameter's own signed .grad, as the optimizer consumed it
    # (TrainPipeline._logit_scalar_values: read after the backward, before the step); on the scale figure that
    # same .grad carried into alpha's units, (1 / alpha) * .grad (alpha = exp(log alpha), so dL/dlogscale =
    # alpha * dL/dscale) -- zero like the .grad it is derived from wherever logits.scalars.scale.clamp holds, the dscale
    # panels below still carrying the pressure on the effective scale. A frozen scale has no .grad series and
    # draws flat zero on both figures: the parameter received nothing.
    # It is the measurement; the dscale / dlogscale panels further down are an analytical
    # decomposition off the blended target distribution, which carries neither a term's blend coefficient nor
    # loss.unitless' 1 / L and so need not agree with it. Each scale panel also draws
    # loss.xnce.block-res' correction where recorded (dlogscale_correction, dlogscale_correction2 for
    # logit_scale2: the delta it made, so the gradient without it is the black line minus the orange one), in
    # the figure's units alike
    # The caption says actual because the first dscale panel below is captioned with the same nabla: that
    # one is the analytical full term, this one what the parameter got
    grad_panels = {
        f"{scale_key}{suffix}": (f"logit_scale{suffix}_grad", rf"$\nabla_{{{sym}{sub}}} \mathcal{{L}}$" + "\n(actual)")
        for suffix, sub in (("", ""), ("2", "_2"))
        if len(data_epoch[f"{scale_key}{suffix}"]) == len(x_train)
    }
    # below, the InfoNCE logit-scale gradient decomposition (sim-targ-stats on; an InfoNCE loss only,
    # since only it records the series), twenty-five panels: the per-pair dL/dscale terms summed, summed in
    # magnitude (A) with the coherence ratio |sum| / A, then summed in magnitude per anchor row (C =
    # sum_i |sum_j .|, each direction over its own anchors) with its ratio |sum| / C, each for the full
    # gradient, its structural / residual parts and the residual's own structural / irreducible split
    # (utils.loss.infonce_batch_stats), every panel drawing the all /
    # positive-mass / negative-mass attributions -- bar the logscale figure's ten ratio panels, which
    # repeat the scale figure's and are left blank. dlogscale* is flat zero wherever logits.scalars.scale.clamp
    # holds the parameter above its cap -- its sums zero and its ratios NaN, there being no pressure on the
    # parameter to cancel -- dscale* still carrying the pressure on the effective scale.
    # The three residual comps carry the provenance mark (_RESID_UNVALIDATED) on all five of their aggs:
    # hatched over every batch with rows off the unvalidated subtraction.

    def dscale_label(agg, comp):
        sup = _COMP_SUPERSCRIPTS[comp]
        nabla = rf"\nabla_{{{sym}}}{sup} \mathcal{{L}}"
        if agg == "sum":
            # the full term shares the measured (actual) panel's symbol, so it says what it is: the analytical term
            # off the blended target distribution (no blend coefficient, no loss.unitless 1 / L), not the
            # gradient the parameter received
            return rf"${nabla}$" + ("\n(analytic)" if comp == "full" else "")
        mag = rf"\text{{{'A' if agg in ('sum_abs', 'ratio') else 'C'}}}_{{{sym}}}{sup}"
        # a ratio is captioned as the quotient it is, over the magnitude panel's own symbol
        return rf"$\frac{{|{nabla}|}}{{{mag}}}$" if agg in _DSCALE_RATIO_AGGS else rf"${mag}$"

    dscale_panels = [
        (f"{prefix}_{agg}_{comp}", dscale_label(agg, comp), agg, comp)
        for agg in _DSCALE_AGGS
        for comp in ("full", "struct", "res", "ures", "ires")
        if len(data_epoch[f"{prefix}_{agg}_{comp}"]) == len(x_train)
    ]
    # the residual terms' mark, on all five of a term's aggs -- where the magnitudes are unvalidated, so are the
    # signed sum and the coherence ratios taken over them
    unvalidated = _resid_unvalidated(data_epoch) if len(data_epoch["resid_paths"]) == len(x_train) else None
    # loss.xnce.block-res' coverage, one panel per loss term beside the correction the scale panels draw:
    # the anchor-row fractions the correction was applied to / found feasible / skipped, so a zero correction
    # reads as no residual or as an intervention that did not happen (utils.loss.infonce_train_resid)
    coverage_panels = (list(range(len(data_epoch["block_coverage"][0])))
                       if data_epoch["block_coverage"] and len(data_epoch["block_coverage"]) == len(x_train) else [])
    n_panels = len(scale_panels) + len(grad_panels) + len(coverage_panels) + len(dscale_panels)
    if n_panels == 0:
        return

    fig = plt.figure(figsize=(fig_width, height_fixed + n_panels * height_panel))
    gs = gridspec.GridSpec(n_panels, 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled
    axes = []

    for key, label in scale_panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        # zorder: the bound lines below sit exactly on this one wherever the target mapping is a softmax
        # pinned to the scale (utils.loss.InfoNCECriterion._tsm -- the target is then always exactly
        # reachable at the current scale), and the panel is about the scale
        ax.plot(x_train, data_epoch[key], color="tab:purple", label=rf"${sym}$", zorder=3)
        if key == scale_key and len(data_epoch[f"{req_key}_max"]) == len(x_train):
            # per batch, the row-wise target-implied scale bound (utils.loss.infonce_batch_stats'
            # scale_req; an InfoNCE loss only, so a BCE-family loss's panel gets no lines), read
            # against the scale this figure plots -- scale_req on the scale panel (the series sits at
            # 100 while logits.scalars.scale.clamp holds), log(scale_req) on the logscale one, each reduced
            # over rows in its own units: for row i, the smallest alpha whose logit range alpha * S
            # over S in [-1, 1] spans the blended
            # target distribution Y_i as optimal logits log(Y_i) (up to a constant), 0.5 * log(max_j Y_ij
            # / min_j Y_ij). Softmax feasibility is row-wise, so the batch's requirement is the max over
            # rows (solid), drawn with the min (solid) and the mean (dashed). A row holding a zero sits
            # at infinity and leaves a gap in the lines it reaches (the max and the mean): a stray one
            # under graded targets on the bm kernel (a pair meeting at the root -- for tax, a top-rank split), every
            # row under sp/mp targets with the linear tsm, which then draws nothing
            # the legend names only the stats the panel actually draws (_req_labels: the mean and the max
            # go non-finite wherever a stray zero row reaches them, all three under hard binary targets,
            # whose every row holds a zero). With none of the trio drawn the panel keeps no legend at all,
            # as a trial not recording the series does.
            vals_req = {stat: np.asarray(data_epoch[f"{req_key}_{stat}"], dtype=float)
                        for stat in ("min", "mean", "max")}
            labels_req = _req_labels(vals_req, sym)
            for stat, linestyle in (("min", "-"), ("mean", "--"), ("max", "-")):
                ax.plot(x_train, vals_req[stat], color="red", linestyle=linestyle, linewidth=1.0,
                        label=labels_req.get(stat))
            if labels_req:
                legend_handles[ax] = ax.get_legend_handles_labels()[0]
        _pin_flat_yaxis(ax)  # a frozen scale with no bound beside it: one tick, at its value
        ax.set_ylabel(label, fontsize=fontsize_axes + 4)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

        key_grad, label_grad = grad_panels[key]
        # the recorded series are log alpha's; the scale figure's panel (whose `key` series is alpha itself)
        # carries them into its own units
        unit = 1.0 / np.asarray(data_epoch[key], dtype=float) if scale_key == "scale" else 1.0
        grad = data_epoch[key_grad] if len(data_epoch[key_grad]) == len(x_train) else np.zeros(len(x_train))  # frozen
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0])
        ax.axhline(0.0, color="grey", linewidth=0.8, zorder=1)  # a signed series: which way it pushes
        ax.plot(x_train, unit * np.asarray(grad, dtype=float), color="black", linewidth=1.0, label="actual", zorder=3)
        key_corr = f"dlogscale_correction{key[len(scale_key):]}"  # the primary parameter's, or logit_scale2's
        if len(data_epoch[key_corr]) == len(x_train):
            ax.plot(x_train, unit * np.asarray(data_epoch[key_corr], dtype=float), color="#E69F00",
                    linewidth=1.0, label="correction", zorder=2)
            legend_handles[ax] = ax.get_legend_handles_labels()[0]
        _pin_flat_yaxis(ax)  # a frozen scale's flat zero: one tick, at 0
        ax.set_ylabel(label_grad, fontsize=fontsize_axes + 4)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

    for k in coverage_panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        cov = np.asarray([batch[k] for batch in data_epoch["block_coverage"]], dtype=float)  # [batch, (applied, feasible, skipped)]
        for idx, (attr_label, color) in enumerate((("applied", "#009E73"), ("feasible", "#0072B2"), ("skipped", "#D55E00"))):
            ax.plot(x_train, cov[:, idx], color=color, linewidth=1.0, label=attr_label, zorder=3 - idx)
        legend_handles[ax] = ax.get_legend_handles_labels()[0]
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("blocking\ncoverage" + (f"\n(term {k + 1})" if len(coverage_panels) > 1 else ""), fontsize=fontsize_axes + 4)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)

    for key, label, agg, comp in dscale_panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        # the logscale figure's ratio panels repeat the scale figure's exactly -- alpha cancels in the
        # ratios |sum| / A and |sum| / C -- so they are drawn blank: the panel and its caption hold the row, so
        # the two figures stay aligned panel for panel, with the redundant curves, grid, y ticks and
        # legend all left off
        if prefix == "dlogscale" and agg in _DSCALE_RATIO_AGGS:
            ax.set_yticks([])
        else:
            vals = np.array(data_epoch[key])  # [batch, (all, pos, neg)]
            for idx_attr, (attr_label, color) in enumerate(_DSCALE_ATTRIBUTIONS):
                ax.plot(x_train, vals[:, idx_attr], color=color, linewidth=1.0, label=attr_label)
            if agg in _DSCALE_RATIO_AGGS:
                # a cancellation ratio, in [0, 1] -- with both ends readings in their own right (1: perfectly
                # coherent, as a hard target's UR / IR terms are throughout; 0: total cancellation), so the
                # limits are padded past them: at exactly (0, 1) such a curve lies under the panel's border,
                # which is drawn over it, and the panel reads as empty. Display padding only, the ticks
                # staying on the ratio's own range
                ax.set_ylim(-0.05, 1.05)
                ax.set_yticks([0.0, 0.5, 1.0])
            else:
                ax.axhline(0.0, color="gray", linewidth=0.5)
            if comp in _DSCALE_RES_COMPS and unvalidated is not None:
                _mark_unvalidated(ax, x_train, unvalidated)
            legend_handles[ax] = ax.get_legend_handles_labels()[0]
            ax.grid(True)
        ax.set_ylabel(label, fontsize=fontsize_axes)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    # the dscale panels come agg-major, so each agg's five comps are a consecutive block: the gradient
    # sums, their per-pair magnitudes and coherence ratios, their per-anchor magnitudes and coherence
    # ratios. Each block is ruled off top and bottom in a
    # double-width line (_finish_curves' axes_blocks) -- the five read as one quantity apiece across the
    # five decompositions, which the shared y scale of a block does not say on its own. The logscale
    # figure's blank ratio blocks are ruled like the others, the two figures staying aligned block for block.
    axes_dscale = axes[len(scale_panels) + len(grad_panels) + len(coverage_panels):]  # in dscale_panels order
    axes_blocks = [
        [ax for ax, panel in zip(axes_dscale, dscale_panels) if panel[2] == agg]
        for agg in _DSCALE_AGGS
    ]
    _finish_curves(fig, axes, [], legend_handles, plot_title, dpath_trial / output_filename, fontsize_legend,
                   subplot_border_width, dpi, axes_blocks=[group for group in axes_blocks if group])

def plot_kl_curves(
    data_epoch,
    x_train,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    plot_title,
    output_filename,
):
    # the InfoNCE KL decomposition (sim-targ-stats on; an InfoNCE loss only, since only it records the
    # series -- any other trial gets no figure), five panels (utils.loss.infonce_kl_terms, both anchor
    # directions averaged, batch-meaned): D_KL(y || p) -- the raw loss less the targets' entropy -- then
    # its three parts, the structural E_U = D_KL(p* || p) (what the model could still remove at this
    # alpha), the irreducible E_IR = D_KL(y || p*) (the target outside the reachable set) and the cross
    # term E_UR, with the two representational parts also drawn summed as E_R = E_UR + E_IR. All are >= 0
    # (E_UR because p is itself reachable; bf16 logit rounding can dip it a hair below), so each panel
    # draws a zero reference line and autoscales -- the line hugs the bottom while the series stays
    # positive, and any dip below it shows.
    # The three representational panels are the residual family's (E_IR differences -H(y) against a
    # cross-entropy equal to it to within exp(-2 alpha), E_UR reads p* - y), so they carry the unvalidated
    # mark (_RESID_UNVALIDATED) over every batch with rows off the plain subtraction.
    kl_panels = [
        (vals, label, resid)
        for vals, label, resid in (
            (data_epoch["kl"], r"$D_{\mathrm{KL}}(\text{y}\|\text{p})$", False),
            (data_epoch["kl_u"], r"$\mathcal{E}^{\text{U}}$", False),
            (np.array(data_epoch["kl_ur"]) + np.array(data_epoch["kl_ir"]), r"$\mathcal{E}^{\text{R}}$", True),
            (data_epoch["kl_ur"], r"$\mathcal{E}^{\text{UR}}$", True),
            (data_epoch["kl_ir"], r"$\mathcal{E}^{\text{IR}}$", True),
        )
        if len(vals) == len(x_train)
    ]
    if not kl_panels:
        return
    unvalidated = _resid_unvalidated(data_epoch) if len(data_epoch["resid_paths"]) == len(x_train) else None

    fig = plt.figure(figsize=(fig_width, height_fixed + len(kl_panels) * height_panel))
    gs = gridspec.GridSpec(len(kl_panels), 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled
    axes = []

    for vals, label, resid in kl_panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        ax.plot(x_train, vals, color="darkmagenta", linewidth=1.0)
        ax.axhline(0.0, color="gray", linewidth=0.5)
        if resid and unvalidated is not None and unvalidated.any():
            _mark_unvalidated(ax, x_train, unvalidated)
            legend_handles[ax] = ax.get_legend_handles_labels()[0]
        ax.set_ylabel(label, fontsize=fontsize_axes)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    _finish_curves(fig, axes, [], legend_handles, plot_title, dpath_trial / output_filename, fontsize_legend, subplot_border_width, dpi)

def plot_sim_grad_entropy_curves(
    data_epoch,
    x_train,
    dpath_trial,
    fontsize_axes,
    fontsize_ticks,
    fontsize_legend,
    subplot_border_width,
    fig_width,
    height_fixed,
    height_panel,
    dpi,
    plot_title,
    output_filename,
):
    # the concentration of the InfoNCE similarity-level gradient's magnitude (sim-targ-stats on; an InfoNCE loss
    # only, since only it records the series -- any other trial gets no figure), twelve panels
    # (utils.loss.infonce_sim_grad_entropies): the normalized Shannon entropy of |dL/dS| over the batch's pairs,
    # then per anchor row and averaged over both directions' active anchors (those with any gradient mass), then
    # under both the active fraction -- how many anchors that mean was taken over (a residual's feasible rows sit
    # at exactly zero and drop out), so a diffuse reading over every anchor is told from one over the few that
    # push -- each opening on the (actual) reading, the same statistic off the gradient the towers actually
    # received (the retained sims' .grad, utils.loss.sim_grad_entropies_actual: every weight the loss carries,
    # recorded under sim-grad-sums), then the analytic full gradient (the unweighted loss_raw gradient off the
    # blended target distribution) and its structural / residual parts (the scale figures' dscale split, short of
    # the residual's own, which is the scale gradient's alone). The actual anchor entropy reads the folded
    # gradient's rows and columns, the analytic ones each anchor's own CE term before the fold (see
    # sim_grad_entropies_actual). Complementary to the dscale panels' coherence ratios: they read the directional
    # cancellation of the pressure on the scale, these where the signal the towers receive sits -- 1: spread
    # uniformly over the pairs (a row's candidates), 0: concentrated on few. One line per panel (no positive /
    # negative attribution: the entropy is of the magnitude's distribution as a whole). Each level's four panels
    # are ruled off as a block (_finish_curves' axes_blocks), and the residual comp carries the unvalidated mark
    # (_RESID_UNVALIDATED) like its dscale panels.
    def label(level, comp):
        sup = "" if comp == "actual" else _COMP_SUPERSCRIPTS[comp]
        sym = {"pair": rf"$\tilde{{H}}_{{S,\text{{pair}}}}{sup}$",
               "anchor": rf"$\overline{{\widetilde{{H}}}}_{{S,\mathrm{{anchor}}}}{sup}$",
               "active": rf"$f_{{\mathrm{{active}}}}{sup}$"}[level]
        # the measured and the analytic full readings share a symbol, so each says which it is (as the scale
        # figures' scale-gradient panels do)
        return sym + {"actual": "\n(actual)", "full": "\n(analytic)", "struct": "", "res": ""}[comp]

    panels = [
        (f"sim_grad_entropy_{level}_{comp}", label(level, comp), level, comp)
        for level in ("pair", "anchor", "active")
        for comp in ("actual", "full", "struct", "res")
        if len(data_epoch[f"sim_grad_entropy_{level}_{comp}"]) == len(x_train)
    ]
    if not panels:
        return
    unvalidated = _resid_unvalidated(data_epoch) if len(data_epoch["resid_paths"]) == len(x_train) else None

    fig = plt.figure(figsize=(fig_width, height_fixed + len(panels) * height_panel))
    gs = gridspec.GridSpec(len(panels), 1, hspace=0)
    legend_handles = {}  # panel -> its legend's handles, boxed outside the panel once the layout is settled
    axes = []

    for key, caption, level, comp in panels:
        ax = fig.add_subplot(gs[len(axes), 0], sharex=axes[0] if axes else None)
        ax.plot(x_train, data_epoch[key], color="red", linewidth=1.0)
        # a normalized entropy or an anchor fraction, in [0, 1] with both ends readings in their own right, so the
        # limits are padded past them as the scale figures' ratio panels are: at exactly (0, 1) the curve lies
        # under the panel's border
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        if comp in _DSCALE_RES_COMPS and unvalidated is not None and unvalidated.any():
            _mark_unvalidated(ax, x_train, unvalidated)
            legend_handles[ax] = ax.get_legend_handles_labels()[0]
        ax.set_ylabel(caption, fontsize=fontsize_axes)
        ax.grid(True)
        ax.tick_params(labelbottom=False, labelsize=fontsize_ticks)
        axes.append(ax)
    axes[-1].set_xlabel("Epochs", fontsize=fontsize_axes, fontweight="bold")
    axes[-1].tick_params(labelbottom=True)

    axes_blocks = [[ax for ax, panel in zip(axes, panels) if panel[2] == level] for level in ("pair", "anchor", "active")]
    _finish_curves(fig, axes, [], legend_handles, plot_title, dpath_trial / output_filename, fontsize_legend,
                   subplot_border_width, dpi, axes_blocks=[group for group in axes_blocks if group])

def _finish_curves(fig, axes, axes_hist, legend_handles, plot_title, fpath_plot, fontsize_legend,
                   subplot_border_width, dpi, axes_blocks=(), box_blocks=False, alternate_sides=True):
    """
    The pass every learning-curve figure (plot_score_curves / plot_optim_curves / plot_sim_targ_curves / plot_emb_curves / plot_scalar_curves /
    plot_scale_curves / plot_kl_curves / plot_sim_grad_entropy_curves / _render_strips) ends on, over its top-to-bottom `axes`: panel styling (`axes_hist`,
    the heatmap strips, keep their own background), the title, the layout, the outside legends
    (`legend_handles`: panel -> handles), then the save. `axes_blocks` groups consecutive panels to rule
    off as blocks, `box_blocks` closing each block's sides too (see below). `alternate_sides` flips every
    other panel's y label and ticks to the right
    and boxes its legend opposite, so a stack of panels doesn't crowd one margin; False leaves every
    panel's sides as its figure set them and boxes every legend on the left (the strip figures, whose
    right margin carries the coord names).
    """
    for ax in axes:
        ax.label_outer()

    for idx_ax, ax in enumerate(axes):
        if ax not in axes_hist:
            ax.set_facecolor(_BG_LINE_PANEL)
        for spine in ax.spines.values():
            spine.set_linewidth(subplot_border_width)
            spine.set_edgecolor("black")
        if alternate_sides and idx_ax % 2 == 1:
            ax.yaxis.set_label_position("right")
            ax.yaxis.tick_right()

    # each `axes_blocks` group (a run of consecutive panels, top to bottom -- plot_scale_curves' five
    # dL/dscale aggs, the strip figures' top-level coord groups) is ruled off as one block: the horizontal
    # spines bounding it -- the top of its first panel and the bottom of its last -- go to twice the panel
    # border's width, the edges shared between panels inside it staying at the panel width. The sides stay
    # too unless `box_blocks` closes them, which carries the same double width down every panel of the
    # block, boxing it. The panels sit flush (hspace=0), so a block's own bottom edge doubles as the next
    # block's top and the pair of thick spines draws as the one rule between them.
    for group in axes_blocks:
        group[0].spines["top"].set_linewidth(2 * subplot_border_width)
        group[-1].spines["bottom"].set_linewidth(2 * subplot_border_width)
        for ax in group if box_blocks else ():
            ax.spines["left"].set_linewidth(2 * subplot_border_width)
            ax.spines["right"].set_linewidth(2 * subplot_border_width)

    # the title is the top panel's own, left-aligned with its left edge: padded off the panel in points
    # rather than placed by figure fraction, so the spacing holds at any figure height
    title = axes[0].set_title(plot_title, loc="left", fontweight="bold", fontsize=20)
    # a title line wider than the panel (a long coord name) wraps, and the figure grows by the lines that adds
    # (1.2: matplotlib's line spacing), so the panels keep their height
    n_lines_added = _wrap_text(title, axes[0].get_window_extent().width)
    fig.set_figheight(fig.get_figheight() + n_lines_added * 1.2 * title.get_fontsize() / 72)
    plt.subplots_adjust(hspace=0)
    plt.tight_layout()
    # each panel's y ticks are thinned to what its height holds and labelled in full (_format_yticks), each y
    # label is shrunk to its panel's height, and each legend goes in a box outside its panel, on
    # the side away from the panel's y label and tick labels, no taller than the panel: sized against
    # the panel heights the layout above settled, then a second pass makes room for the boxes and the
    # tick labels' new widths
    for idx_ax, ax in enumerate(axes):
        _format_yticks(ax)
        _fit_ylabel(ax)
        if ax in legend_handles:
            side = "left" if not alternate_sides or idx_ax % 2 == 1 else "right"
            _place_legend_outside(ax, legend_handles[ax], side, fontsize_legend)
    plt.tight_layout()
    fpath_plot.parent.mkdir(parents=True, exist_ok=True)
    save_png(fig, fpath_plot, dpi)
    plt.close(fig)

class _SciTickFormatter(ScalarFormatter):
    """A linear axis' tick labels with the scientific multiplier written into each one, m x 10^e -- the way a log
    axis labels its ticks (the loss panel) -- where the stock ScalarFormatter prints it once, as a bare "1e-7"
    floating over the panel's corner, against ticks that then read as small integers. The exponent is still the
    one ScalarFormatter settles on for the axis, shared by every tick; an axis it leaves in plain notation reads
    as before. No additive offset either (useOffset off), which floats in that same spot."""

    def __init__(self):
        super().__init__(useOffset=False)

    def __call__(self, x, pos=None):
        mantissa = x / 10.0 ** self.orderOfMagnitude
        if self.orderOfMagnitude == 0 or abs(mantissa) < 1e-8:  # plain notation, or the zero tick
            return super().__call__(x, pos)
        return rf"$\mathdefault{{{self.format % mantissa}\times10^{{{self.orderOfMagnitude}}}}}$"

    def get_offset(self):
        return ""

def _log_ticks(vmin, vmax, n_max):
    """At most `n_max` tick values for a log axis over [vmin, vmax], no two closer than 1 / n_max of its length:
    the 1-9 multiples of the decades in view, taken by niceness -- the decades themselves, then the 5s, the 2s,
    the rest -- while there is room. A view too narrow to hold two of them (well under a decade, where a log
    axis is as good as linear) gets MaxNLocator's round linear values instead."""
    lo, hi = np.log10(vmin), np.log10(vmax)
    ticks = []
    for coeff in (1, 5, 2, 3, 7, 4, 6, 8, 9):
        for exponent in range(math.floor(lo), math.ceil(hi) + 1):
            tick = exponent + np.log10(coeff)
            if lo <= tick <= hi and len(ticks) < n_max and all(abs(tick - t) >= (hi - lo) / n_max for t in ticks):
                ticks.append(tick)
    if len(ticks) < 2:
        ticks_linear = MaxNLocator(nbins=n_max - 1, steps=[1, 2, 2.5, 5, 10]).tick_values(vmin, vmax)
        return [tick for tick in ticks_linear if vmin <= tick <= vmax]
    return sorted(10.0 ** np.array(ticks))

def _format_yticks(ax):
    """
    The y ticks of a panel whose ticks matplotlib places (one with ticks set by hand -- a ratio panel's 0 / 0.5 /
    1, a pinned flat one's single value, a blank one's none -- keeps them): at most five, and no more than the
    panel's height has room for (the axis' own tick space, which the stock log axis ignores: under a decade it
    labels every minor tick, crowding a short panel into overlap), every label complete in itself
    (_SciTickFormatter; a log axis labels its major ticks m x 10^e and leaves the minor ones bare). Called once
    the layout has settled the panel heights.
    """
    locator = ax.yaxis.get_major_locator()
    n_max = min(5, 1 + max(1, ax.yaxis.get_tick_space()))
    if isinstance(locator, LogLocator):
        ax.yaxis.set_major_locator(FixedLocator(_log_ticks(*ax.get_ylim(), n_max)))
        ax.yaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(np.inf, np.inf)))  # label every major tick
        ax.yaxis.set_minor_formatter(NullFormatter())
    elif isinstance(locator, AutoLocator):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=n_max - 1, steps=[1, 2, 2.5, 5, 10]))
        if isinstance(ax.yaxis.get_major_formatter(), ScalarFormatter):  # the LR panel keeps its own format
            ax.yaxis.set_major_formatter(_SciTickFormatter())

def _fit_ylabel(ax):
    """
    Shrinks the axes' y label until it is no taller than the axes. The label is rotated, so its
    height is its longest line's length, and a multi-line label's lines shrink together.
    """
    label = ax.yaxis.label
    while label.get_window_extent().height > ax.bbox.height:
        label.set_fontsize(label.get_fontsize() * ax.bbox.height / label.get_window_extent().height)

def _place_legend_outside(ax, handles, side, fontsize):
    """
    Legend for `handles` in a box outside the axes on `side` ("left" / "right"), centered on the
    axes' height, with the fewest columns that keep the box no taller than the axes.
    """
    loc, anchor = ("center right", (0.0, 0.5)) if side == "left" else ("center left", (1.0, 0.5))
    for ncol in range(1, len(handles) + 1):
        legend = ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize=fontsize)
        if legend.get_window_extent().height <= ax.bbox.height:
            break

def _kappa_label(kappa):
    """Mathtext for a kappa legend entry: a value of 1000 and over is abbreviated ('1k', '10k', .., '1M', ..)."""
    for unit, suffix in ((1e6, "M"), (1e3, "k")):
        if kappa >= unit:
            return rf"{kappa / unit:g}\mathrm{{{suffix}}}"
    return f"{kappa:g}"

def maybe_plot(ax, x, data, key, label, **kwargs):
    """
    Helper for plot_metrics() (N-Shot Composites)
    """
    if key in data and len(data[key]) > 0:
        ax.plot(x, data[key], label=label, **kwargs)

def _mark_best(ax, x, ys, fontsize):
    """
    Star + score label ('XX.X', percent) at a composite series' max -- the point checkpoint
    selection picks.
    """
    idx = max(range(len(ys)), key=ys.__getitem__)
    ax.plot(x[idx], ys[idx], marker="*", color=_COLOR_COMP, markersize=12, zorder=5)
    ax.annotate(f"{ys[idx] * 100:.1f}", (x[idx], ys[idx]), textcoords="offset points",
                xytext=(0, 7), ha="center", color=_COLOR_COMP, fontsize=fontsize, fontweight="bold")
