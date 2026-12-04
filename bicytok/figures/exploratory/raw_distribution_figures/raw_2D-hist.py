"""2D receptor distribution, optionally with marginal 1D projections.

Scatter with KDE contours of two receptors' counts on target and off-target
cells; with `SHOW_MARGINALS`, marginal histograms show what happens when all
points are projected onto either axis.

Figures:
- `raw-2d-hist`: 2D joint distribution (scatter + KDE contours) of target and
  off-target cells, with top/right 1D projections when `SHOW_MARGINALS`.
Prints: the 1D KL divergence and EMD of each receptor and the 2D ones of the pair
(computed on a balanced sample).
"""

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D, KL_EMD_2D
from ... import data, style
from . import _hist_common as hc

RECEPTOR_X = "CD49a"
RECEPTOR_Y = "CD103"
TARG_CELL = "CD8 TCM"
OFF_TARG_CELL_TYPES = None
SAMPLE_SIZE = 2500
NORMALIZE = False  # divide counts by the sample's mean count
LIMIT_AXES = True  # limit axes to 1.1x the 99th percentile, else the full range
LOG_SCALE = False  # symlog axes (highlights outliers), without KDEs
SHOW_MARGINALS = False  # top/right marginal histograms beside the 2D panel

AXIS_PERCENTILE = 99
AXIS_PAD = 1.1
FULL_RANGE_PAD = 1.05
SCATTER_ALPHA = 0.3
KDE_LEVELS = 5
LOG_LINTHRESH = 1
DIAGONAL_SCALE = 2**0.5 / 2  # 2D distances are reported per unit diagonal


def makeFigure():
    x, y = RECEPTOR_X, RECEPTOR_Y
    metrics = distance_metrics()

    sample = data.sample_cells(
        SAMPLE_SIZE, TARG_CELL, offTargCellTypes=OFF_TARG_CELL_TYPES
    )
    counts = sample[[x, y]]
    if NORMALIZE:
        counts = counts / counts.mean()
    targ_mask = (sample["Cell Type"] == TARG_CELL).to_numpy()

    if SHOW_MARGINALS:
        fig, ax_main, ax_top, ax_right = hc.joint_grid_axes()
    else:
        fig, ax_main = plt.subplots(
            figsize=style.FIGSIZE["square_scatter"], layout="constrained"
        )
    for mask, color, label in (
        (targ_mask, style.COLORS["target"], TARG_CELL),
        (~targ_mask, style.COLORS["off_target"], "Off-target"),
    ):
        cells = counts[mask]
        ax_main.scatter(
            cells[x],
            cells[y],
            alpha=SCATTER_ALPHA,
            color=color,
            s=style.POINT_SIZE_BACKGROUND,
            label=label,
        )
        if not LOG_SCALE:
            sns.kdeplot(
                x=cells[x],
                y=cells[y],
                color=color,
                levels=KDE_LEVELS,
                linewidths=style.LINE_WIDTH,
                ax=ax_main,
            )
        if SHOW_MARGINALS:
            hist_kws = {"alpha": hc.HIST_ALPHA, "edgecolor": "black"}
            hist_kws |= {"kde": not LOG_SCALE, "kde_kws": {"bw_method": "scott"}}
            sns.histplot(x=cells[x].to_numpy(), color=color, ax=ax_top, **hist_kws)
            sns.histplot(y=cells[y].to_numpy(), color=color, ax=ax_right, **hist_kws)

    if LIMIT_AXES:
        ax_main.set_xlim(0, np.percentile(counts[x], AXIS_PERCENTILE) * AXIS_PAD)
        ax_main.set_ylim(0, np.percentile(counts[y], AXIS_PERCENTILE) * AXIS_PAD)
    else:  # pad to avoid cutting off edge points
        ax_main.set_xlim(right=counts[x].max() * FULL_RANGE_PAD)
        ax_main.set_ylim(top=counts[y].max() * FULL_RANGE_PAD)
    unit = "Normalized Count" if NORMALIZE else "ADT Count"
    ax_main.set_xlabel(f"{hc.rec_label(x)} {unit}")
    ax_main.set_ylabel(f"{hc.rec_label(y)} {unit}")
    ax_main.legend(markerscale=1.5)
    if SHOW_MARGINALS:
        ax_top.set_ylabel("Cells")
        ax_right.set_xlabel("Cells")
    if LOG_SCALE:
        ax_main.set_xscale("symlog", linthresh=LOG_LINTHRESH)
        ax_main.set_yscale("symlog", linthresh=LOG_LINTHRESH)
    style.set_tick_count(ax_main, 3, 3)

    for axis, key in (
        (f"X-axis ({x})", x),
        (f"Y-axis ({y})", y),
        (f"2D ({x}+{y})", "2D"),
    ):
        print(f"{axis} KL Divergence: {metrics[key][0]:.4f}")
        print(f"{axis} EMD: {metrics[key][1]:.4f}")
    return {"raw-2d-hist": fig}


def distance_metrics() -> dict:
    """(KL divergence, EMD) of each receptor and of the pair between target and
    off-target cells of a balanced sample."""
    receptors = (RECEPTOR_X, RECEPTOR_Y)
    sample = data.sample_cells(
        SAMPLE_SIZE, TARG_CELL, offTargCellTypes=OFF_TARG_CELL_TYPES, balance=True
    )
    targ_mask = (sample["Cell Type"] == TARG_CELL).to_numpy()
    counts = sample[list(receptors)].to_numpy()
    kl_1d, emd_1d = KL_EMD_1D(counts, targ_mask, ~targ_mask)
    kl_2d, emd_2d = KL_EMD_2D(counts, targ_mask, ~targ_mask, calc_1D=False)
    metrics = {r: (kl_1d[i], emd_1d[i]) for i, r in enumerate(receptors)}
    metrics["2D"] = (kl_2d[1, 0] * DIAGONAL_SCALE, emd_2d[1, 0] * DIAGONAL_SCALE)
    return metrics
