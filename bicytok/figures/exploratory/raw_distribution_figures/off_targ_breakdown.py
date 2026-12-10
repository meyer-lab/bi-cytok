"""Off-target population breakdown in receptor distributions.

Receptor distributions with each off-target cell population color-coded
separately, showing which cell types drive the overlap with the target
population.

Figures:
- `off_targ_1d_hist`: 1D receptor distribution (histogram + KDE) colored by
  off-target population.
- `raw-celltype-hist`: 2D distribution (scatter with KDE contours) of a receptor
  pair with marginal projections, colored by off-target population.
"""

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from ... import data, style
from . import _hist_common as hc

SAMPLE_SIZE_1D = 5000
RECEPTOR = "CD25"
TARG_CELL_1D = "Treg"
OFF_TARG_CELL_TYPES_1D = ["NK", "CD8 TCM"]
STAT = "probability"
X_LIMIT = True  # limit the x-axis to 1.1x the sample's 99th percentile
SHOW_AGGREGATE_KDE = False  # overlay a KDE of all off-target cells combined
TREG_EXAMPLE = True  # colors matching the illustrative Treg/CD8 T/NK figure

SAMPLE_SIZE_2D = 2500
RECEPTOR_X = "CD45RO"
RECEPTOR_Y = "Integrin-7"
TARG_CELL_2D = "CD4 Naive"
OFF_TARG_CELL_TYPES_2D = ["CD4 TCM", "CD4 TEM", "CD8 TEM", "Treg"]

NORMALIZE = False  # divide counts by the sample's mean count
AXIS_PERCENTILE = 99
AXIS_PAD = 1.1
BINS = 30
SCATTER_ALPHA = 0.3
KDE_LEVELS = 4
MIN_CELLS_KDE = 10
AGGREGATE_LINESTYLE = "--"
JOINT_FIGSIZE = (3.2, 2.4)  # in; room for the legend right of the marginal
JOINT_GRID_BOUNDS = (0.13, 0.74, 0.97, 0.1)  # left, right, top, bottom


def makeFigure():
    return {
        "off_targ_1d_hist": hist_1d(),
        "raw-celltype-hist": joint_2d(),
    }


def sample_counts(targ_cell, off_targ_cell_types, sample_size, receptors):
    sample = data.sample_cells(
        sample_size, targ_cell, offTargCellTypes=off_targ_cell_types
    )
    counts = sample[receptors]
    if NORMALIZE:
        counts = counts / counts.mean()
    return counts.assign(**{"Cell Type": sample["Cell Type"]})


def hist_1d():
    if TREG_EXAMPLE:
        off_targ_colors = [style.COLORS["NK"], style.COLORS["CD8 T"]]
        targ_color = style.COLORS["Treg"]
    else:
        off_targ_colors = style.categorical_colors(len(OFF_TARG_CELL_TYPES_1D))
        targ_color = style.COLORS["target"]
    populations = [TARG_CELL_1D, *OFF_TARG_CELL_TYPES_1D]
    df = sample_counts(TARG_CELL_1D, OFF_TARG_CELL_TYPES_1D, SAMPLE_SIZE_1D, [RECEPTOR])

    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    for cell_type, color in zip(
        populations, [targ_color, *off_targ_colors], strict=True
    ):
        values = df.loc[df["Cell Type"] == cell_type, RECEPTOR]
        if len(values):
            hc.hist_kde(ax, values, color, cell_type, STAT, edgecolor="none")
    if SHOW_AGGREGATE_KDE:
        aggregate_hist(ax, df.loc[df["Cell Type"] != TARG_CELL_1D, RECEPTOR], stat=STAT)
    ax.set_xlabel(
        "Normalized receptor count"
        if NORMALIZE
        else f"{hc.rec_label(RECEPTOR)} ADT Count"
    )
    ax.set_ylabel(hc.STAT_LABELS[STAT])
    if X_LIMIT:
        ax.set_xlim(0, np.percentile(df[RECEPTOR], AXIS_PERCENTILE) * AXIS_PAD)
    style.set_tick_count(ax, n_x=4, n_y=3)
    ax.legend(loc="upper right")
    return fig


def joint_2d():
    populations = [TARG_CELL_2D, *OFF_TARG_CELL_TYPES_2D]
    colors = [
        style.COLORS["target"],
        *style.categorical_colors(len(OFF_TARG_CELL_TYPES_2D)),
    ]
    x, y = RECEPTOR_X, RECEPTOR_Y
    df = sample_counts(TARG_CELL_2D, OFF_TARG_CELL_TYPES_2D, SAMPLE_SIZE_2D, [x, y])

    fig, ax_main, ax_top, ax_right = hc.joint_grid_axes(
        JOINT_FIGSIZE, JOINT_GRID_BOUNDS
    )
    for cell_type, color in zip(populations, colors, strict=True):
        cells = df[df["Cell Type"] == cell_type]
        if cells.empty:
            continue
        ax_main.scatter(
            cells[x],
            cells[y],
            alpha=SCATTER_ALPHA,
            color=color,
            s=style.POINT_SIZE_BACKGROUND,
            label=cell_type,
        )
        if len(cells) > MIN_CELLS_KDE:
            sns.kdeplot(
                x=cells[x],
                y=cells[y],
                color=color,
                levels=KDE_LEVELS,
                linewidths=style.LINE_WIDTH,
                ax=ax_main,
            )
        hist_kws = {"bins": BINS, "alpha": hc.HIST_ALPHA, "color": color}
        ax_top.hist(cells[x], **hist_kws)
        ax_right.hist(cells[y], orientation="horizontal", **hist_kws)

    off_targ = df[df["Cell Type"] != TARG_CELL_2D]
    if len(off_targ) > MIN_CELLS_KDE:
        sns.kdeplot(
            x=off_targ[x],
            y=off_targ[y],
            color=style.COLORS["aggregate"],
            levels=KDE_LEVELS,
            linewidths=style.LINE_WIDTH_AGGREGATE,
            linestyles=AGGREGATE_LINESTYLE,
            ax=ax_main,
        )
        aggregate_hist(ax_top, off_targ[x])
        aggregate_hist(ax_right, off_targ[y], vertical=True)

    ax_main.set_xlim(0, np.percentile(df[x], AXIS_PERCENTILE) * AXIS_PAD)
    ax_main.set_ylim(0, np.percentile(df[y], AXIS_PERCENTILE) * AXIS_PAD)
    unit = "Normalized Count" if NORMALIZE else "Count"
    ax_main.set_xlabel(f"{x} {unit}")
    ax_main.set_ylabel(f"{y} {unit}")
    ax_right.legend(
        *ax_main.get_legend_handles_labels(),
        markerscale=2,
        loc="upper left",
        bbox_to_anchor=(1.05, 1),
    )
    ax_top.set_ylabel("Cells")
    ax_right.set_xlabel("Cells")
    return fig


def aggregate_hist(ax, values, vertical=False, stat="count"):
    """A dashed KDE (bars hidden) of all off-target cells combined."""
    sns.histplot(
        **{"y" if vertical else "x": values.to_numpy()},
        color=style.COLORS["aggregate"],
        alpha=0,
        edgecolor="none",
        stat=stat,
        bins=BINS,
        kde=True,
        kde_kws={"bw_method": "scott"},
        line_kws={
            "linestyle": AGGREGATE_LINESTYLE,
            "linewidth": style.LINE_WIDTH_AGGREGATE,
            "label": "All off-target",
        },
        ax=ax,
    )
