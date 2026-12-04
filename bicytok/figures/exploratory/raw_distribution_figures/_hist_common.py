"""Sampling and plotting helpers shared by the raw distribution figures."""

import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib import pyplot as plt

from ... import style

HIST_ALPHA = 0.5
REC_LABELS = {"CD122": "IL-2Rβ", "CD25": "IL-2Rα"}
STAT_LABELS = {
    "density": "Density",
    "count": "Cell Count",
    "probability": "Cell Fraction",
}

# Joint 2D panel with marginal histograms
JOINT_FIGSIZE = (2.7, 2.4)  # in
GRID_BOUNDS = (0.17, 0.95, 0.97, 0.1)  # left, right, top, bottom (figure fraction)
MARGINAL_GAP_IN = 0.25  # physical gap between main panel and each marginal


def rec_label(receptor: str) -> str:
    return REC_LABELS.get(receptor, receptor)


def hist_kde(ax, values, color, label=None, stat="count", **kwargs) -> None:
    """Histogram of `values` with a Scott-bandwidth KDE overlay."""
    sns.histplot(
        values,
        color=color,
        alpha=HIST_ALPHA,
        label=label,
        stat=stat,
        kde=True,
        kde_kws={"bw_method": "scott"},
        ax=ax,
        **kwargs,
    )


def joint_grid_axes(figsize=JOINT_FIGSIZE, grid_bounds=GRID_BOUNDS):
    """A figure with a main 2D panel and top/right marginal panels sharing its
    axes, within `grid_bounds` (left, right, top, bottom figure fractions)."""
    fig = plt.figure(figsize=figsize)
    hspace, wspace = style.gridspec_marginal_spacing(
        *figsize, grid_bounds, n_rows=3, n_cols=3, gap_inches=MARGINAL_GAP_IN
    )
    left, right, top, bottom = grid_bounds
    gs = gridspec.GridSpec(
        3,
        3,
        figure=fig,
        width_ratios=[1, 4, 1],
        height_ratios=[1, 4, 0.2],
        hspace=hspace,
        wspace=wspace,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
    )
    ax_main = fig.add_subplot(gs[1, 1])
    ax_top = fig.add_subplot(gs[0, 1], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 2], sharey=ax_main)
    ax_top.tick_params(labelbottom=False)
    ax_right.tick_params(labelleft=False)
    style.set_tick_count(ax_top, n_x=None, n_y=2)
    style.set_tick_count(ax_right, n_x=2, n_y=None)
    return fig, ax_main, ax_top, ax_right
