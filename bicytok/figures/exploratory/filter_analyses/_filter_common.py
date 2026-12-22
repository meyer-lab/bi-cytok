"""ADT count statistics and plotting helpers shared by the expression filter audit.

The audit examines `filter_receptor_abundances`' `min_mean_abundance` filter
(`min_avg_count` in the scan runners), which drops every ADT whose mean count
over all cells falls below a fixed threshold.
"""

import functools
from inspect import signature

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ....imports import filter_receptor_abundances
from ... import common, data, style

DEFAULT_MIN_MEAN: float = (
    signature(filter_receptor_abundances).parameters["min_mean_abundance"].default
)

HIST_BINS = 40
HIST_ALPHA = 0.6
COUNT_TICKS = [0, 1, 10, 100, 1000]  # count-valued ticks on a log1p axis
REGION_BAND_ALPHA = 0.18
REGION_SPINE_WIDTH = 1.25
THRESHOLD_LINE_COLOR = "black"
TOP_TYPE_MARKER = "v"
ANNOTATION_LABELS = {
    "threshold": "Filter threshold",
    "mean": "ADT mean",
    "top": "Highest cell-type mean",
}


@common.cache
def adt_stats(cell_categorization: str = data.CELL_CATEGORIZATION) -> pd.DataFrame:
    """Per-ADT summary over all cells: mean count, fraction of cells with a
    non-zero count, the highest count on any single cell, and the cell type
    holding the highest within-type mean."""
    cells = cite(cell_categorization)
    counts = cells.drop(columns="Cell Type")
    per_type = counts.groupby(cells["Cell Type"].to_numpy()).mean()
    return pd.DataFrame(
        {
            "mean": counts.mean(),
            "detected": (counts > 0).mean(),
            "max_count": counts.max(),
            "top_cell_type": per_type.idxmax(),
            "top_cell_type_mean": per_type.max(),
        }
    )


@common.cache
def cell_type_means(
    cell_categorization: str = data.CELL_CATEGORIZATION,
) -> tuple[pd.DataFrame, pd.Series]:
    """Mean count of every ADT within every cell type (rows: cell types), and
    the number of cells of each type."""
    cells = cite(cell_categorization)
    counts = cells.drop(columns="Cell Type")
    per_type = counts.groupby(cells["Cell Type"].to_numpy()).mean()
    return per_type, cells["Cell Type"].value_counts()


@functools.cache
def cite(cell_categorization: str = data.CELL_CATEGORIZATION) -> pd.DataFrame:
    """The CITE-seq counts, held for the whole build: the audit reads single
    ADT columns out of them many times over."""
    return data.cite_cells(cell_categorization)


def bands(edges: list[float], labels: list[str]) -> list[tuple[str, float, float]]:
    """(label, lower, upper) for each consecutive pair of `edges`."""
    return list(zip(labels, edges[:-1], edges[1:], strict=True))


def band_members(values: pd.Series, lower: float, upper: float) -> pd.Series:
    """`values` falling in [`lower`, `upper`)."""
    return values[(values >= lower) & (values < upper)]


def representatives(values: pd.Series, n: int) -> list[str]:
    """`n` ADTs spanning `values`, evenly spaced in rank so that the extremes
    of the band are not what gets shown; all of them if there are at most `n`."""
    ranked = values.sort_values().index
    if len(ranked) <= n:
        return list(ranked)
    positions = np.linspace(0, len(ranked) - 1, n + 2)[1:-1].round().astype(int)
    return list(dict.fromkeys(ranked[positions]))


def count_hist(ax: Axes, counts: np.ndarray, color) -> None:
    """Per-cell count distribution of one ADT: a log1p-spaced histogram with a
    log count axis, since ADT counts span orders of magnitude and the
    informative part of a low-mean ADT is its sparse right tail."""
    ax.hist(np.log1p(counts), bins=HIST_BINS, color=color, alpha=HIST_ALPHA)
    ax.set_yscale("log")
    ticks = [t for t in COUNT_TICKS if t <= counts.max()]
    ax.set_xticks(np.log1p(ticks))
    ax.set_xticklabels(ticks)


def annotate_hist(ax: Axes, stats_row: pd.Series, threshold: float) -> None:
    """Marks an ADT's overall mean, the filter threshold and the mean of the
    cell type that expresses it most."""
    ax.axvline(
        np.log1p(threshold),
        color=THRESHOLD_LINE_COLOR,
        ls=":",
        lw=style.LINE_WIDTH,
    )
    ax.axvline(
        np.log1p(stats_row["mean"]),
        color=THRESHOLD_LINE_COLOR,
        ls="--",
        lw=style.LINE_WIDTH,
    )
    ax.plot(
        np.log1p(stats_row["top_cell_type_mean"]),
        1,
        TOP_TYPE_MARKER,
        color=THRESHOLD_LINE_COLOR,
        markersize=style.MARKER_SIZE_LINE,
        clip_on=False,
        transform=ax.get_xaxis_transform(),
    )
    ax.set_title(
        f"{stats_row.name}\nmean {stats_row['mean']:.1f}, "
        f"detected {stats_row['detected']:.0%}\n"
        f"{stats_row['top_cell_type']}: {stats_row['top_cell_type_mean']:.0f}",
        fontsize=style.FONT_SIZE_ANNOT,
    )


def color_panel(ax: Axes, color) -> None:
    """Outlines a panel in its band's color, tying it to the shaded band."""
    for spine in ax.spines.values():
        spine.set(color=color, linewidth=REGION_SPINE_WIDTH, visible=True)


def annotation_handles() -> list[Line2D]:
    """Legend handles for the three marks `annotate_hist` draws."""
    return [
        Line2D([], [], color=THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH),
        Line2D([], [], color=THRESHOLD_LINE_COLOR, ls="--", lw=style.LINE_WIDTH),
        Line2D(
            [],
            [],
            color=THRESHOLD_LINE_COLOR,
            marker=TOP_TYPE_MARKER,
            ls="",
            markersize=style.MARKER_SIZE_LINE,
        ),
    ]
