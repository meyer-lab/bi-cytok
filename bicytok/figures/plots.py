"""Plotting functions used by more than one figure."""

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from . import style
from .data import METRICS

COMPARISON_POINT_ALPHA = 0.35


def metric_comparison_scatter(
    ax: Axes,
    df: pd.DataFrame,
    metric_a: str,
    metric_b: str,
    stars: bool = True,
    stack_order: tuple[str, ...] = (),
) -> None:
    """Each receptor pair of `df` (`data.metric_comparison`) at its two metric
    values, colored by cell type, starring each cell type's top pair per axis.
    Cell types in `stack_order` are drawn last, on top."""
    cell_types = sorted(df["cell_type"].unique(), key=style.CELL_TYPES.index)
    cell_types = [c for c in cell_types if c not in stack_order] + [
        c for c in stack_order if c in cell_types
    ]
    for cell_type in cell_types:
        sub = df[df["cell_type"] == cell_type]
        ax.scatter(
            sub["s1"],
            sub["s2"],
            s=style.POINT_SIZE_XS,
            alpha=COMPARISON_POINT_ALPHA,
            color=style.CELL_TYPE_COLORS[cell_type],
            linewidths=0,
            rasterized=True,
        )
    if stars:
        top = pd.concat(
            [df.loc[df.groupby("cell_type")[s].idxmax()] for s in ("s1", "s2")]
        )
        ax.scatter(
            top["s1"],
            top["s2"],
            s=style.POINT_SIZE_FOREGROUND,
            marker="*",
            color=top["cell_type"].map(style.CELL_TYPE_COLORS.get),
            edgecolors="black",
            linewidths=style.LINE_WIDTH_THIN,
            zorder=5,
        )
    ax.set_xlabel(METRICS[metric_a][2])
    ax.set_ylabel(METRICS[metric_b][2])


def cell_type_legend(ax: Axes, cell_types, stars: bool = True, **kwargs) -> None:
    """A legend of `cell_types`' colors (and the top-pair star) filling `ax`."""
    handles = [
        Line2D([], [], marker="o", ls="", color=style.CELL_TYPE_COLORS[c], label=c)
        for c in sorted(cell_types, key=style.CELL_TYPES.index)
    ]
    if stars:
        handles.append(
            Line2D(
                [],
                [],
                marker="*",
                ls="",
                markersize=style.MARKER_SIZE_LINE * 1.5,
                markerfacecolor="gray",
                markeredgecolor="black",
                markeredgewidth=style.LINE_WIDTH_THIN,
                label="Top pair per axis",
            )
        )
    ax.set_axis_off()
    ax.legend(handles=handles, loc="center", frameon=False, **kwargs)
