"""A joint filter: overall mean count together with the highest single-cell count.

The overall mean alone cannot tell an ADT that is absent everywhere from one
that is abundant on a population too small to move the average. Requiring that
some cell reach a given count as well separates them, and lets the mean
requirement be relaxed without readmitting flat, background-like ADTs.

The second criterion is the maximum over cells, an extreme order statistic over
roughly 160,000 of them: one aggregate, doublet or stuck bead sets it, and no
amount of data makes it more stable. Read the sweep with that in mind.

Figures:
- `joint`: ADTs retained over a sweep of both thresholds, beside the per-cell
  count distributions of representative ADTs from each quadrant the proposed
  operating point cuts the ADTs into. An ADT passes exactly those threshold
  pairs below and to the left of where it sits, so the heatmap is the survival
  function of the points drawn on it. Each distribution's own maximum is the
  right edge of its histogram.
"""

import numpy as np
from matplotlib.lines import Line2D

from ... import common, style
from . import _filter_common as fc

NUM_REPRESENTATIVES = 5  # ADTs shown per quadrant
# The single-cell count required alongside the overall mean. All but one ADT
# reach 10, so this criterion only decides anything in the hundreds.
PROPOSED_MAX_COUNT = 200.0
MEAN_SWEEP = np.logspace(-1, 2, 80)  # overall mean thresholds
MAX_SWEEP = np.logspace(1, 4, 80)  # highest single-cell count thresholds
CONTOUR_LEVELS = [25, 50, 75, 100, 125, 150, 175, 200]
# Neutral and pale, so that the quadrant colors of the points stay legible
RETENTION_CMAP = "Greys"
RETENTION_ALPHA = 0.55
QUADRANTS = [  # label, passes the mean threshold, passes the max threshold
    ("Neither", False, False),
    ("Max only", False, True),
    ("Mean only", True, False),
    ("Both", True, True),
]
# A second operating point: relaxing the mean is what the max requirement buys
RELAXED_MIN_MEAN = 2.0
OPERATING_MARKER = "P"
FIGURE_HEIGHT = 5.6  # in
FIGURE_WIDTH = 12.0  # in
HEATMAP_COLUMNS = 3  # mosaic columns the heatmap spans


def makeFigure():
    stats = fc.adt_stats()
    mean_threshold = fc.DEFAULT_MIN_MEAN
    members = quadrant_members(stats, mean_threshold, PROPOSED_MAX_COUNT)
    colors = style.categorical_colors(len(QUADRANTS))

    hist_names = [
        [f"_hist{row}{col}" for col in range(NUM_REPRESENTATIVES)]
        for row in range(len(QUADRANTS))
    ]
    layout = [["heatmap"] * HEATMAP_COLUMNS + names for names in hist_names]
    fig, axd = common.panel_figure(layout, height=FIGURE_HEIGHT, width=FIGURE_WIDTH)

    retention_heatmap(axd["heatmap"], fig, stats, members, colors, mean_threshold)
    for (label, _, _), names, color in zip(QUADRANTS, hist_names, colors, strict=True):
        shown = fc.representatives(
            stats.loc[members[label], "mean"], NUM_REPRESENTATIVES
        )
        for name in names[len(shown) :]:
            axd[name].set_axis_off()
        for name, receptor in zip(names, shown, strict=False):
            ax = axd[name]
            fc.count_hist(ax, fc.cite()[receptor].to_numpy(), color)
            fc.annotate_hist(ax, stats.loc[receptor], mean_threshold)
            fc.color_panel(ax, color)
            ax.set_xlabel("ADT count" if names is hist_names[-1] else "")
            ax.set_ylabel("Cells" if name is names[0] else "")
        axd[names[0]].text(
            -0.45,
            0.5,
            f"{label}\n{len(members[label])} ADTs",
            transform=axd[names[0]].transAxes,
            rotation=90,
            ha="center",
            va="center",
            color=color,
            fontsize=style.FONT_SIZE_ANNOT,
        )
    return {"joint": fig}


def quadrant_members(stats, mean_threshold: float, max_threshold: float) -> dict:
    """The ADTs falling in each quadrant of the two thresholds."""
    passes_mean = stats["mean"] >= mean_threshold
    passes_max = stats["max_count"] >= max_threshold
    return {
        label: stats.index[(passes_mean == on_mean) & (passes_max == on_max)]
        for label, on_mean, on_max in QUADRANTS
    }


def retention_heatmap(ax, fig, stats, members, colors, mean_threshold: float) -> None:
    """ADTs kept over a sweep of both thresholds, with the ADTs themselves
    drawn on it in the color of the distribution panels taken from them."""
    means = stats["mean"].to_numpy()
    maxes = stats["max_count"].to_numpy()
    retained = np.array(
        [[((means >= m) & (maxes >= x)).sum() for m in MEAN_SWEEP] for x in MAX_SWEEP]
    )
    mesh = ax.pcolormesh(
        MEAN_SWEEP,
        MAX_SWEEP,
        retained,
        cmap=RETENTION_CMAP,
        alpha=RETENTION_ALPHA,
        shading="nearest",
    )
    contours = ax.contour(
        MEAN_SWEEP,
        MAX_SWEEP,
        retained,
        levels=CONTOUR_LEVELS,
        colors=fc.THRESHOLD_LINE_COLOR,
        linewidths=style.LINE_WIDTH_THIN,
    )
    ax.clabel(contours, fmt="%d", fontsize=style.FONT_SIZE_ANNOT)
    for (label, _, _), color in zip(QUADRANTS, colors, strict=True):
        ax.scatter(
            stats.loc[members[label], "mean"],
            stats.loc[members[label], "max_count"],
            s=style.POINT_SIZE_BACKGROUND,
            color=color,
            edgecolors="white",
            linewidths=style.LINE_WIDTH_THIN / 2,
        )
    ax.axvline(
        mean_threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH
    )
    ax.axhline(
        PROPOSED_MAX_COUNT, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(MEAN_SWEEP[0], MEAN_SWEEP[-1])
    ax.set_ylim(MAX_SWEEP[0], MAX_SWEEP[-1])
    ax.grid(False)
    ax.set_xlabel("Overall mean (threshold, and each ADT's value)")
    ax.set_ylabel("Highest single-cell count (threshold, and each ADT's value)")
    fig.colorbar(mesh, ax=ax, label="ADTs retained", fraction=0.05)
    for i, mean_at in enumerate((mean_threshold, RELAXED_MIN_MEAN)):
        kept = ((means >= mean_at) & (maxes >= PROPOSED_MAX_COUNT)).sum()
        ax.plot(
            mean_at,
            PROPOSED_MAX_COUNT,
            OPERATING_MARKER,
            color=fc.THRESHOLD_LINE_COLOR,
            markersize=style.MARKER_SIZE_LINE,
        )
        ax.annotate(
            f"({mean_at:g}, {PROPOSED_MAX_COUNT:g}): {kept}",
            (mean_at, PROPOSED_MAX_COUNT),
            textcoords="offset points",
            xytext=(4, -10 - i * 9),
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ax.set_title(
        f"The overall mean alone keeps {(means >= mean_threshold).sum()} ADTs at "
        f"{mean_threshold:g}; marked points are joint thresholds"
    )
    ax.legend(
        handles=[
            Line2D([], [], color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH),
            Line2D(
                [],
                [],
                color=fc.THRESHOLD_LINE_COLOR,
                marker=OPERATING_MARKER,
                ls="",
                markersize=style.MARKER_SIZE_LINE,
            ),
            Line2D([], [], color=fc.THRESHOLD_LINE_COLOR, lw=style.LINE_WIDTH_THIN),
        ],
        labels=["Proposed thresholds", "Joint operating point", "ADTs retained"],
        loc="lower right",
    )
    ax.add_artist(ax.get_legend())
    ax.legend(
        handles=fc.annotation_handles(),
        labels=list(fc.ANNOTATION_LABELS.values()),
        title="Marks on each distribution",
        loc="upper left",
    )
