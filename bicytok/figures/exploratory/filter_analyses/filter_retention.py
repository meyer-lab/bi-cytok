"""What the mean-count filter keeps, and what the ADTs it decides between look like.

Figures:
- `retention`: the retention curve (ADTs kept against the `min_avg_count`
  threshold) beside the per-cell count distributions of representative ADTs
  drawn from each mean-count band of the curve. Each band is shaded on the
  curve in the color that outlines its distribution panels, so every
  distribution can be placed on the curve it came from.
"""

import numpy as np

from ... import common, style
from . import _filter_common as fc

NUM_REPRESENTATIVES = 5  # ADTs shown per band
THRESHOLD_SWEEP = np.logspace(-1, 2, 400)  # mean-count thresholds on the curve
# Band edges as multiples of the current threshold: the filter's decision is
# only contentious for ADTs within a factor of two of it
BAND_EDGE_MULTIPLES = [0.0, 0.5, 1.0, 2.0, np.inf]
BAND_LABELS = ["Well below", "Just below", "Just above", "Well above"]
FIGURE_HEIGHT = 5.6  # in
# Wider than a page: the distributions are the point of the figure and need
# room to be read side by side
FIGURE_WIDTH = 12.0  # in
CURVE_COLUMNS = 2  # mosaic columns the curve spans


def makeFigure():
    stats = fc.adt_stats()
    threshold = fc.DEFAULT_MIN_MEAN
    edges = [m * threshold for m in BAND_EDGE_MULTIPLES]
    bands = fc.bands(edges, BAND_LABELS)
    colors = style.categorical_colors(len(bands))

    hist_names = [
        [f"_hist{row}{col}" for col in range(NUM_REPRESENTATIVES)]
        for row in range(len(bands))
    ]
    layout = [["curve"] * CURVE_COLUMNS + names for names in hist_names]
    fig, axd = common.panel_figure(layout, height=FIGURE_HEIGHT, width=FIGURE_WIDTH)

    retention_curve(axd["curve"], stats, bands, colors, threshold)
    for (label, lower, upper), names, color in zip(
        bands, hist_names, colors, strict=True
    ):
        members = fc.band_members(stats["mean"], lower, upper)
        for name, receptor in zip(
            names, fc.representatives(members, NUM_REPRESENTATIVES), strict=False
        ):
            ax = axd[name]
            fc.count_hist(ax, fc.cite()[receptor].to_numpy(), color)
            fc.annotate_hist(ax, stats.loc[receptor], threshold)
            fc.color_panel(ax, color)
            ax.set_xlabel("ADT count" if names is hist_names[-1] else "")
            ax.set_ylabel("Cells" if name is names[0] else "")
        axd[names[0]].text(
            -0.45,
            0.5,
            label,
            transform=axd[names[0]].transAxes,
            rotation=90,
            ha="center",
            va="center",
            color=color,
            fontsize=style.FONT_SIZE_LABEL,
        )
    return {"retention": fig}


def retention_curve(ax, stats, bands, colors, threshold: float) -> None:
    """ADTs surviving the filter as its threshold rises, with each band of mean
    counts shaded in the color of the distribution panels drawn from it."""
    means = stats["mean"].to_numpy()
    retained = [(means >= t).sum() for t in THRESHOLD_SWEEP]
    ax.plot(THRESHOLD_SWEEP, retained, color="black")
    ax.set_xscale("log")
    ax.set_xlim(THRESHOLD_SWEEP[0], THRESHOLD_SWEEP[-1])
    ax.set_ylim(0, len(means) * 1.05)

    for (label, lower, upper), color in zip(bands, colors, strict=True):
        span = (max(lower, THRESHOLD_SWEEP[0]), min(upper, THRESHOLD_SWEEP[-1]))
        ax.axvspan(*span, color=color, alpha=fc.REGION_BAND_ALPHA, lw=0)
        count = fc.band_members(stats["mean"], lower, upper).size
        ax.text(
            np.sqrt(span[0] * span[1]),
            len(means) * 0.99,
            f"{label} ({count} ADTs)",
            rotation=90,
            ha="center",
            va="top",
            color=color,
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ax.axvline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    ax.annotate(
        f"current threshold {threshold:g}\n{(means >= threshold).sum()} of "
        f"{means.size} ADTs kept",
        xy=(threshold, (means >= threshold).sum()),
        xytext=(0.55, 0.75),
        textcoords="axes fraction",
        fontsize=style.FONT_SIZE_ANNOT,
        arrowprops={
            "arrowstyle": "-",
            "lw": style.LINE_WIDTH_THIN,
            "color": style.COLORS["reference_line"],
        },
    )
    ax.set_xlabel("min_avg_count threshold")
    ax.set_ylabel("ADTs retained")
    ax.legend(
        handles=fc.annotation_handles(),
        labels=list(fc.ANNOTATION_LABELS.values()),
        title="Marks on each distribution",
        loc="lower left",
    )
