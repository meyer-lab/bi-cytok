"""Whether the mean-count filter stands in for a detection-rate filter.

The threshold's stated rationale is that it sits at the elbow of the mean count
against detected fraction relationship, so that filtering on the mean also
removes ADTs detected in too few cells.

Figures:
- `detection`: mean count against the fraction of cells with a non-zero count,
  beside the per-cell count distributions of representative ADTs from each
  detected-fraction band. Each band is shaded in the color that outlines its
  distribution panels, and labeled with how much of it the mean filter removes.
"""

import numpy as np

from ... import common, style
from . import _filter_common as fc

NUM_REPRESENTATIVES = 2  # ADTs shown per band
BAND_EDGES = [0.0, 0.75, 0.95, 0.995, 1.001]  # detected fraction
BAND_LABELS = ["<75%", "75-95%", "95-99.5%", ">99.5%"]
FIGURE_HEIGHT = 5.6  # in
CURVE_COLUMNS = 2  # mosaic columns the curve spans
BAND_TEXT_X = 0.015  # axes fraction
# Axis limits holding the bulk of the ADTs; the few outside are drawn clamped to
# the edge so that two near-absent ADTs do not flatten the curve into a corner
CURVE_XLIM = (0.8, 1e3)
CURVE_YLIM = (0.5, 1.01)
CLAMPED_MARKER = "x"
CLAMPED_LABEL_OFFSET = (4, 3)  # points; stacked so clamped labels do not collide


def makeFigure():
    stats = fc.adt_stats()
    threshold = fc.DEFAULT_MIN_MEAN
    bands = fc.bands(BAND_EDGES, BAND_LABELS)
    colors = style.categorical_colors(len(bands))

    hist_names = [
        [f"_hist{row}{col}" for col in range(NUM_REPRESENTATIVES)]
        for row in range(len(bands))
    ]
    layout = [["curve"] * CURVE_COLUMNS + names for names in hist_names]
    fig, axd = common.panel_figure(layout, height=FIGURE_HEIGHT)

    detection_curve(axd["curve"], stats, bands, colors, threshold)
    for (label, lower, upper), names, color in zip(
        bands, hist_names, colors, strict=True
    ):
        members = fc.band_members(stats["detected"], lower, upper)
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
            f"Detected {label}",
            transform=axd[names[0]].transAxes,
            rotation=90,
            ha="center",
            va="center",
            color=color,
            fontsize=style.FONT_SIZE_LABEL,
        )
    return {"detection": fig}


def detection_curve(ax, stats, bands, colors, threshold: float) -> None:
    """Mean count against detected fraction, one point per ADT, with each
    detected-fraction band shaded in the color of the distribution panels drawn
    from it and labeled with the share of it the mean filter removes."""
    ax.set_xscale("log")
    ax.set_xlim(*CURVE_XLIM)
    ax.set_ylim(*CURVE_YLIM)
    for (label, lower, upper), color in zip(bands, colors, strict=True):
        members = fc.band_members(stats["detected"], lower, upper)
        band_stats = stats.loc[members.index]
        top = min(upper, 1.0)
        ax.axhspan(lower, top, color=color, alpha=fc.REGION_BAND_ALPHA, lw=0)
        inside = band_stats["mean"].between(*CURVE_XLIM) & band_stats[
            "detected"
        ].between(*CURVE_YLIM)
        ax.scatter(
            band_stats.loc[inside, "mean"],
            band_stats.loc[inside, "detected"],
            s=style.POINT_SIZE_BACKGROUND,
            color=color,
        )
        clamp_offscale(ax, band_stats[~inside], color)
        removed = (band_stats["mean"] < threshold).mean()
        ax.text(
            BAND_TEXT_X,
            np.mean(np.clip((lower, top), *CURVE_YLIM)),
            f"{label}: {len(members)} ADTs, {removed:.0%} removed",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=color,
            fontsize=style.FONT_SIZE_ANNOT,
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1},
        )
    ax.axvline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    ax.text(
        threshold,
        0.02,
        f" threshold {threshold:g}",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=style.FONT_SIZE_ANNOT,
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1},
    )
    ax.set_xlabel("Mean ADT count over all cells")
    ax.set_ylabel("Fraction of cells with a non-zero count")
    ax.legend(
        handles=fc.annotation_handles(),
        labels=list(fc.ANNOTATION_LABELS.values()),
        title="Marks on each distribution",
        loc="lower right",
    )


def clamp_offscale(ax, off_scale, color) -> None:
    """Draws ADTs outside the axis limits at the nearest edge, named, so that
    they are visible without setting the limits by them."""
    for i, (name, row) in enumerate(off_scale.iterrows()):
        point = (
            np.clip(row["mean"], *CURVE_XLIM),
            np.clip(row["detected"], *CURVE_YLIM),
        )
        ax.plot(*point, CLAMPED_MARKER, color=color, markersize=style.MARKER_SIZE_LINE)
        ax.annotate(
            f"{name} ({row['mean']:.2g}, {row['detected']:.0%})",
            point,
            textcoords="offset points",
            xytext=(CLAMPED_LABEL_OFFSET[0], CLAMPED_LABEL_OFFSET[1] + i * 8),
            color=color,
            fontsize=style.FONT_SIZE_ANNOT,
        )
