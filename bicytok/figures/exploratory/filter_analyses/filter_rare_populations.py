"""What the mean-count filter costs the smallest cell types in the Hao et al. data.

The filter averages over every cell, so an ADT confined to a small population is
judged by a mean that population barely moves. These panels ask how often that
happens and to which markers.

Figures:
- `rare_populations`: cell type sizes; the within-type mean an ADT confined to
  a cell type would need for the overall mean to reach the threshold, against
  the highest mean any ADT reaches there; each ADT's overall mean against its
  highest mean within a rare cell type and within any cell type; and the Hao
  annotation markers of the rare cell types against the threshold; and how the
  ADTs distribute on the highest within-cell-type mean, the metric a
  population-aware filter would use instead. "Lost" means an ADT whose mean within
  a cell type clears the threshold while its mean over all cells does not.

Hao et al.'s annotation marker table names some cell types ("cDC", "Plasma")
that the CellType2 annotation does not use; those are skipped.
"""

import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.lines import Line2D

from ....imports import import_annotation_markers
from ... import common, style
from . import _filter_common as fc

RARE_MAX_CELLS = 1000  # a cell type this small or smaller is treated as rare
FIGURE_HEIGHT = 7.0  # in
LAYOUT = [
    ["sizes", "sizes", "loss", "loss", "best_dist", "best_dist"],
    ["quadrant_rare"] * 3 + ["quadrant_any"] * 3,
    ["markers"] * 6,
]
HEIGHT_RATIOS = [1.4, 1.1, 1.0]
FILTER_COLORS = {  # the shared red/blue, here for removed/retained ADTs
    "removed": style.COLORS["declined"],
    "retained": style.COLORS["improved"],
}
GLOBAL_MEAN_COLOR = style.COLORS["reference_line"]
LABEL_EXPAND = (1.8, 2.4)  # adjust_text padding around labels (x, y)
LABELED_MISSED = 6  # ADTs named in the highest-vs-overall panels
LABEL_FORCE = (0.6, 0.9)  # adjust_text repulsion between labels (x, y)
MARKER_PANEL_PAD = 0.9  # x units of room for labels at the edges of the marker panel
BEST_DIST_BINS = 30


def makeFigure():
    stats = fc.adt_stats()
    per_type, sizes = fc.cell_type_means()
    threshold = fc.DEFAULT_MIN_MEAN
    rare = sizes[sizes <= RARE_MAX_CELLS].sort_values().index.tolist()

    fig, axd = common.panel_figure(
        LAYOUT, height=FIGURE_HEIGHT, height_ratios=HEIGHT_RATIOS
    )
    cell_type_sizes(axd["sizes"], sizes, rare)
    exclusive_bound(axd["loss"], stats, per_type, sizes, rare, threshold)
    best_mean_distribution(axd["best_dist"], stats, per_type, threshold)
    for name, scope, label in (
        ("quadrant_rare", rare, "a rare cell type"),
        ("quadrant_any", per_type.index.tolist(), "any cell type"),
    ):
        highest_vs_overall(axd[name], stats, per_type, scope, label, threshold)
    share_limits(axd["quadrant_rare"], axd["quadrant_any"])
    annotation_markers(axd["markers"], stats, per_type, sizes, rare, threshold)
    common.label_panels(fig, axd)
    return {"rare_populations": fig}


def cell_type_sizes(ax, sizes: pd.Series, rare: list[str]) -> None:
    """Cells per cell type, with the rare ones picked out."""
    ordered = sizes.sort_values()
    colors = [
        FILTER_COLORS["removed"] if c in rare else style.COLORS["neutral"]
        for c in ordered.index
    ]
    ax.barh(ordered.index, ordered.to_numpy(), color=colors)
    ax.set_xscale("log")
    ax.axvline(
        RARE_MAX_CELLS, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH
    )
    ax.tick_params(axis="y", labelsize=style.FONT_SIZE_ANNOT)
    ax.set_xlabel("Cells")
    ax.set_title(
        f"{len(rare)} of {len(sizes)} cell types have <= {RARE_MAX_CELLS} cells"
    )


def exclusive_bound(ax, stats, per_type, sizes, rare, threshold: float) -> None:
    """A cell type holding a fraction f of all cells can lift the overall mean
    of an ADT it alone expresses to at most f times its within-type mean, so
    passing the filter takes a within-type mean of threshold / f. Against that
    requirement, the highest mean any ADT actually reaches in the type, labeled
    with the ADTs the filter removes despite the type expressing them."""
    required = threshold * sizes.sum() / sizes
    highest = per_type.max(axis=1)
    lost = lost_counts(per_type, stats["mean"], threshold)
    order = sizes.sort_values().index
    ax.plot(
        sizes[order],
        required[order],
        color=fc.THRESHOLD_LINE_COLOR,
        ls=":",
        label="Needed by an ADT confined to the type",
    )
    colors = [
        FILTER_COLORS["removed"] if c in rare else style.COLORS["neutral"]
        for c in order
    ]
    ax.scatter(
        sizes[order],
        highest[order],
        s=style.POINT_SIZE_FOREGROUND,
        c=colors,
        label="Highest ADT mean reached in the type",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    texts = [
        ax.text(
            sizes[c],
            highest[c],
            f"{c} ({lost[c]} lost)",
            fontsize=style.FONT_SIZE_ANNOT,
        )
        for c in order
        if c in rare
    ]
    settle_labels(ax, texts, sizes[order].to_numpy(), highest[order].to_numpy())
    ax.set_xlabel("Cells of the type")
    ax.set_ylabel("Mean ADT count")
    ax.legend(loc="lower left")


def best_mean_distribution(ax, stats, per_type, threshold: float) -> None:
    """How the ADTs distribute on the highest mean within any cell type, the
    metric a population-aware filter would threshold in place of the overall
    mean, split by what the overall mean does with them now."""
    highest = per_type.max()
    removed = stats["mean"] < threshold
    bins = np.logspace(np.log10(highest.min()), np.log10(highest.max()), BEST_DIST_BINS)
    ax.hist(
        [highest[~removed], highest[removed]],
        bins=bins,
        stacked=True,
        color=[FILTER_COLORS["retained"], FILTER_COLORS["removed"]],
        label=["Kept by the overall mean", "Removed by the overall mean"],
    )
    ax.set_xscale("log")
    ax.axvline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    ax.set_xlabel("Highest mean within any cell type")
    ax.set_ylabel("ADTs")
    ax.set_title(
        f"At {threshold:g} this metric keeps "
        f"{(highest >= threshold).sum()} of {len(highest)}\nADTs, against "
        f"{(~removed).sum()} on the overall mean"
    )
    ax.legend(loc="upper right")


def highest_vs_overall(
    ax, stats, per_type, cell_types: list[str], scope: str, threshold: float
) -> None:
    """Each ADT's mean over all cells against its highest mean within one of
    `cell_types`: the upper left quadrant is what the filter cannot see."""
    highest = per_type.loc[cell_types].max()
    removed = stats["mean"] < threshold
    missed = removed & (highest >= threshold)
    ax.scatter(
        stats["mean"],
        highest,
        s=style.POINT_SIZE_BACKGROUND,
        c=np.where(removed, FILTER_COLORS["removed"], FILTER_COLORS["retained"]),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    ax.axhline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    labeled = highest[missed].nlargest(LABELED_MISSED).index
    texts = [
        ax.text(
            stats.loc[r, "mean"],
            highest[r],
            f"{r} ({per_type.loc[cell_types, r].idxmax()})",
            fontsize=style.FONT_SIZE_ANNOT,
        )
        for r in labeled
    ]
    settle_labels(ax, texts, stats["mean"].to_numpy(), highest.to_numpy())
    ax.set_xlabel("Mean ADT count over all cells")
    ax.set_ylabel(f"Highest mean within {scope}")
    ax.set_title(
        f"{missed.sum()} of {removed.sum()} removed ADTs clear "
        f"the\nthreshold in {scope}"
    )


def share_limits(*axes) -> None:
    """Puts panels on common axis limits so that they can be read against each
    other."""
    for get, set_ in (("get_xlim", "set_xlim"), ("get_ylim", "set_ylim")):
        limits = [getattr(ax, get)() for ax in axes]
        span = (min(lo for lo, _ in limits), max(hi for _, hi in limits))
        for ax in axes:
            getattr(ax, set_)(span)


def annotation_markers(ax, stats, per_type, sizes, rare, threshold: float) -> None:
    """Hao et al.'s annotation markers for the rare cell types: the mean within
    the type they define, joined to the mean over all cells that the filter
    sees instead."""
    markers = import_annotation_markers()
    rows = [
        (cell_type, marker, per_type.loc[cell_type, marker], stats.loc[marker, "mean"])
        for cell_type in rare
        for marker in sorted(markers.get(cell_type, ()))
        if marker in per_type.columns
    ]
    table = pd.DataFrame(rows, columns=["cell_type", "marker", "within", "overall"])
    order = [c for c in rare if c in set(table["cell_type"])]
    positions = {c: i for i, c in enumerate(order)}

    x = table["cell_type"].map(positions).to_numpy()
    kept = table["overall"] >= threshold
    ax.vlines(
        x,
        table["overall"],
        table["within"],
        color=GLOBAL_MEAN_COLOR,
        lw=style.LINE_WIDTH_THIN,
    )
    ax.scatter(
        x,
        table["within"],
        s=style.POINT_SIZE_FOREGROUND,
        c=np.where(kept, FILTER_COLORS["retained"], FILTER_COLORS["removed"]),
        zorder=3,
    )
    ax.scatter(
        x,
        table["overall"],
        s=style.POINT_SIZE_BACKGROUND,
        color=GLOBAL_MEAN_COLOR,
        zorder=2,
    )
    ax.set_yscale("log")
    ax.axhline(threshold, color=fc.THRESHOLD_LINE_COLOR, ls=":", lw=style.LINE_WIDTH)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c}\n({sizes[c]} cells)" for c in order])
    ax.set_xlim(-MARKER_PANEL_PAD, len(order) - 1 + MARKER_PANEL_PAD)
    ax.set_ylabel("Mean ADT count")
    ax.legend(handles=marker_handles(threshold), loc="lower center", ncol=2)
    texts = [
        ax.text(xi, y, name, fontsize=style.FONT_SIZE_ANNOT)
        for xi, y, name in zip(x, table["within"], table["marker"], strict=True)
    ]
    settle_labels(ax, texts, x, table["within"].to_numpy())


def lost_counts(per_type, overall_means, threshold: float) -> pd.Series:
    """Per cell type, the ADTs whose within-type mean clears the threshold
    while their mean over all cells does not."""
    return ((per_type >= threshold) & (overall_means < threshold)).sum(axis=1)


def settle_labels(ax, texts, x, y) -> None:
    """Spreads point labels apart once the layout they sit in is final."""
    if not texts:
        return
    ax.figure.draw_without_rendering()
    adjust_text(
        texts,
        x=x,
        y=y,
        arrowprops={
            "arrowstyle": "-",
            "lw": style.LINE_WIDTH_THIN,
            "color": GLOBAL_MEAN_COLOR,
        },
        expand=LABEL_EXPAND,
        force_text=LABEL_FORCE,
        ax=ax,
    )


def marker_handles(threshold: float) -> list[Line2D]:
    """Legend for the annotation marker panel's three marks."""
    return [
        Line2D(
            [],
            [],
            color=FILTER_COLORS["retained"],
            marker="o",
            ls="",
            label="Within-type mean, ADT kept",
        ),
        Line2D(
            [],
            [],
            color=FILTER_COLORS["removed"],
            marker="o",
            ls="",
            label="Within-type mean, ADT removed",
        ),
        Line2D(
            [],
            [],
            color=GLOBAL_MEAN_COLOR,
            marker="o",
            ls="",
            label="Mean over all cells",
        ),
        Line2D(
            [],
            [],
            color=fc.THRESHOLD_LINE_COLOR,
            ls=":",
            label=f"Threshold ({threshold:g})",
        ),
    ]
