"""Shared figure style, sized for print: figures are drawn at their final size."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

## Shared rcParams, set in-figure via apply_style() call
FONT_FAMILY = "serif"
FONT_NAME = "Times New Roman"  # should match the font used in Quarto's PDF output (see _quarto.yml)
FONT_SIZE_PANEL_LABEL = 10  # bold panel letters (A, B, ...)
FONT_SIZE_TITLE = 8
FONT_SIZE_LABEL = 8  # axis labels
FONT_SIZE_TICK = 7
FONT_SIZE_LEGEND = 6.5
FONT_SIZE_ANNOT = 6  # in-plot data annotations (heatmap cell labels, point/bar labels)

DEFAULT_N_TICKS = 4  # default tick count per axis; override per-plot via set_tick_count

LINE_WIDTH = 0.75
LINE_WIDTH_THIN = 0.5  # axes spines, ticks, box outlines, marker edges
TICK_LENGTH = 2.5
LINE_WIDTH_AGGREGATE = (
    1.25  # emphasizes summary/aggregate overlays (e.g. "All off-target")
)
GRID_ALPHA = 0.4
GRID_LINESTYLE = "--"

POINT_SIZE_XS = 1  # extra small scatter points (scatters containing entire scan)
POINT_SIZE_BACKGROUND = 3  # bulk / non-emphasized scatter points
POINT_SIZE_FOREGROUND = 12  # highlighted points (outliers, top hits, star markers)

MARKER_SIZE_LINE = 3  # marker diameter (points) for markers on line plots; distinct
# from POINT_SIZE_* above, which are scatter marker *area* (the `s=` kwarg)
MARKER_SIZE_LINE_BACKGROUND = 1.5  # bulk / non-emphasized traces on a multi-line plot
MARKER_SIZE_LINE_FOREGROUND = 2.5  # emphasized aggregate trace (e.g. a "Mean" overlay)

LEGEND_FRAMEALPHA = 0.8
LEGEND_BORDERPAD = 0.3  # padding between legend border and its content (default 0.4)
LEGEND_LABELSPACING = 0.3  # vertical space between entries (default 0.5)
LEGEND_HANDLELENGTH = 1.5  # length of the marker/line handle sample (default 2.0)
LEGEND_HANDLETEXTPAD = 0.5  # space between handle and label text (default 0.8)
LEGEND_BORDERAXESPAD = 0.3  # space between legend and axes edge (default 0.5)


## Shared figure styles, imported and applied in-figure
_MAIN_BLUE = "#1d75bc"
_MAIN_RED = "#f0554f"
_MAIN_ORANGE = "#f7941d"
COLORS = {
    "target": _MAIN_RED,  # target cell type color (raw_1D-hist.qmd, etc.)
    "off_target": _MAIN_BLUE,  # anchor color
    "aggregate": "darkred",  # summary overlay across a group (e.g. "All off-target") in off_targ_breakdown.qmd
    "improved": _MAIN_BLUE,  # 2D metric >= 1D metric (pairing helps) in scan_top_hits_1Dvs2D.qmd
    "declined": _MAIN_RED,  # 2D metric < 1D metric (pairing hurts) in scan_top_hits_1Dvs2D.qmd
    "Treg": _MAIN_BLUE,  # consistent specific cell type colors across figures
    "CD8 T": _MAIN_ORANGE,
    "NK": _MAIN_RED,
    "outlier_neither": "lightgray",  # scan_outliers.qmd: neither metric is high
    "outlier_metric1": _MAIN_BLUE,  # scan_outliers.qmd: metric 1 outlier
    "outlier_metric2": _MAIN_ORANGE,  # scan_outliers.qmd: metric 2 outlier
    "outlier_both": _MAIN_RED,  # scan_outliers.qmd: high on both metrics
    "outlier_user": "#9B5DE5",  # scan_outliers.qmd: user-specified pairs
    "neutral": "lightgray",  # uninteresting / background context points
    "reference_line": "dimgray",  # neutral annotation lines (e.g. a y = x diagonal)
}

# Shared palette for "two binary conditions crossed" categorical breakdowns, used by
# scan_outliers.qmd and scan_alluvial_flows.qmd
CROSSED_CONDITION_COLORS = [
    COLORS["outlier_neither"],
    COLORS["outlier_metric1"],
    COLORS["outlier_metric2"],
    COLORS["outlier_both"],
]

CMAPS = {
    "sequential": "Reds",  # magnitude-only heatmap data (e.g. optimal metric value)
    "categorical": "tab10",  # qualitative palette for <=10 subgroups
    "categorical_large": "tab20",  # qualitative palette for >10 subgroups
}

MM = 1 / 25.4  # inches per millimeter
FIGURE_WIDTH_SINGLE = 87 * MM  # one manuscript column
FIGURE_WIDTH_DOUBLE = 180 * MM  # full page width
FIGURE_HEIGHT_MAX = 7.2  # in; leaves room for a caption on a letter page
SAVE_DPI = 300  # raster output (PNG)

# Standalone panel sizes (exploratory figures); composed figures size panels by layout
FIGSIZE = {
    "single_panel": (2.25, 1.8),  # rectangular panel (histograms, barplots, etc.)
    "square_scatter": (1.8, 1.8),  # small square panel (scatterplots, etc.)
    "joint_grid": (
        2.25,
        1.8,
    ),  # 2D joint distribution + marginal histograms (raw_2D-hist.qmd)
    "square_heatmap": (2.7, 2.7),  # large square panel (heatmaps, etc.)
    "alluvial_flow": (
        3.15,
        1.35,
    ),  # category-transition alluvial, source-top/destination-bottom (scan_alluvial_flows.qmd)
}

# Adjusts size of ax with colorbar to remain square. Call in-figure with
# fig.colorbar(fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD) and
# FIGSIZE["square_scatter_with_colorbar"]
COLORBAR_FRACTION = 0.25
COLORBAR_PAD = 0.05
FIGSIZE["square_scatter_with_colorbar"] = (
    FIGSIZE["square_scatter"][0] / (1 - COLORBAR_FRACTION - COLORBAR_PAD),
    FIGSIZE["square_scatter"][1],
)

# CITE-seq CellType2 annotation values, fixed here so a given cell type always gets
# the same color everywhere it's plotted
CELL_TYPES = [
    "ASDC",
    "B intermediate",
    "B memory",
    "B naive",
    "CD14 Mono",
    "CD16 Mono",
    "CD4 CTL",
    "CD4 Naive",
    "CD4 Proliferating",
    "CD4 TCM",
    "CD4 TEM",
    "CD8 Naive",
    "CD8 Proliferating",
    "CD8 TCM",
    "CD8 TEM",
    "Doublet",
    "Eryth",
    "HSPC",
    "ILC",
    "MAIT",
    "NK",
    "NK Proliferating",
    "NK_CD56bright",
    "Plasmablast",
    "Platelet",
    "Treg",
    "cDC1",
    "cDC2",
    "dnT",
    "gdT",
    "pDC",
]


## Helper functions
def gridspec_marginal_spacing(
    fig_width: float,
    fig_height: float,
    grid_bounds: tuple[float, float, float, float],
    n_rows: int,
    n_cols: int,
    gap_inches: float,
) -> tuple[float, float]:
    """
    Returns (hspace, wspace) for a 2D-joint-plus-marginals GridSpec such that
    the physical gap between the main panel and each marginal is the same in
    both directions. Matplotlib's hspace/wspace are fractions of the average
    row/column size, not of a shared physical unit, so equal hspace/wspace
    values (or a square figure's worth of intuition) produce visibly unequal
    gaps whenever the figure or the grid's row/column ratios aren't square.

    :param grid_bounds: (left, right, top, bottom) figure-fraction bounds passed to GridSpec
    :param gap_inches: desired physical gap between the main panel and each marginal
    :return: (hspace, wspace) to pass to GridSpec
    """
    left, right, top, bottom = grid_bounds
    tot_width = right - left
    tot_height = top - bottom

    def space_for_gap(gap: float, fig_dim: float, tot_frac: float, n: int) -> float:
        gap_frac = gap / fig_dim
        return gap_frac * n / (tot_frac - gap_frac * (n - 1))

    hspace = space_for_gap(gap_inches, fig_height, tot_height, n_rows)
    wspace = space_for_gap(gap_inches, fig_width, tot_width, n_cols)
    return hspace, wspace


def set_tick_count(
    ax,
    n_x: int | None = DEFAULT_N_TICKS,
    n_y: int | None = DEFAULT_N_TICKS,
) -> None:
    """
    Caps the number of ticks on each axis via MaxNLocator, which rounds to "nice"
    values (1, 2, 5, 10, ...) rather than forcing an exact count.

    :param ax: Axes to apply tick locators to
    :param n_x: Max ticks on the x-axis, or None to leave matplotlib's default
    :param n_y: Max ticks on the y-axis, or None to leave matplotlib's default
    """
    if n_x is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n_x))
    if n_y is not None:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=n_y))


def categorical_colors(n: int, cmap_name: str = CMAPS["categorical"]) -> list:
    """
    Returns n distinct qualitative colors for identifying arbitrary subgroups
    (e.g. individual off-target cell types, cell types in a scan comparison).

    :param n: Number of distinct colors needed
    :param cmap_name: Name of a qualitative matplotlib colormap to sample
    :return: List of n RGBA color tuples
    """
    cmap = plt.colormaps.get_cmap(cmap_name).resampled(n)
    return [cmap(i) for i in range(n)]


def discrete_categorical_colors(n: int, cmap_names: list[str]) -> list:
    """
    Returns n distinct qualitative colors by concatenating the *discrete* entries
    of one or more qualitative colormaps, without interpolating between entries
    the way `categorical_colors`' `resampled(n)` does.

    Interpolating a 20-color map down to, say, 12 categories blends adjacent
    entries into new in-between colors that can look muddier and less distinct
    than the original discrete set. Concatenating whole discrete palettes (e.g.
    tab20 + tab20b + tab20c) avoids that, at the cost of needing enough total
    entries across the given maps to cover n.

    :param n: Number of distinct colors needed
    :param cmap_names: Qualitative matplotlib colormaps to concatenate, in order
    :return: List of n RGBA color tuples
    """
    colors = [c for name in cmap_names for c in plt.colormaps.get_cmap(name).colors]
    assert len(colors) >= n, (
        f"Only {len(colors)} discrete colors available across {cmap_names}, need {n}"
    )
    return colors[:n]


# Canonical cell-type -> color mapping, built once from the fixed CELL_TYPES list above.
CELL_TYPE_COLORS = dict(
    zip(
        CELL_TYPES,
        discrete_categorical_colors(len(CELL_TYPES), ["tab10", "tab20", "tab20b"]),
        strict=True,
    )
)


def standalone_legend_figure(
    handles: list, labels: list[str], ncol: int = 1, **legend_kwargs
):
    """
    Builds a Figure containing only a legend (its Axes hidden, not removed),
    sized to exactly the legend's own rendered extent.

    For layouts where one legend is shared across several subpanels rather than
    repeated in each (so it can be positioned independently, e.g. in Illustrator).

    Two implementation notes, both load-bearing:
    - The crop is done by resizing the Figure itself, not via
      `savefig(bbox_inches="tight")`: Quarto/Jupyter's inline display capture only
      reads `InlineBackend.print_figure_kwargs` once at kernel startup, so a
      mid-notebook `%config` change to request a tight bbox never takes effect.
    - The Axes is hidden (`set_axis_off`), not omitted: IPython's figure display
      silently produces no output at all for a Figure with zero Axes and zero
      Figure-level lines, so at least one (even if invisible) Axes must remain.

    :param handles: legend handles (e.g. Line2D proxies), one per category
    :param labels: legend label text, matched positionally to handles
    :param ncol: number of columns to arrange entries into (matplotlib fills
        columns top-to-bottom, so row count follows as ceil(len(handles) / ncol));
        default 1 keeps the original single-column layout
    :param legend_kwargs: forwarded to Axes.legend (e.g. title)
    :return: Figure containing only the legend, resized to its content
    """
    fig, ax = plt.subplots()
    ax.set_axis_off()
    ax.set_position([0, 0, 1, 1])
    legend = ax.legend(
        handles=handles, labels=labels, loc="center", ncol=ncol, **legend_kwargs
    )
    fig.canvas.draw()  # force a render pass so the legend's extent is known
    bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.set_size_inches(bbox.width, bbox.height)
    ax.set_position([0, 0, 1, 1])  # re-fill the resized canvas; recenters the legend
    return fig


def apply_style() -> None:
    """
    Applies shared rcParams so figures intended for publication/posters share a
    common font, size hierarchy, line width, legend style, and grid style.
    """
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            f"font.{FONT_FAMILY}": [FONT_NAME],
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",  # Times-like math text (exponents, subscripts)
            "axes.titlesize": FONT_SIZE_TITLE,
            "axes.labelsize": FONT_SIZE_LABEL,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_LEGEND,
            "legend.title_fontsize": FONT_SIZE_LEGEND,
            "legend.framealpha": LEGEND_FRAMEALPHA,
            "legend.borderpad": LEGEND_BORDERPAD,
            "legend.labelspacing": LEGEND_LABELSPACING,
            "legend.handlelength": LEGEND_HANDLELENGTH,
            "legend.handletextpad": LEGEND_HANDLETEXTPAD,
            "legend.borderaxespad": LEGEND_BORDERAXESPAD,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE_LINE,
            "axes.linewidth": LINE_WIDTH_THIN,
            "xtick.major.width": LINE_WIDTH_THIN,
            "ytick.major.width": LINE_WIDTH_THIN,
            "xtick.minor.width": LINE_WIDTH_THIN,
            "ytick.minor.width": LINE_WIDTH_THIN,
            "xtick.major.size": TICK_LENGTH,
            "ytick.major.size": TICK_LENGTH,
            "xtick.minor.size": TICK_LENGTH / 2,
            "ytick.minor.size": TICK_LENGTH / 2,
            "grid.linewidth": LINE_WIDTH_THIN,
            "patch.linewidth": LINE_WIDTH_THIN,
            "boxplot.flierprops.markersize": MARKER_SIZE_LINE_BACKGROUND,
            "savefig.dpi": SAVE_DPI,
            "axes.grid": True,
            "grid.alpha": GRID_ALPHA,
            "grid.linestyle": GRID_LINESTYLE,
        }
    )
