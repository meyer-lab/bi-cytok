"""
Optimal binding-model parameters across selectivity scans: Kx*, the three
monomer affinities, selectivity and the selectivity gain (synergy: selectivity /
the better constituent's monospecific selectivity), and how their distributions
shift with the Kx* upper bound. Began as why a loose Kx* bound (1e-5) gives
widespread synergy and a tight one (1e-9) little (see scan_synergy); category
flows between scans are in scan_alluvial_flows.

Figures:
- `sel-vs-kx-loose`: selectivity vs optimal log10(Kx*), 1e-5 bound scan, colored
  by cell type; shares its y-axis range with `sel-vs-targ1aff-loose`.
- `sel-vs-targ1aff-loose`: selectivity vs target 1 affinity, 1e-5 bound scan,
  colored by cell type.
- `gain-vs-sel-loose` / `gain-vs-sel-loose-log`: log2 selectivity gain vs
  selectivity, 1e-5 bound scan, linear and log y-axis.
- `gain-vs-sel-bivalent` / `gain-vs-sel-mixedval`: log2 selectivity gain vs
  selectivity (log y-axis), bivalent / mixed-valency scans, each colored by its
  own gain.
- `sel-vs-kx-gain-<loose|bivalent|mixedval>`: selectivity vs optimal log10(Kx*),
  colored by log2 gain, for the 1e-5 bound, bivalent and mixed-valency scans.
- `celltype-legend`: shared legend for the cell-type-colored panels above.
- `kxstar-dist`: overlaid histograms of optimal log10(Kx*) over `ACTIVE_SCANS`,
  with each scan's upper bound marked and the fraction of pairs pinned at it.
- `affinity-dist`: overlaid histograms of optimal affinity, one subpanel per
  receptor; diagonal pairs excluded, since their second target has valency 0 and
  is never optimized.
- `selectivity-dist`: overlaid log-count histograms of optimal selectivity.
- `gain-dist`: overlaid log-count histogram of per-pair log2 selectivity gain
  (log2 gain > 0 marks synergy).
- `scatter-grid` (reference/diagnostic): `GRID_COMPARISON_KEYS` (rows) x
  `ACTIVE_SCANS` (columns), all pairs in gray with pairs synergistic in each
  scan's `gain_ref` scan colored by that gain, so the tight-bound column shows
  where the loose bound's synergistic pairs are trapped when Kx* is capped.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from ... import style
from ._scan_common import pair_gains, pair_key, selec_rows

# Scan label: scan, Kx* upper bound (log10(M)), and the scan (by label) whose
# per-pair gain colors its points: itself, or another scan's gain mapped onto
# these pairs
SCANS = {
    "Kx* upper bound 1e-5": dict(
        key="selec", kx_upper=-5.0, gain_ref="Kx* upper bound 1e-5"
    ),
    "Kx* upper bound 1e-9": dict(
        key="selec_rand42_prot1", kx_upper=-9.0, gain_ref="Kx* upper bound 1e-5"
    ),
    "Bivalent Kx* upper bound 1e-5": dict(
        key="selec_bival", kx_upper=-5.0, gain_ref="Bivalent Kx* upper bound 1e-5"
    ),
    "Mixed Valency Kx* upper bound 1e-5": dict(
        key="selec_mixval",
        kx_upper=-5.0,
        gain_ref="Mixed Valency Kx* upper bound 1e-5",
    ),
}
SCAN_COLORS = dict(zip(SCANS, style.categorical_colors(len(SCANS)), strict=True))
# Scans in the histograms and the scatter grid
ACTIVE_SCANS = [
    "Kx* upper bound 1e-5",
    "Kx* upper bound 1e-9",
    "Bivalent Kx* upper bound 1e-5",
]

# Display ranges: affinity (log10(M)) padded from the (6, 12) optimization
# bounds so points at a bound aren't clipped; selectivity above the ~0.5 floor
AFFINITY_BOUNDS = (5.9, 12.1)
SELEC_BOUNDS = (0.47, 1.02)
# Receptor role: (CSV affinity column, short name, title)
RECEPTORS = [
    ("Affinity_Receptor_0", "sig_aff", "Signal receptor"),
    ("Affinity_Receptor_1", "targ1_aff", "Target receptor 1"),
    ("Affinity_Receptor_2", "targ2_aff", "Target receptor 2"),
]
PIN_TOL = 1e-2  # Kx* within this (log10) of its bound counts as pinned
SELEC_FLOOR = 0.505  # selectivity at/below this is effectively none
GAIN_COLOR_MAX = 0.15  # log2 gain at which the synergy color saturates
LOG_Y_GAIN_FLOOR = 1e-5  # log-y lower limit, clipping near-zero-gain points
KX_BINS_STEP = 0.2
AFF_BINS_STEP = 0.2
N_SEL_BINS = 60
N_GAIN_BINS = 70
HIST_ALPHA = 0.55
PIN_LABEL_STEP = 0.1  # vertical offset between scans' "at bound" labels
GRID_PANEL_SIZE = (2.0, 1.5)  # in

KX_LABEL = r"Optimal log$_{10}$(K$_{x}$*)"
GAIN_LABEL = r"log$_{2}$ selectivity gain"
SELEC_LABEL = "Binding model selectivity"


def _shape(x, y, xlabel, ylabel, *, xlim=None, ylim=None, xrefs=(), yrefs=(), kx=False):
    """A comparison: per-pair arrays `x`, `y` (keys of `pair_arrays`), gray
    reference lines `xrefs`/`yrefs`, and the scan's Kx* bound if `kx`."""
    return dict(
        x=x,
        y=y,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=xlim,
        ylim=ylim,
        xrefs=xrefs,
        yrefs=yrefs,
        kx=kx,
    )


COMPARISON_SHAPES = {
    "sel_vs_kx": _shape("kx", "sel", KX_LABEL, SELEC_LABEL, yrefs=(0.5,), kx=True),
    "gain_vs_sel": _shape(
        "sel",
        "log2_gain",
        SELEC_LABEL,
        GAIN_LABEL,
        xrefs=(SELEC_FLOOR,),
        yrefs=(0.0,),
    ),
}
for _, _name, _title in RECEPTORS:
    _label = rf"{_title} K$_{{a}}$ (log$_{{10}}$(M))"
    COMPARISON_SHAPES[f"{_name}_vs_kx"] = _shape(
        "kx", _name, KX_LABEL, _label, ylim=AFFINITY_BOUNDS, kx=True
    )
    COMPARISON_SHAPES[f"{_name}_vs_sel"] = _shape(
        "sel",
        _name,
        SELEC_LABEL,
        _label,
        xrefs=(SELEC_FLOOR,),
        xlim=SELEC_BOUNDS,
        ylim=AFFINITY_BOUNDS,
        kx=True,
    )
# Single-panel only: y fixed to SELEC_BOUNDS to match sel_vs_targ1_aff side by side
COMPARISON_SHAPES["sel_vs_kx_loose"] = {
    **COMPARISON_SHAPES["sel_vs_kx"],
    "ylim": SELEC_BOUNDS,
}
COMPARISON_SHAPES["sel_vs_targ1_aff"] = _shape(
    "targ1_aff",
    "sel",
    r"Target receptor K$_{a}$ (log$_{10}$(M))",
    SELEC_LABEL,
    xlim=AFFINITY_BOUNDS,
    ylim=SELEC_BOUNDS,
    yrefs=(0.5,),
)
GRID_COMPARISON_KEYS = [
    "sel_vs_kx",
    "sig_aff_vs_kx",
    "targ1_aff_vs_kx",
    "targ2_aff_vs_kx",
    "gain_vs_sel",
    "sig_aff_vs_sel",
    "targ1_aff_vs_sel",
    "targ2_aff_vs_sel",
]

# Single panels: comparison shape, scan label, color_by "gain" or "cell_type"
SPECIFIC_ANALYSES = {
    "sel-vs-kx-loose": ("sel_vs_kx_loose", "Kx* upper bound 1e-5", "cell_type"),
    "sel-vs-targ1aff-loose": (
        "sel_vs_targ1_aff",
        "Kx* upper bound 1e-5",
        "cell_type",
    ),
    "gain-vs-sel-loose": ("gain_vs_sel", "Kx* upper bound 1e-5", "gain"),
    "gain-vs-sel-loose-log": ("gain_vs_sel", "Kx* upper bound 1e-5", "gain"),
    "gain-vs-sel-bivalent": ("gain_vs_sel", "Bivalent Kx* upper bound 1e-5", "gain"),
    "gain-vs-sel-mixedval": (
        "gain_vs_sel",
        "Mixed Valency Kx* upper bound 1e-5",
        "gain",
    ),
    "sel-vs-kx-gain-loose": ("sel_vs_kx", "Kx* upper bound 1e-5", "gain"),
    "sel-vs-kx-gain-bivalent": ("sel_vs_kx", "Bivalent Kx* upper bound 1e-5", "gain"),
    "sel-vs-kx-gain-mixedval": (
        "sel_vs_kx",
        "Mixed Valency Kx* upper bound 1e-5",
        "gain",
    ),
}
LOG_Y_ANALYSES = {
    "gain-vs-sel-loose-log",
    "gain-vs-sel-bivalent",
    "gain-vs-sel-mixedval",
}

GAIN_NORM = Normalize(vmin=0, vmax=GAIN_COLOR_MAX)


def makeFigure():
    rows = {label: selec_rows(s["key"]) for label, s in SCANS.items()}
    pairs = {label: pair_gains(df) for label, df in rows.items()}
    gain_colors = reference_gains(pairs)

    figs = {
        name: specific_panel(name, pairs, gain_colors) for name in SPECIFIC_ANALYSES
    }
    figs["celltype-legend"] = celltype_legend(pairs)

    active = {label: rows[label] for label in ACTIVE_SCANS}
    kx = {label: df["Kx_star"].to_numpy() for label, df in active.items()}
    all_kx = np.concatenate(list(kx.values()))
    figs["kxstar-dist"] = histogram_figure(
        kx,
        np.arange(
            np.floor(all_kx.min()), np.ceil(all_kx.max()) + KX_BINS_STEP, KX_BINS_STEP
        ),
        "Optimal log10(Kx*)",
        "Number of pairs",
        bounds=True,
    )
    figs["affinity-dist"] = affinity_histograms(active)
    sel = {label: df["Selectivity"].to_numpy() for label, df in active.items()}
    sel_bins = np.linspace(np.concatenate(list(sel.values())).min(), 1.0, N_SEL_BINS)
    figs["selectivity-dist"] = histogram_figure(
        sel,
        sel_bins,
        "Optimal selectivity, targ / (targ + off-targ)",
        "Number of pairs (log scale)",
        ref_lines=(0.5,),
        logy=True,
    )
    gain = {label: pairs[label]["log2_gain"].to_numpy() for label in ACTIVE_SCANS}
    all_gain = np.concatenate(list(gain.values()))
    figs["gain-dist"] = histogram_figure(
        gain,
        np.linspace(all_gain.min(), all_gain.max(), N_GAIN_BINS),
        GAIN_LABEL,
        "Number of pairs (log scale)",
        ref_lines=(0.0,),
        logy=True,
    )
    figs["scatter-grid"] = scatter_grid(pairs, gain_colors)
    return figs


def reference_gains(pairs: dict) -> dict:
    """Each scan's per-pair log2 gain from its `gain_ref` scan: its own, or
    another scan's matched by pair (NaN where that scan lacks the pair)."""
    colors = {}
    for label, scan in SCANS.items():
        if scan["gain_ref"] == label:
            colors[label] = pairs[label]["log2_gain"].to_numpy()
            continue
        ref = pairs[scan["gain_ref"]]
        ref_gain = pd.Series(ref["log2_gain"].to_numpy(), index=pair_key(ref))
        assert ref_gain.index.is_unique, f"Duplicate pair keys in {scan['gain_ref']!r}."
        colors[label] = ref_gain.reindex(pair_key(pairs[label])).to_numpy()
    return colors


def pair_arrays(df: pd.DataFrame) -> dict:
    return {
        "kx": df["Kx_star"].to_numpy(),
        "sel": df["Selectivity"].to_numpy(),
        "log2_gain": df["log2_gain"].to_numpy(),
        **{name: df[column].to_numpy() for column, name, _ in RECEPTORS},
    }


def specific_panel(name: str, pairs: dict, gain_colors: dict):
    """A `SPECIFIC_ANALYSES` panel: gain-colored panels get a colorbar, sized
    so the plot area matches a square scatter."""
    shape, label, color_by = SPECIFIC_ANALYSES[name]
    by_gain = color_by == "gain"
    fig, ax = plt.subplots(
        figsize=style.FIGSIZE[
            "square_scatter_with_colorbar" if by_gain else "square_scatter"
        ],
        layout="constrained",
    )
    colors = gain_colors[label] if by_gain else pairs[label]["Cell_Type"].to_numpy()
    mappable = comparison_panel(
        ax, COMPARISON_SHAPES[shape], label, pairs[label], colors, by_gain
    )
    ax.set_xlabel(COMPARISON_SHAPES[shape]["xlabel"])
    ax.set_ylabel(COMPARISON_SHAPES[shape]["ylabel"])
    if name in LOG_Y_ANALYSES:
        ax.set_yscale("log")
        ax.set_ylim(bottom=LOG_Y_GAIN_FLOOR)
    if by_gain:
        fig.colorbar(
            mappable,
            ax=ax,
            label=GAIN_LABEL,
            fraction=style.COLORBAR_FRACTION,
            pad=style.COLORBAR_PAD,
        )
    style.set_tick_count(ax, 3, None)
    return fig


def comparison_panel(
    ax, shape: dict, label: str, df: pd.DataFrame, colors, by_gain: bool
):
    """Draw one comparison for one scan: points colored by gain (`colors` =
    log2 gain; returns the colorbar mappable) or by cell type (`colors` =
    cell types)."""
    arrays = pair_arrays(df)
    x, y = arrays[shape["x"]], arrays[shape["y"]]
    mappable = (
        gain_points(ax, x, y, colors) if by_gain else celltype_points(ax, x, y, colors)
    )
    for v in shape["xrefs"]:
        ax.axvline(v, color=style.COLORS["reference_line"], ls=":", zorder=3)
    for v in shape["yrefs"]:
        ax.axhline(v, color=style.COLORS["reference_line"], ls=":", zorder=3)
    if shape["kx"]:
        ax.axvline(
            SCANS[label]["kx_upper"],
            color=style.COLORS["reference_line"],
            ls="--",
            zorder=3,
            alpha=0.5,
        )
    if shape["xlim"] is not None:
        ax.set_xlim(*shape["xlim"])
    if shape["ylim"] is not None:
        ax.set_ylim(*shape["ylim"])
    return mappable


def gain_points(ax, x, y, gain):
    """Gray cloud of all pairs, with the synergistic ones (gain > 0; NaN stays
    gray) colored by gain, strongest drawn last."""
    ax.scatter(
        x,
        y,
        s=style.POINT_SIZE_XS,
        alpha=0.4,
        color=style.COLORS["neutral"],
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    synergistic = gain > 0
    order = np.argsort(gain[synergistic])
    return ax.scatter(
        x[synergistic][order],
        y[synergistic][order],
        c=gain[synergistic][order],
        cmap=style.CMAPS["sequential"],
        norm=GAIN_NORM,
        s=style.POINT_SIZE_BACKGROUND,
        alpha=0.9,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )


def celltype_points(ax, x, y, cell_types):
    """Pairs colored by cell type, in shuffled order so no type dominates."""
    perm = np.random.default_rng(0).permutation(len(x))
    ax.scatter(
        x[perm],
        y[perm],
        c=np.array([style.CELL_TYPE_COLORS[c] for c in cell_types])[perm],
        s=style.POINT_SIZE_BACKGROUND,
        alpha=0.6,
        linewidths=0,
        rasterized=True,
    )


def celltype_legend(pairs: dict):
    cell_types = sorted(
        set().union(*(df["Cell_Type"].unique() for df in pairs.values())),
        key=style.CELL_TYPES.index,
    )
    handles = [
        Line2D([], [], marker="o", ls="None", color=style.CELL_TYPE_COLORS[c])
        for c in cell_types
    ]
    return style.standalone_legend_figure(
        handles, cell_types, ncol=2, title="Cell type"
    )


def histogram_figure(values: dict, bins, xlabel, ylabel, **kwargs):
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    overlay_hist(ax, values, bins, **kwargs)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False)
    return fig


def affinity_histograms(active: dict):
    """Affinity histograms per receptor, diagonal (rec == rec) pairs excluded."""
    off_diag = {
        label: df[df["Receptor_1"] != df["Receptor_2"]] for label, df in active.items()
    }
    bins = np.arange(
        AFFINITY_BOUNDS[0], AFFINITY_BOUNDS[1] + AFF_BINS_STEP, AFF_BINS_STEP
    )
    fig, axes = plt.subplots(
        1,
        len(RECEPTORS),
        figsize=(style.FIGURE_WIDTH_DOUBLE, style.FIGSIZE["single_panel"][1]),
        sharey=True,
        layout="constrained",
    )
    for ax, (column, _, title) in zip(axes, RECEPTORS, strict=True):
        overlay_hist(
            ax,
            {label: df[column].to_numpy() for label, df in off_diag.items()},
            bins,
            ref_lines=AFFINITY_BOUNDS,
        )
        ax.set_title(title)
        ax.set_xlim(*AFFINITY_BOUNDS)
        ax.set_xlabel("Optimal affinity, log10(M)")
    axes[0].set_ylabel("Number of pairs")
    axes[0].legend(loc="upper right")
    return fig


def overlay_hist(ax, values: dict, bins, bounds=False, ref_lines=(), logy=False):
    """Overlaid per-scan histograms, with gray reference lines and, if
    `bounds`, each scan's Kx* bound labeled with the fraction pinned at it."""
    for label, vals in values.items():
        ax.hist(
            vals, bins=bins, alpha=HIST_ALPHA, color=SCAN_COLORS[label], label=label
        )
    if logy:
        ax.set_yscale("log")
    for x in ref_lines:
        ax.axvline(x, color=style.COLORS["reference_line"], ls=":", zorder=2)
    if not bounds:
        return
    y_top = ax.get_ylim()[1]
    for n, (label, vals) in enumerate(values.items()):
        bound = SCANS[label]["kx_upper"]
        ax.axvline(
            bound,
            color=SCAN_COLORS[label],
            ls="--",
            lw=style.LINE_WIDTH_AGGREGATE,
            zorder=3,
        )
        near_right = bound > bins[0] + 0.8 * (bins[-1] - bins[0])
        ax.text(
            bound + (-0.1 if near_right else 0.1),
            y_top * (0.92 - PIN_LABEL_STEP * n),
            f"{np.mean(np.abs(vals - bound) < PIN_TOL):.0%} at bound",
            color=SCAN_COLORS[label],
            fontsize=style.FONT_SIZE_ANNOT,
            ha="right" if near_right else "left",
            va="top",
        )


def scatter_grid(pairs: dict, gain_colors: dict):
    """`GRID_COMPARISON_KEYS` (rows) x `ACTIVE_SCANS` (columns), gain-colored,
    axis ranges shared along each row."""
    fig, axes = plt.subplots(
        len(GRID_COMPARISON_KEYS),
        len(ACTIVE_SCANS),
        figsize=(
            GRID_PANEL_SIZE[0] * len(ACTIVE_SCANS),
            GRID_PANEL_SIZE[1] * len(GRID_COMPARISON_KEYS),
        ),
        squeeze=False,
        layout="constrained",
    )
    for c, label in enumerate(ACTIVE_SCANS):
        for r, key in enumerate(GRID_COMPARISON_KEYS):
            shape, ax = COMPARISON_SHAPES[key], axes[r, c]
            mappable = comparison_panel(
                ax, shape, label, pairs[label], gain_colors[label], True
            )
            if r == 0:
                ax.set_title(label)
            if c == 0:
                ax.set_ylabel(shape["ylabel"])
            ax.set_xlabel(shape["xlabel"])
    for row in axes:
        xlims, ylims = zip(*((a.get_xlim(), a.get_ylim()) for a in row), strict=True)
        for a in row:
            a.set_xlim(min(x[0] for x in xlims), max(x[1] for x in xlims))
            a.set_ylim(min(y[0] for y in ylims), max(y[1] for y in ylims))
    fig.colorbar(
        mappable,
        ax=axes.ravel().tolist(),
        label="log2 selectivity gain, reference scan (gray = none)",
        fraction=0.03,
        pad=0.02,
    )
    return fig
