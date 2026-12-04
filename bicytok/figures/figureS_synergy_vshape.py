"""Supplemental figure: 1D -> 2D selectivity trajectories (V-shape slopegraphs).
Each synergistic pair is two lines converging from its two monospecific (1D)
metrics to its pair (2D) metric, colored and made opaque by synergy gain; blue
marks non-synergistic reference pairs (one arm slopes down: the stronger
receptor cannot be beaten). One panel per representative target cell type,
then the top pairs across all cell types, each at its best cell type.

Panels:
- `treg` (a), `cd4_tem` (b), `cd8_tem` (c), `b_memory` (d), `b_naive` (e): V-shapes
  of every synergistic pair in that target cell type, the 1D dots of every valid
  receptor as context, the top pairs by gain labeled and the best non-synergistic
  reference pairs in blue, with a synergy gain colorbar.
- `global_top` (f): The top pairs by synergy gain across all cell types, each at its
  highest-gain cell type (in brackets), with blue reference pairs of receptors never
  synergistic in any cell type.
"""

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

from . import common, data, style, synergy, top_hits

PANELS = {  # panel name -> target cell type
    "treg": "Treg",
    "cd4_tem": "CD4 TEM",
    "cd8_tem": "CD8 TEM",
    "b_memory": "B memory",
    "b_naive": "B naive",
}
LAYOUT = [["treg", "cd4_tem", "cd8_tem"], ["b_memory", "b_naive", "global_top"]]
HEIGHT = 7.0  # in

N_LABEL = 8  # top synergistic pairs labeled per cell type
N_NONSYN_REF = 3  # non-synergistic reference pairs per cell type
N_PAIRS_SUMMARY = 20  # top pairs in the global summary
N_NONSYN_SUMMARY = 3  # non-synergistic reference pairs in the global summary
MIN_ALPHA, MAX_ALPHA = 0.04, 0.85  # opacity of the lowest / highest gain pairs
CONTEXT_ALPHA = 0.3  # 1D dots of every valid receptor
NONSYN_ALPHA = 0.75
CMAP = colormaps[style.CMAPS["sequential"]]
NONSYN_COLOR = style.COLORS["off_target"]
LABEL_X = 1.04
XLIM = (-0.15, 4.0)  # room for the pair labels inside the axes
XLIM_GLOBAL = (-0.15, 7.0)
COLORBAR_ASPECT = 30


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT)
    pairs, monos = synergy.synergy_pairs()
    scan = data.load_scan(synergy.SCAN)
    partners = {ct: best_partners(scan, ct) for ct in monos}
    labels = {
        panel: cell_type_panel(axd[panel], cell_type, pairs, monos, partners)
        for panel, cell_type in PANELS.items()
    }
    labels["global_top"] = global_panel(
        axd["global_top"], pairs, monos, partners, scan.asym
    )
    for ax in axd.values():
        ax.set_xticks([0, 1], ["1D", "2D"])
        ax.set_ylabel(synergy.COLUMN)
        ax.grid(axis="x", visible=False)
    fig.draw_without_rendering()
    for panel, texts in labels.items():
        top_hits.spread_labels(axd[panel], texts)
    common.label_panels(fig, axd)
    return fig


def best_partners(
    scan: data.Scan, cell_type: str, column: str = synergy.COLUMN
) -> dict[str, tuple[str | None, float]]:
    """Each receptor's best partner (either order for asymmetric scans) and
    their pair metric in `cell_type`, excluding the signal receptor."""
    metric = scan.metrics[column][:, :, scan.cell_types.index(cell_type)]
    pair = (
        np.fmax(metric, metric.T)
        if scan.asym
        else np.where(np.isnan(metric), metric.T, metric)
    )
    signal = np.array(scan.receptors) == data.SIGNAL_RECEPTOR
    np.fill_diagonal(pair, np.nan)
    pair[:, signal] = np.nan
    best = {}
    for i, rec in enumerate(scan.receptors):
        if signal[i] or np.isnan(pair[i]).all():
            best[rec] = (None, np.nan)
        else:
            j = int(np.nanargmax(pair[i]))
            best[rec] = (scan.receptors[j], pair[i, j])
    return best


def cell_type_panel(ax, cell_type, pairs, monos, partners) -> list:
    syn = pairs[(pairs["cell_type"] == cell_type) & pairs["synergistic"]]
    norm = Normalize(vmin=0, vmax=syn["synergy_gain"].max())
    mono = monos[cell_type]
    syn_best = (
        pd.concat(
            [
                syn[["rec1", "pair_metric"]],
                syn[["rec2", "pair_metric"]].rename(columns={"rec2": "rec1"}),
            ]
        )
        .groupby("rec1")["pair_metric"]
        .max()
    )
    context_colors = [
        CMAP(norm(syn_best[r] - m)) if r in syn_best else style.COLORS["neutral"]
        for r, m in mono.items()
    ]
    ax.scatter(
        np.zeros(len(mono)),
        list(mono.values()),
        s=style.POINT_SIZE_BACKGROUND,
        color=context_colors,
        alpha=CONTEXT_ALPHA,
        zorder=1,
        linewidths=0,
    )
    v_shapes(ax, syn, norm)

    def best_pm(rec):
        pm = partners[cell_type][rec][1]
        return -np.inf if np.isnan(pm) else pm

    nonsyn = sorted(set(mono) - set(syn_best.index), key=best_pm, reverse=True)
    texts = []
    for rec in nonsyn[:N_NONSYN_REF]:
        partner, pm = partners[cell_type][rec]
        if partner is not None and not np.isnan(pm) and partner in mono:
            texts.append(
                reference_v(ax, mono[rec], mono[partner], pm, f"{rec} + {partner}")
            )
    texts += [
        label(ax, r["pair_metric"], f"{r['rec1']} + {r['rec2']}")
        for _, r in syn.nlargest(N_LABEL, "synergy_gain").iterrows()
    ]
    gain_colorbar(ax, norm)
    ax.set_xlim(XLIM)
    ax.set_title(cell_type)
    return texts


def global_panel(ax, pairs, monos, partners, asym: bool) -> list:
    """Top pairs by gain across cell types (each at its highest-gain cell type),
    with the best pairs of receptors never synergistic in any cell type."""
    syn = pairs[pairs["synergistic"]]
    r1, r2 = syn["rec1"], syn["rec2"]
    key = (
        r1 + "|" + r2 if asym else r1.where(r1 <= r2, r2) + "|" + r2.where(r1 <= r2, r1)
    )
    top = (
        syn.assign(key=key)
        .sort_values("synergy_gain", ascending=False)
        .drop_duplicates("key")
        .head(N_PAIRS_SUMMARY)
    )
    nonsyn = (
        set().union(*(set(m) for m in monos.values()))
        - set(syn["rec1"])
        - set(syn["rec2"])
    )
    best_mono = [max(m.get(rec, -np.inf) for m in monos.values()) for rec in nonsyn]
    ax.scatter(
        np.zeros(len(best_mono)),
        best_mono,
        s=style.POINT_SIZE_BACKGROUND,
        color=style.COLORS["neutral"],
        alpha=CONTEXT_ALPHA,
        zorder=1,
        linewidths=0,
    )
    norm = Normalize(vmin=0, vmax=top["synergy_gain"].max())
    v_shapes(ax, top, norm)

    texts, nonsyn_best = [], {}  # nonsyn_best: receptor -> best pair over cell types
    for rec in nonsyn:
        for ct, mono in monos.items():
            partner, pm = partners[ct].get(rec, (None, np.nan))
            if rec not in mono or partner not in mono or np.isnan(pm):
                continue
            if rec not in nonsyn_best or pm > nonsyn_best[rec][2]:
                nonsyn_best[rec] = (ct, partner, pm, mono[rec], mono[partner])
    for rec, (ct, partner, pm, m_rec, m_par) in sorted(
        nonsyn_best.items(), key=lambda item: item[1][2], reverse=True
    )[:N_NONSYN_SUMMARY]:
        texts.append(reference_v(ax, m_rec, m_par, pm, f"{rec} + {partner}  [{ct}]"))
    texts += [
        label(ax, r["pair_metric"], f"{r['rec1']} + {r['rec2']}  [{r['cell_type']}]")
        for _, r in top.iterrows()
    ]
    gain_colorbar(ax, norm)
    ax.set_xlim(XLIM_GLOBAL)
    ax.set_title("Top pairs, all cell types")
    return texts


def v_shapes(ax, syn: pd.DataFrame, norm: Normalize) -> None:
    """Both arms of each pair, color and opacity scaled by gain, highest on top."""
    syn = syn.sort_values("synergy_gain")
    gain = np.asarray(norm(syn["synergy_gain"].to_numpy()))
    colors = CMAP(gain)
    colors[:, 3] = MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * gain
    segments = [
        [(0, mono), (1, pm)]
        for m1, m2, pm in zip(
            syn["mono_rec1"], syn["mono_rec2"], syn["pair_metric"], strict=False
        )
        for mono in (m1, m2)
    ]
    ax.add_collection(
        LineCollection(
            segments,
            colors=np.repeat(colors, 2, axis=0),
            linewidths=style.LINE_WIDTH,
            zorder=2,
        )
    )
    ax.scatter(
        np.ones(len(syn)),
        syn["pair_metric"],
        s=style.POINT_SIZE_FOREGROUND,
        c=syn["synergy_gain"],
        cmap=CMAP,
        norm=norm,
        zorder=3,
        linewidths=0,
    )


def reference_v(ax, m_rec: float, m_partner: float, pm: float, text: str):
    for mono in (m_rec, m_partner):
        ax.plot(
            [0, 1],
            [mono, pm],
            color=NONSYN_COLOR,
            lw=style.LINE_WIDTH_AGGREGATE,
            alpha=NONSYN_ALPHA,
            zorder=5,
        )
    ax.scatter(
        [0, 0, 1],
        [m_rec, m_partner, pm],
        s=style.POINT_SIZE_FOREGROUND,
        color=NONSYN_COLOR,
        zorder=6,
        linewidths=0,
    )
    return label(ax, pm, text, color=NONSYN_COLOR)


def label(ax, y: float, text: str, **kwargs):
    """A white-outlined pair label right of the 2D column."""
    return ax.text(
        LABEL_X,
        y,
        text,
        va="center",
        fontsize=style.FONT_SIZE_ANNOT,
        path_effects=[
            pe.withStroke(linewidth=style.LINE_WIDTH_AGGREGATE, foreground="white")
        ],
        **kwargs,
    )


def gain_colorbar(ax, norm: Normalize) -> None:
    cbar = ax.figure.colorbar(
        ScalarMappable(norm=norm, cmap=CMAP),
        ax=ax,
        label="Synergy gain",
        aspect=COLORBAR_ASPECT,
    )
    cbar.locator = MaxNLocator(style.DEFAULT_N_TICKS)
