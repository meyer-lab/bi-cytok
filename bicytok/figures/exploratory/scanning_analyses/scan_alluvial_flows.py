"""
Cross-scan receptor-pair category flow: each two-target pair is labeled by one of
four categories (two binary conditions crossed) under one selectivity scan,
matched by cell type and receptors to the same pair under another scan, and an
alluvial diagram shows how the categories redistribute. Source blocks (top) and
destination blocks (bottom) are sized by pair count and joined by ribbons
colored by source category, so each destination block shows where its pairs
came from.

Figures:
- `copinning`: pairs between four constraint categories (Kx* pinned at its upper
  bound x a target arm at the affinity ceiling), loose (1e-5) -> tight (1e-9) Kx*
  bound, showing where each tight-bound category is pulled from.
- `selgain-flow`: monovalent -> bivalent flow between four selectivity
  (>= SELEC_HIGH_CUTOFF) x gain (log2 gain > 0) quadrants, showing which quadrant
  increased valency pulls each pair into.
- `selgain-pos-flow`: as `selgain-flow`, restricted to pairs gain+ (log2 gain >
  0.01) in either scan, so the small gain+ population isn't diluted by the gain-
  bulk.
- `pin-gain-flow`: monovalent -> bivalent flow between four Kx*-pinning x gain
  quadrants, showing whether pinned, non-synergistic pairs move into the
  non-pinned, synergistic quadrant at higher valency.
- `pin-gain-pinned-flow`: as `pin-gain-flow`, restricted to pairs pinned in
  either scan.
- `copinning-legend`, `selgain-flow-legend`, `pin-gain-flow-legend`: standalone
  category legends, detached so they can be positioned independently; the
  `-pos-` / `-pinned-` variants share their parent flow's legend.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle

from ... import style
from ._scan_common import pair_gains, pair_key, selec_rows

# Scan label: (scan, its Kx* upper bound in log10(M))
SCANS = {
    "Kx* upper bound 1e-5": ("selec", -5.0),
    "Kx* upper bound 1e-9": ("selec_rand42_prot1", -9.0),
    "Bivalent Kx* upper bound 1e-5": ("selec_bival", -5.0),
}
LOOSE, TIGHT, BIVALENT = SCANS

AFFINITY_CEILING = 12.0  # affinity optimization upper bound, log10(M)
AFF_CEIL_EPS = 1e-2  # a target affinity this close to the ceiling is "at" it
PIN_TOL = 1e-2  # a Kx* this close (log10) to its upper bound is "pinned"
SELEC_HIGH_CUTOFF = 0.91
GAIN_HIGH_CUTOFF = 0.0  # log2 gain; 0 is the synergy line
GAIN_POS_CUTOFF = 0.01  # gain cutoff of selgain-pos-flow

# Category names by code 2 * (first condition) + (second condition)
COPINNING_CATS = [
    "Both interior",
    "Aff ceiling only",
    "Kx* pinned only",
    "Doubly pinned",
]
SEL_GAIN_CATS = [
    "Low selectivity, gain-",
    "Low selectivity, gain+",
    "High selectivity, gain-",
    "High selectivity, gain+",
]
PIN_GAIN_CATS = [
    "Non-pinned, gain-",
    "Non-pinned, gain+",
    "Pinned, gain-",
    "Pinned, gain+",
]

RIBBON_ALPHA = 0.45
BLOCK_GAP = 0.015
BLOCK_WIDTH = 0.03
MIN_LABELED_FRACTION = 0.01  # blocks at most this fraction of pairs go unlabeled


def makeFigure():
    pairs = {label: pair_gains(selec_rows(key)) for label, (key, _) in SCANS.items()}

    def pinned(label):
        df, kx_upper = pairs[label], SCANS[label][1]
        return (np.abs(df["Kx_star"] - kx_upper) < PIN_TOL).to_numpy()

    def aff_ceiling(label):
        df = pairs[label]
        top = np.maximum(df["Affinity_Receptor_1"], df["Affinity_Receptor_2"])
        return (top > AFFINITY_CEILING - AFF_CEIL_EPS).to_numpy()

    def gain(label, cutoff=GAIN_HIGH_CUTOFF):
        return (pairs[label]["log2_gain"] > cutoff).to_numpy()

    def selective(label):
        return (pairs[label]["Selectivity"] >= SELEC_HIGH_CUTOFF).to_numpy()

    def cats(label, first, second):
        return pd.DataFrame(
            {"key": pair_key(pairs[label]), "cat": 2 * first + second.astype(int)}
        )

    def gain_pos(m):
        return (m["cat_a"] % 2 == 1) | (m["cat_b"] % 2 == 1)

    def any_pinned(m):
        return (m["cat_a"] >= 2) | (m["cat_b"] >= 2)

    flows = {
        "copinning": (
            LOOSE,
            TIGHT,
            cats(LOOSE, pinned(LOOSE), aff_ceiling(LOOSE)),
            cats(TIGHT, pinned(TIGHT), aff_ceiling(TIGHT)),
            None,
        ),
        "selgain-flow": (
            LOOSE,
            BIVALENT,
            cats(LOOSE, selective(LOOSE), gain(LOOSE)),
            cats(BIVALENT, selective(BIVALENT), gain(BIVALENT)),
            None,
        ),
        "selgain-pos-flow": (
            LOOSE,
            BIVALENT,
            cats(LOOSE, selective(LOOSE), gain(LOOSE, GAIN_POS_CUTOFF)),
            cats(BIVALENT, selective(BIVALENT), gain(BIVALENT, GAIN_POS_CUTOFF)),
            gain_pos,
        ),
        "pin-gain-flow": (
            LOOSE,
            BIVALENT,
            cats(LOOSE, pinned(LOOSE), gain(LOOSE)),
            cats(BIVALENT, pinned(BIVALENT), gain(BIVALENT)),
            None,
        ),
        "pin-gain-pinned-flow": (
            LOOSE,
            BIVALENT,
            cats(LOOSE, pinned(LOOSE), gain(LOOSE)),
            cats(BIVALENT, pinned(BIVALENT), gain(BIVALENT)),
            any_pinned,
        ),
    }
    figs = {}
    for name, (label_a, label_b, cats_a, cats_b, keep) in flows.items():
        figs[name] = flow_figure(transition(cats_a, cats_b, keep), label_a, label_b)
    figs["copinning-legend"] = legend_figure(COPINNING_CATS)
    figs["selgain-flow-legend"] = legend_figure(SEL_GAIN_CATS)
    figs["pin-gain-flow-legend"] = legend_figure(PIN_GAIN_CATS)
    return figs


def transition(cats_a: pd.DataFrame, cats_b: pd.DataFrame, keep=None) -> np.ndarray:
    """Category transition counts [source, destination] of the pairs in both
    scans, optionally restricted to the matched pairs where `keep` is true."""
    matched = cats_a.merge(cats_b, on="key", suffixes=("_a", "_b"))
    if keep is not None:
        matched = matched[keep(matched)]
    cats = range(len(style.CROSSED_CONDITION_COLORS))
    return (
        pd.crosstab(matched["cat_a"], matched["cat_b"])
        .reindex(index=cats, columns=cats, fill_value=0)
        .to_numpy()
    )


def flow_figure(trans: np.ndarray, label_a: str, label_b: str):
    fig, ax = plt.subplots(figsize=style.FIGSIZE["alluvial_flow"], layout="constrained")
    draw_category_flow(ax, trans, style.CROSSED_CONDITION_COLORS)
    ax.text(
        0.5, 1.19, label_a, ha="center", va="bottom", fontsize=style.FONT_SIZE_LABEL
    )
    ax.text(0.5, -0.19, label_b, ha="center", va="top", fontsize=style.FONT_SIZE_LABEL)
    return fig


def legend_figure(cat_names: list[str]):
    handles = [Patch(facecolor=c) for c in style.CROSSED_CONDITION_COLORS]
    return style.standalone_legend_figure(handles, cat_names, ncol=len(cat_names))


def draw_category_flow(ax, trans: np.ndarray, colors: list) -> None:
    """Alluvial flow from source blocks (top) to destination blocks (bottom),
    laid out along x and sized by pair count, with ribbons colored by source
    category."""
    total = trans.sum()
    n_cat = trans.shape[0]
    size_a, size_b = trans.sum(axis=1), trans.sum(axis=0)
    usable = 1 - BLOCK_GAP * (n_cat - 1)

    def block_edges(sizes):
        edges, top = [], 1.0
        for s in sizes:
            height = s / total * usable
            edges.append((top, top - height))
            top -= height + BLOCK_GAP
        return edges

    edges_a, edges_b = block_edges(size_a), block_edges(size_b)
    for edges, y0 in [(edges_a, 1.0), (edges_b, -BLOCK_WIDTH)]:
        for cat, (top, bot) in enumerate(edges):
            ax.add_patch(
                Rectangle(
                    (bot, y0),
                    top - bot,
                    BLOCK_WIDTH,
                    color=colors[cat],
                    ec="white",
                    lw=style.LINE_WIDTH_THIN,
                    zorder=3,
                )
            )

    cursor_a = [top for top, _ in edges_a]
    cursor_b = [top for top, _ in edges_b]
    xs = np.linspace(0, 1, 60)
    ease = (1 - np.cos(np.pi * xs)) / 2
    for a in range(n_cat):
        for b in range(n_cat):
            if trans[a, b] == 0:
                continue
            height = trans[a, b] / total * usable
            l_top, l_bot = cursor_a[a], cursor_a[a] - height
            r_top, r_bot = cursor_b[b], cursor_b[b] - height
            cursor_a[a], cursor_b[b] = l_bot, r_bot
            ax.fill_betweenx(
                1 - xs,
                l_bot + (r_bot - l_bot) * ease,
                l_top + (r_top - l_top) * ease,
                color=colors[a],
                alpha=RIBBON_ALPHA,
                lw=0,
                zorder=1,
            )

    for edges, sizes, y, va in [
        (edges_a, size_a, 1.0 + BLOCK_WIDTH + 0.015, "bottom"),
        (edges_b, size_b, -BLOCK_WIDTH - 0.015, "top"),
    ]:
        for cat, (top, bot) in enumerate(edges):
            if sizes[cat] / total > MIN_LABELED_FRACTION:
                ax.text(
                    (top + bot) / 2,
                    y,
                    f"{sizes[cat] / total * 100:.0f}%",
                    fontsize=style.FONT_SIZE_ANNOT,
                    ha="center",
                    va=va,
                )
    ax.set_xlim(-0.02, 1.09)
    ax.set_ylim(-0.34, 1.34)
    ax.axis("off")
