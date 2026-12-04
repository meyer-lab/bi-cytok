"""Maximum single-receptor (1D) vs receptor-pair (2D) metric per target cell
type. The low (fixed bivalent) and high (fixed tetravalent) valency scatters are
Figures 3b and 4b, and their log2(2D/1D) gain bars the top_hits_gain
supplements.

Figures:
- `top_hits_1d_2d_mixval`: scatter, max 1D vs max 2D selectivity per cell type,
  mixed-valency scan.
- `slope_lowval` / `slope_highval` (diagnostic): connected strip plot per cell
  type, max 1D -> max 2D selectivity, low / high valency scan.
- `weak_singlet_prevalence`: for selectivity, KL divergence and EMD, each point is
  the weaker member's 1D percentile (1 = best singlet) for one of a cell type's
  top TOP_K_PAIRS pairs, pooled across cell types; percentiles near 1 mean top
  pairs are the top singlets recombined, a spread toward 0 means pairing
  recruits receptors that are mediocre alone.

Prints: per metric, the share of weak (below-median) singlets among top pairs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ... import data, jaccard, style, top_hits

DIST_SCAN = "dist"
SELEC_SCAN = "selec"
TOP_K_PAIRS = 5  # top pairs (by 2D value) examined per cell type
MIN_CANDIDATES = 15  # cell types need at least this many valid receptor candidates
WEAK_PERCENTILE_THRESHOLD = 0.5  # "weak" singlet: below-median percentile
SLOPE_WIDTH = 3.2  # in
SLOPE_HEIGHT_PER_CELL_TYPE = 0.14  # in
SLOPE_X_LIM = (-0.7, 1.7)
SLOPE_LABEL_OFFSET = 0.06
JITTER = 0.18
POINT_ALPHA = 0.4


def makeFigure():
    figs = {}
    fig, ax = plt.subplots(
        figsize=style.FIGSIZE["square_heatmap"], layout="constrained"
    )
    top_hits.top_hits_scatter(ax, top_hits.top_hits_df(top_hits.MIXVAL_SCAN))
    figs["top_hits_1d_2d_mixval"] = fig
    for name, scan in (
        ("lowval", top_hits.LOWVAL_SCAN),
        ("highval", top_hits.HIGHVAL_SCAN),
    ):
        figs[f"slope_{name}"] = slope_chart(top_hits.top_hits_df(scan))

    selec = data.load_scan(SELEC_SCAN)
    dist = data.load_scan(DIST_SCAN)
    weak = pd.concat(
        [
            weak_singlet_prevalence(selec, "Selectivity"),
            weak_singlet_prevalence(dist, "KL_Divergence"),
            weak_singlet_prevalence(dist, "EMD"),
        ],
        ignore_index=True,
    )
    print(
        f"\nPrevalence of weak singlets in top-{TOP_K_PAIRS} pairs "
        f"(weaker member below the {WEAK_PERCENTILE_THRESHOLD:.0%} percentile):"
    )
    for name, sub in weak.groupby("comparison", sort=False)["weak_percentile"]:
        print(
            f"  {name:15s}  {(sub < WEAK_PERCENTILE_THRESHOLD).mean() * 100:5.1f}%  "
            f"(median percentile: {sub.median():.2f}, n={len(sub)})"
        )
    figs["weak_singlet_prevalence"] = weak_singlet_box(weak)
    return figs


def slope_chart(df: pd.DataFrame):
    """1D -> 2D max metric per cell type, labeled on both sides."""
    fig, ax = plt.subplots(
        figsize=(
            SLOPE_WIDTH,
            max(style.FIGSIZE["single_panel"][1], len(df) * SLOPE_HEIGHT_PER_CELL_TYPE),
        ),
        layout="constrained",
    )
    left, right = [], []
    for _, row in df.iterrows():
        color = top_hits.improved_colors([row["Max 2D"] >= row["Max 1D"]])[0]
        ax.plot([0, 1], [row["Max 1D"], row["Max 2D"]], color=color, alpha=0.75)
        ax.scatter(
            [0, 1],
            [row["Max 1D"], row["Max 2D"]],
            color=color,
            s=style.POINT_SIZE_FOREGROUND,
            zorder=3,
        )
        for x, y, ha, texts in (
            (-SLOPE_LABEL_OFFSET, row["Max 1D"], "right", left),
            (1 + SLOPE_LABEL_OFFSET, row["Max 2D"], "left", right),
        ):
            texts.append(
                ax.text(
                    x,
                    y,
                    row["Cell Type"],
                    ha=ha,
                    va="center",
                    fontsize=style.FONT_SIZE_ANNOT,
                    color=color,
                )
            )
    ax.set_xticks([0, 1], ["1D\n(single receptor)", "2D\n(receptor pair)"])
    ax.set_xlim(SLOPE_X_LIM)
    ax.set_ylabel("Max selectivity")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.grid(axis="x", visible=False)
    fig.draw_without_rendering()
    top_hits.spread_labels(ax, left)
    top_hits.spread_labels(ax, right)
    return fig


def weak_singlet_prevalence(scan: data.Scan, column: str) -> pd.DataFrame:
    """Each top-K pair's weaker member's 1D percentile, per cell type with >=
    MIN_CANDIDATES valid receptors. Pairs touching a receptor without a valid
    1D score are skipped."""
    metric = scan.metrics[column]
    rows, cols = np.tril_indices(len(scan.receptors), k=-1)
    sig = top_hits.signal_index(scan)
    if sig is not None:
        keep = (rows != sig) & (cols != sig)
        rows, cols = rows[keep], cols[keep]

    records, n_excluded = [], 0
    for k, ct in enumerate(scan.cell_types):
        diag = np.diag(metric[:, :, k]).copy()
        if sig is not None:
            diag[sig] = np.nan
        candidates = np.where(~np.isnan(diag))[0]
        if len(candidates) < MIN_CANDIDATES:
            n_excluded += 1
            continue
        order = np.argsort(diag[candidates])  # ascending: first = worst
        percentile = {
            candidates[p]: (r + 1) / len(candidates) for r, p in enumerate(order)
        }
        pair_vals = metric[rows, cols, k]
        valid = np.where(~np.isnan(pair_vals))[0]
        for p in valid[np.argsort(pair_vals[valid])[::-1][:TOP_K_PAIRS]]:
            r1, r2 = rows[p], cols[p]
            if r1 in percentile and r2 in percentile:
                records.append(
                    {
                        "cell_type": ct,
                        "comparison": column,
                        "weak_percentile": min(percentile[r1], percentile[r2]),
                        "rec1": scan.receptors[r1],
                        "rec2": scan.receptors[r2],
                    }
                )
    print(
        f"{column}: retained {len(scan.cell_types) - n_excluded}/{len(scan.cell_types)} "
        f"cell types (>= {MIN_CANDIDATES} candidates); {len(records)} top pairs pooled."
    )
    return pd.DataFrame(records)


def weak_singlet_box(df: pd.DataFrame):
    """One box per metric; points are top-K pairs' weaker-member percentiles."""
    labels = list(df["comparison"].unique())
    colors = jaccard.comparison_colors(labels)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    for x, label in enumerate(labels):
        values = df.loc[df["comparison"] == label, "weak_percentile"]
        jaccard.styled_boxplot(ax, values, x, 0.5, colors[label])
        ax.scatter(
            x + rng.uniform(-JITTER, JITTER, size=len(values)),
            values,
            s=style.POINT_SIZE_BACKGROUND,
            color=colors[label],
            alpha=POINT_ALPHA,
            zorder=3,
            linewidths=0,
        )
    ax.axhline(WEAK_PERCENTILE_THRESHOLD, color="black", ls="--", alpha=0.5)
    ax.set_xticks(range(len(labels)), [lbl.replace("_", " ") for lbl in labels])
    ax.set_ylabel("Weaker pair member's\n1D percentile")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Top {TOP_K_PAIRS} pairs per cell type, pooled")
    ax.grid(axis="x", visible=False)
    return fig
