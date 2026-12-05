"""
Receptor scan summary heatmap: each cell type placed at its optimal receptor
pair for one scan's metric (selectivity, or KL divergence / EMD for distance
scans), showing which pairs are most discriminating and where cell types share an
optimum. For a selectivity scan, also checks whether optimal singlets (rec1 ==
rec2, one receptor carrying the doubled valency) are simply their cell type's
most differentially expressed receptor, by 1D EMD (the diagonal of a distance
scan). That scan was post-hoc filtered by off-target:target expression ratio, so
many receptors have no EMD per cell type.

Figures:
- `summary_heatmap`: each cell type placed at its optimal receptor pair position,
  colored by the selected metric value.
- `singlet-emd-hitrate`: cumulative fraction of selectivity singlets whose EMD
  rank falls within the top-K most differentially expressed receptors, as K
  varies.

Prints: the top pair per cell type and the per-cell-type singlet vs EMD
comparison.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ... import data, style
from ._scan_common import gray_upper_triangle, scan_metric, target_labels

SCAN = "selec"
KL_METRIC = "KL_Divergence"  # distance scans: "KL_Divergence" or "EMD"
DIST_SCAN = "dist"  # EMD source for the singlet comparison
N_CBAR_TICKS = 6
# ~20 receptors with cell type names in their cells need more than a standard panel
SUMMARY_FIGSIZE = (5.5, 5)  # in


def makeFigure():
    scan, values, label = scan_metric(SCAN, KL_METRIC)
    optima = {}
    for k, cell_type in enumerate(scan.cell_types):
        i, j = np.unravel_index(np.nanargmax(values[:, :, k]), values.shape[:2])
        optima[cell_type] = (scan.receptors[i], scan.receptors[j], values[i, j, k])
    figs = {"summary_heatmap": summary_heatmap(scan, optima, label)}

    print(f"Top receptor pair per cell type ({label}):")
    for cell_type, (rec1, rec2, best) in optima.items():
        print(f"  {cell_type}: {rec1} + {rec2} ({best:.4f})")

    assert scan.scan_type == "selectivity", (
        "Singlet-vs-EMD comparison requires the loaded scan to be a selectivity scan."
    )
    comparison = singlet_emd_comparison(optima)
    print(comparison.to_string())
    figs["singlet-emd-hitrate"] = singlet_hitrate(comparison)
    return figs


def summary_heatmap(scan: data.Scan, optima: dict, label: str):
    receptors = sorted({r for rec1, rec2, _ in optima.values() for r in (rec1, rec2)})
    index = {r: i for i, r in enumerate(receptors)}
    matrix = np.full((len(receptors),) * 2, np.nan)
    cell_types_at = {}
    for cell_type, (rec1, rec2, best) in optima.items():
        i, j = index[rec1], index[rec2]
        pos = (i, j) if scan.asym or i >= j else (j, i)
        if pos not in cell_types_at:
            cell_types_at[pos] = []
            matrix[pos] = best
        cell_types_at[pos].append(cell_type)
    if not scan.asym:
        matrix[np.triu(np.ones_like(matrix, dtype=bool), k=1)] = np.nan
    vmin, vmax = np.nanmin(matrix), np.nanmax(matrix)

    fig, ax = plt.subplots(figsize=SUMMARY_FIGSIZE, layout="constrained")
    ax.grid(False)
    sns.heatmap(
        matrix,
        cmap=style.CMAPS["sequential"],
        xticklabels=receptors,
        yticklabels=receptors,
        square=True,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
        linewidths=style.LINE_WIDTH,
        linecolor=style.COLORS["neutral"],
        cbar_kws={"label": label, "shrink": 0.8},
    )
    if not scan.asym:
        gray_upper_triangle(ax, len(receptors))
    for (i, j), cell_types in cell_types_at.items():
        ax.text(
            j + 0.5,
            i + 0.5,
            "\n".join(cell_types),
            ha="center",
            va="center",
            fontsize=style.FONT_SIZE_ANNOT,
        )
    ylabel, xlabel = target_labels(scan)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cbar = ax.collections[0].colorbar
    ticks = np.linspace(vmin, vmax, num=N_CBAR_TICKS)
    cbar.set_ticks(ticks, labels=[f"{t:.2f}" for t in ticks])
    cbar.ax.grid(False)
    return fig


def singlet_emd_comparison(optima: dict) -> pd.DataFrame:
    """Per cell type: whether its selectivity optimum is a singlet, and the
    singlet's 1D EMD and EMD rank among all receptors (1 = top)."""
    dist = data.load_scan(DIST_SCAN)
    dist_index = {r: i for i, r in enumerate(dist.receptors)}
    rows = []
    for cell_type, (rec1, rec2, _) in optima.items():
        emd = np.diag(dist.metrics["EMD"][:, :, dist.cell_types.index(cell_type)])
        top = np.nanargmax(emd)
        singlet = rec1 if rec1 == rec2 else None
        singlet_emd = singlet_rank = np.nan
        if singlet in dist_index:
            singlet_emd = emd[dist_index[singlet]]
            if not np.isnan(singlet_emd):
                singlet_rank = int(np.sum(emd > singlet_emd)) + 1
        rows.append(
            {
                "Cell Type": cell_type,
                "Selectivity Optimum": "Singlet" if singlet else "Pair",
                "Singlet Receptor": singlet,
                "Singlet EMD": singlet_emd,
                "Singlet EMD Rank": singlet_rank,
                "Top EMD Receptor": dist.receptors[top],
                "Top EMD Value": emd[top],
                "Singlet Is Top EMD": singlet == dist.receptors[top],
            }
        )
    df = pd.DataFrame(rows)

    n_singlets = (df["Selectivity Optimum"] == "Singlet").sum()
    n_scored = df["Singlet EMD Rank"].notna().sum()
    print(
        f"{n_singlets} / {len(df)} cell types have a singlet selectivity optimum. "
        f"{n_scored} of those singlets have a non-filtered EMD value."
    )
    print(
        f"{df['Singlet Is Top EMD'].sum()} / {n_scored} EMD-scored singlets are "
        "also the top-EMD receptor for their cell type."
    )
    if n_scored > 0:
        print(
            "Singlet EMD rank distribution (1 = top-EMD receptor):\n"
            + df["Singlet EMD Rank"].dropna().astype(int).describe().to_string()
        )
    return df


def singlet_hitrate(comparison: pd.DataFrame):
    """Cumulative fraction of singlets whose EMD rank is within the top K."""
    ranks = np.sort(comparison["Singlet EMD Rank"].dropna().to_numpy())
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    ax.step(
        np.concatenate(([0], ranks)),
        np.concatenate(([0], np.arange(1, len(ranks) + 1) / len(ranks))),
        where="post",
        color=style.COLORS["improved"],
        zorder=2,
    )
    ax.set_xlim(0, ranks.max() + 0.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("EMD rank K")
    ax.set_ylabel("Fraction of singlets")
    return fig
