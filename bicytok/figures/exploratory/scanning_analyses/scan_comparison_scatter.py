"""
Scan metrics (binding-model selectivity, EMD, KL divergence) compared pairwise:
every receptor pair appears once per cell type as a point colored by cell type,
with the top-scoring pair per axis starred. The all-cell-type EMD/KL/selectivity
comparisons are figure 2's scan panels; here only their Spearman correlations
are printed.

Figures:
- `kl_selec_treg`: KL divergence vs binding-model selectivity, Treg only.
- `emd_selec_cd8tcm`: EMD vs binding-model selectivity, CD8 TCM only.
- `emd_selec_pdc`: EMD vs binding-model selectivity, pDC only.
- `selec_selec_highval`: monovalent vs bivalent target selectivity, all cell
  types (no stars), with ASDC, B naive, dnT and HSPC drawn on top.
- `selec_selec_mixval`: monovalent vs mixed-valency target selectivity, all cell
  types (no stars).
- `celltype_legend`: the cell-type-to-color legend, detached so it can be
  positioned independently rather than repeated in each panel.

Prints: Spearman correlation (per cell type and overall) for EMD vs KL,
selectivity vs EMD and selectivity vs KL, all cell types.
"""

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from ... import data, plots, style

CORRELATIONS = [("EMD", "KL"), ("Selectivity", "EMD"), ("Selectivity", "KL")]
CELL_TYPE_COMPARISONS = {
    "kl_selec_treg": ("Selectivity", "KL", "Treg"),
    "emd_selec_cd8tcm": ("Selectivity", "EMD", "CD8 TCM"),
    "emd_selec_pdc": ("Selectivity", "EMD", "pDC"),
}
# Selectivity scans with different target valencies: scan key, axis label
VALENCY_SCANS = {
    "monoval": ("selec", "Monovalent target selectivity"),
    "bival": ("selec_bival", "Bivalent target selectivity"),
    "mixval": ("selec_mixval", "Mixed-valency target selectivity"),
}
VALENCY_COMPARISONS = {
    "selec_selec_highval": ("monoval", "bival", ("ASDC", "B naive", "dnT", "HSPC")),
    "selec_selec_mixval": ("monoval", "mixval", ()),
}  # figure: (x scan, y scan, cell types drawn on top)


def makeFigure():
    cell_types = set()
    for a, b in CORRELATIONS:
        df = data.metric_comparison(a, b)
        print_spearman(df, label(a), label(b))
        cell_types.update(df["cell_type"])

    figs = {}
    for name, (a, b, cell_type) in CELL_TYPE_COMPARISONS.items():
        df = data.metric_comparison(a, b, [cell_type])
        figs[name] = scatter(df, label(a), label(b))
    for name, (a, b, stack_order) in VALENCY_COMPARISONS.items():
        df = selectivity_comparison(VALENCY_SCANS[a][0], VALENCY_SCANS[b][0])
        figs[name] = scatter(
            df, VALENCY_SCANS[a][1], VALENCY_SCANS[b][1], False, stack_order
        )
        cell_types.update(df["cell_type"])

    handles = plots.cell_type_handles(cell_types)
    figs["celltype_legend"] = style.standalone_legend_figure(
        handles, [h.get_label() for h in handles], ncol=2, title="Cell type"
    )
    return figs


def label(metric: str) -> str:
    return data.METRICS[metric][2]


def scatter(df: pd.DataFrame, xlabel: str, ylabel: str, *args):
    fig, ax = plt.subplots(
        figsize=style.FIGSIZE["square_scatter"], layout="constrained"
    )
    plots.metric_comparison_scatter(ax, df, xlabel, ylabel, *args)
    return fig


def selectivity_comparison(scan_a: str, scan_b: str) -> pd.DataFrame:
    """`data.metric_comparison` of two selectivity scans."""
    keys = ["Cell_Type", "Receptor_1", "Receptor_2"]
    frames = []
    for n, scan in enumerate((scan_a, scan_b), 1):
        assert data.scan_params(scan)["scan_type"] == "selectivity"
        frames.append(
            data.read_scan(scan)[[*keys, "Selectivity"]].rename(
                columns={"Selectivity": f"s{n}"}
            )
        )
    df = frames[0].merge(frames[1], on=keys).dropna(subset=["s1", "s2"])
    return df.rename(columns={"Cell_Type": "cell_type"}).reset_index(drop=True)


def print_spearman(df: pd.DataFrame, xlabel: str, ylabel: str) -> None:
    """Spearman correlation of a comparison per cell type and overall."""
    groups = [*df.groupby("cell_type"), ("Overall", df)]
    rows = [
        {"Cell Type": c, "Spearman r": round(r, 4), "p-value": f"{p:.2e}"}
        for c, sub in groups
        for r, p in [spearmanr(sub["s1"], sub["s2"])]
    ]
    print(f"\nSpearman correlation: {xlabel} vs. {ylabel}\n")
    print(pd.DataFrame(rows).to_string(index=False))
