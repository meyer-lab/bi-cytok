"""
Defining marker overlap with dual-receptor target scans: for each target cell
type, compares the top-N receptors predicted by each scan metric against the
surface markers used to define that cell type in Hao et al. Recall is the
fraction of a cell type's defining markers (those present in the scanned receptor
set) that appear in the top-N predictions, a receptor ranked by the best pair it
participates in.

Figures:
- `recall_heatmap`: four panels (Selectivity (WNN) | Selectivity (RNA) | KL
  Divergence | EMD) showing the fraction of each cell type's defining markers
  recovered in the top-N predicted receptors, annotated with raw overlap counts.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from ....imports import import_annotation_markers
from ... import data, style

# Panel title: (scan, metric column, excluded receptors). The signal receptor is
# artificial, so it is excluded from selectivity rankings.
METRIC_SCANS = {
    "Selectivity (WNN)": ("selec", "Selectivity", {data.SIGNAL_RECEPTOR}),
    "Selectivity (RNA)": ("selec_RNA_annot", "Selectivity", {data.SIGNAL_RECEPTOR}),
    "KL Divergence": ("dist", "KL_Divergence", set()),
    "EMD": ("dist", "EMD", set()),
}
TOP_N_VALUES = [5, 10, 20, 50, 100]
FIGSIZE = (style.FIGURE_WIDTH_DOUBLE, 4.5)  # in


def makeFigure():
    markers = import_annotation_markers()
    tables = {}
    for title, (key, column, exclude) in METRIC_SCANS.items():
        scan = data.load_scan(key)
        tables[title] = overlap_table(
            scan.metrics[column], scan.receptors, scan.cell_types, markers, exclude
        )
    cell_types = sorted(set().union(*(t["cell_type"] for t in tables.values())))

    fig, axes = plt.subplots(
        1, len(tables), figsize=FIGSIZE, sharey=True, layout="constrained"
    )
    for ax, (title, table) in zip(axes, tables.items(), strict=True):
        recall, annot = (
            table.pivot(index="cell_type", columns="n", values=v).reindex(
                index=cell_types, columns=TOP_N_VALUES
            )
            for v in ("recall", "label")
        )
        sns.heatmap(
            recall.astype(float),
            mask=recall.isna(),
            cmap=style.CMAPS["sequential"],
            vmin=0,
            vmax=1,
            annot=annot.fillna(""),
            fmt="",
            ax=ax,
            cbar=False,
            linewidths=style.LINE_WIDTH_THIN,
            linecolor=style.COLORS["neutral"],
            annot_kws={"fontsize": style.FONT_SIZE_ANNOT},
        )
        for i, j in zip(*np.nonzero(recall.isna().to_numpy()), strict=True):
            ax.add_patch(Rectangle((j, i), 1, 1, color=style.COLORS["neutral"]))
        ax.grid(False)
        ax.set_title(title)
        ax.set_xlabel("Top-N predicted receptors")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=style.FONT_SIZE_ANNOT)
    axes[0].set_ylabel("Cell type")
    fig.colorbar(
        plt.cm.ScalarMappable(cmap=style.CMAPS["sequential"]),
        ax=axes,
        label="Recall (overlap / markers in scan)",
        fraction=0.03,
    )
    return {"recall_heatmap": fig}


def overlap_table(
    values: np.ndarray,
    receptors: list[str],
    cell_types: list[str],
    markers: dict[str, set[str]],
    exclude: set[str],
    top_n_values: list[int] = TOP_N_VALUES,
) -> pd.DataFrame:
    """Defining-marker recall at each top-N cutoff for each cell type with
    annotated markers, conditioned on markers present in the scanned receptor
    set (markers filtered out before the scan cannot be predicted)."""
    scan_receptors = set(receptors) - exclude
    rows = []
    for k, cell_type in enumerate(cell_types):
        defining = markers.get(cell_type, set()) & scan_receptors
        if not defining:
            continue
        ranked = rank_receptors(values[:, :, k], receptors, exclude)
        for n in top_n_values:
            overlap = len(set(ranked[:n]) & defining)
            rows.append(
                {
                    "cell_type": cell_type,
                    "n": n,
                    "recall": overlap / len(defining),
                    "label": f"{overlap}/{len(defining)}",
                }
            )
    return pd.DataFrame(rows)


def rank_receptors(
    matrix: np.ndarray, receptors: list[str], exclude: set[str]
) -> list[str]:
    """Receptors by their best score in a lower-triangular pair matrix, taking
    each receptor's best pair as either row or column."""
    best = np.fmax(np.nanmax(matrix, axis=1), np.nanmax(matrix, axis=0))
    ranked = sorted(
        (
            (best[j], r)
            for j, r in enumerate(receptors)
            if not np.isnan(best[j]) and r not in exclude
        ),
        key=lambda x: x[0],
        reverse=True,
    )
    return [r for _, r in ranked]
