"""
Receptor scan heatmaps of the top receptor pairs per cell type for one scan's
metric (selectivity, or KL divergence / EMD for distance scans; the scan type is
read from the scan's YAML), over the receptors in that cell type's top-N pairs.

Figures:
- `<cell type>` (one per cell type, spaces as underscores): heatmap colored by the
  selected metric value, upper triangle masked gray for symmetric scans.
"""

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from ... import style
from ._scan_common import gray_upper_triangle, pair_indices, scan_metric, target_labels

SCAN = "selec_mixval"
KL_METRIC = "KL_Divergence"  # distance scans: "KL_Divergence" or "EMD"
TOP_N_PAIRS = 20
CELL_TYPES = None  # cell types to plot, or None for all
RECEPTORS = None  # receptors to show, or None for those in each cell type's top pairs
CBAR_SHRINK = 0.75


def makeFigure():
    scan, values, label = scan_metric(SCAN, KL_METRIC)
    rows, cols = pair_indices(scan)
    ylabel, xlabel = target_labels(scan)
    figs = {}
    for k, cell_type in enumerate(scan.cell_types):
        if CELL_TYPES is not None and cell_type not in CELL_TYPES:
            continue
        matrix = values[:, :, k]
        if RECEPTORS is None:
            top = np.argsort(np.nan_to_num(matrix[rows, cols], nan=-np.inf))[::-1]
            shown = sorted(set(rows[top[:TOP_N_PAIRS]]) | set(cols[top[:TOP_N_PAIRS]]))
        else:
            shown = [i for i, r in enumerate(scan.receptors) if r in RECEPTORS]
        names = [scan.receptors[i] for i in shown]

        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["square_heatmap"], layout="constrained"
        )
        sns.heatmap(
            matrix[np.ix_(shown, shown)],
            ax=ax,
            cmap=style.CMAPS["sequential"],
            xticklabels=names,
            yticklabels=names,
            square=True,
            linewidths=style.LINE_WIDTH_THIN,
            linecolor=style.COLORS["neutral"],
            cbar_kws={"label": label, "shrink": CBAR_SHRINK},
        )
        if not scan.asym:
            gray_upper_triangle(ax, len(shown))
        ax.grid(False)
        ax.tick_params(axis="both", labelsize=style.FONT_SIZE_ANNOT)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(cell_type)
        figs[cell_type.replace(" ", "_")] = fig
    return figs
