"""
Receptor scan bar plots: the top-N receptor pairs per target cell type for one
scan's metric (selectivity, or KL divergence / EMD for distance scans; the scan
type is read from the scan's YAML).

Figures:
- `top_pairs`: one subplot per cell type with shared y-axis; bars ranked by the
  selected metric and labeled with receptor pair names.
"""

import numpy as np
from matplotlib import pyplot as plt

from ... import style
from ._scan_common import pair_indices, scan_metric

SCAN = "selec_mixval"
KL_METRIC = "KL_Divergence"  # distance scans: "KL_Divergence" or "EMD"
TOP_N = 5
N_COLS = 8
PANEL_HEIGHT = 1.6  # in


def makeFigure():
    scan, values, label = scan_metric(SCAN, KL_METRIC)
    rows, cols = pair_indices(scan)
    n_rows = -(-len(scan.cell_types) // N_COLS)
    fig, axes = plt.subplots(
        n_rows,
        N_COLS,
        figsize=(style.FIGURE_WIDTH_DOUBLE, PANEL_HEIGHT * n_rows),
        sharey=True,
        layout="constrained",
    )
    for ax, (k, cell_type) in zip(axes.flat, enumerate(scan.cell_types), strict=False):
        vals = values[rows, cols, k]
        top = np.argsort(np.nan_to_num(vals, nan=-np.inf))[::-1][:TOP_N]
        bars = ax.bar(range(TOP_N), vals[top], color=style.COLORS["off_target"])
        for bar, i, j in zip(bars, rows[top], cols[top], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 0.95,
                f"{scan.receptors[i]} + {scan.receptors[j]}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=style.FONT_SIZE_ANNOT,
            )
        ax.set_xticks(range(TOP_N), [f"#{n + 1}" for n in range(TOP_N)])
        ax.set_title(cell_type)
        ax.grid(False)
    for ax in axes.flat[len(scan.cell_types) :]:
        ax.set_axis_off()
    fig.supylabel(label, fontsize=style.FONT_SIZE_LABEL)
    return {"top_pairs": fig}
