"""1D receptor distribution: histogram with KDE overlay of one receptor's counts
on target and off-target cells, with the 1D KL divergence and EMD between them
(computed on a balanced sample) printed to the build log."""

import numpy as np
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D
from ... import data, style
from . import _hist_common as hc

RECEPTOR = "CD25"
SAMPLE_SIZE = 2500
TARG_CELL = "Treg"
OFF_TARG_CELL_TYPES = None
STAT = "probability"
X_LIMIT = True  # limit the x-axis to the target cells' 99.5th percentile
X_LIMIT_PERCENTILE = 99.5
NORMALIZE = False  # divide counts by the sample's mean count


def makeFigure():
    cells = data.cite_cells()
    print(f"List of cell types in dataset: {cells['Cell Type'].unique()}")
    print(f"List of receptors in dataset: {cells.columns[:-1].tolist()}")

    balanced = data.sample_cells(
        SAMPLE_SIZE, TARG_CELL, offTargCellTypes=OFF_TARG_CELL_TYPES, balance=True
    )
    targ_mask = (balanced["Cell Type"] == TARG_CELL).to_numpy()
    kl, emd = KL_EMD_1D(balanced[[RECEPTOR]].to_numpy(), targ_mask, ~targ_mask)

    sample = data.sample_cells(
        SAMPLE_SIZE, TARG_CELL, offTargCellTypes=OFF_TARG_CELL_TYPES
    )
    targ_mask = (sample["Cell Type"] == TARG_CELL).to_numpy()
    counts = sample[RECEPTOR].to_numpy()
    if NORMALIZE:
        counts = counts / counts.mean()

    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    for mask, color, label in (
        (targ_mask, style.COLORS["target"], TARG_CELL),
        (~targ_mask, style.COLORS["off_target"], "Off-target"),
    ):
        hc.hist_kde(ax, counts[mask], color, label, STAT, edgecolor="black")
    ax.set_xlabel(
        "Normalized receptor count"
        if NORMALIZE
        else f"{hc.rec_label(RECEPTOR)} ADT Count"
    )
    ax.set_ylabel(hc.STAT_LABELS[STAT])
    if X_LIMIT:
        ax.set_xlim(0, np.percentile(counts[targ_mask], X_LIMIT_PERCENTILE) * 0.99)
    ax.legend(loc="upper right")

    print(f"KL Divergence: {kl[0]:.4f}")
    print(f"EMD: {emd[0]:.4f}")
    return {"raw-1d-hist": fig}
