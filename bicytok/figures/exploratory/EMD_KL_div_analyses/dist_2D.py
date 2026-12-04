"""2D distance metric analysis for receptor pairs.

Symmetric heatmaps of the 2D EMD and KL divergence of every pair of filtered
receptors (1D values on the diagonal) between balanced samples of target and
off-target cells, keeping receptors whose row/column mean is at or above the
`CUTOFF_PERCENTILE`th percentile of all row and column means.

Figures:
- `EMD_heatmap`: EMD heatmap for receptor pairs.
- `KL_heatmap`: KL divergence heatmap for receptor pairs.
Prints: the target cell, sample size and receptors analyzed.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_2D
from ... import common, data, style

TARG_CELL = "Treg"
SAMPLE_SIZE = 100
CELL_CATEGORIZATION = "CellType2"
CUTOFF_PERCENTILE = 82


def makeFigure():
    metrics = metrics_2D()
    print(f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled.")
    print(f"Receptors analyzed: {', '.join(metrics['EMD'].index)}")
    figs = {}
    for key, label in (("EMD", "EMD"), ("KL", "KL divergence")):
        df = filter_by_mean(metrics[key])
        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["square_heatmap"], layout="constrained"
        )
        sns.heatmap(
            df,
            cmap=style.CMAPS["sequential"],
            square=True,
            xticklabels=True,
            yticklabels=True,
            cbar_kws={"label": label, "shrink": 0.8},
            ax=ax,
        )
        ax.tick_params(axis="x", rotation=90)
        ax.tick_params(axis="y", rotation=0)
        ax.grid(False)
        figs[f"{key}_heatmap"] = fig
    return figs


def filter_by_mean(df: pd.DataFrame, percentile: float = CUTOFF_PERCENTILE):
    """`df` without receptors whose mean is below the `percentile`th
    percentile of all row and column means."""
    rows, cols = df.mean(axis=1), df.mean(axis=0)
    threshold = np.percentile(np.concatenate([rows, cols]), percentile)
    return df.loc[rows >= threshold, cols >= threshold]


@common.cache
def metrics_2D(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> dict:
    """Symmetric receptor x receptor tables of 2D KL divergence and EMD."""
    cite = data.cite_cells(cell_categorization)
    df, receptors, targ = data.sample_filtered(
        cite, targ_cell, sample_size, balance=True
    )
    KL, EMD = KL_EMD_2D(df[receptors].to_numpy(), targ, ~targ, calc_1D=True)
    tables = {}
    for key, vals in (("KL", KL), ("EMD", EMD)):
        lower = np.tril(vals)
        table = pd.DataFrame(
            lower + lower.T - np.diag(np.diag(lower)),
            index=receptors,
            columns=receptors,
        )
        tables[key] = table.dropna(how="all").dropna(how="all", axis=1)
    return tables
