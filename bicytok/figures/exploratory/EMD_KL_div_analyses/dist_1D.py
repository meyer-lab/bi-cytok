"""Top epitopes for 1D distance metrics.

Bar charts of the 10 receptors with the highest 1D KL divergence and EMD
between target cells and all other cells, over the receptors passing
`filter_receptor_abundances`; identifies the most discriminative individual
receptors.

Figures:
- `top_KL`: KL divergence values of the top 10 epitopes.
- `top_EMD`: EMD values of the top 10 epitopes.
Prints: the target cell, sample size and receptors analyzed.
"""

import numpy as np
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D
from ... import common, data, style
from ._dist_common import bar_chart

TARG_CELL = "Treg"
SAMPLE_SIZE = 1000
CELL_CATEGORIZATION = "CellType2"
N_TOP = 10


def makeFigure():
    metrics = metrics_1D()
    print(f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled.")
    print(f"Receptors analyzed: {', '.join(metrics['receptors'])}")
    figs = {}
    for key, label in (("KL", "KL divergence"), ("EMD", "EMD")):
        top = np.argsort(np.nan_to_num(metrics[key]))[-N_TOP:]
        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["single_panel"], layout="constrained"
        )
        bar_chart(
            ax,
            np.array(metrics["receptors"])[top],
            metrics[key][top],
            label,
            style.COLORS["off_target"],
        )
        figs[f"top_{key}"] = fig
    return figs


@common.cache
def metrics_1D(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> dict:
    """1D KL divergence and EMD of each filtered receptor."""
    cite = data.cite_cells(cell_categorization)
    df, receptors, targ = data.sample_filtered(cite, targ_cell, sample_size)
    KL, EMD = KL_EMD_1D(df[receptors].to_numpy(), targ, ~targ)
    return {"receptors": receptors, "KL": KL, "EMD": EMD}
