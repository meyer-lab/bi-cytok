"""3D distance metric analysis for receptor triplets.

Horizontal bar plots of the receptor triplets (including repeated receptors)
with the highest 3D KL divergence and EMD between target and off-target
cells, highest at top.

Figures:
- `top_KL`: top 5 KL divergence values for receptor triplets ("Rec1-Rec2-Rec3").
- `top_EMD`: top 5 EMD values for receptor triplets.
Prints: the target cell, sample size and receptors analyzed.
"""

import numpy as np
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_3D
from ... import common, data, style

TARG_CELL = "Treg"
RECEPTORS = ["CD25", "CD4-1", "CD27"]
SAMPLE_SIZE = 100
CELL_CATEGORIZATION = "CellType2"
N_TOP = 5


def makeFigure():
    metrics = metrics_3D()
    print(f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled.")
    print(f"Receptors analyzed: {', '.join(RECEPTORS)}")
    figs = {}
    for key, label in (("KL", "KL Divergence"), ("EMD", "EMD")):
        flat = metrics[key].flatten()
        top = np.argsort(np.nan_to_num(flat))[-N_TOP:]
        labels = [
            "-".join(RECEPTORS[i] for i in triplet)
            for triplet in zip(*np.unravel_index(top, metrics[key].shape), strict=True)
        ]
        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["single_panel"], layout="constrained"
        )
        ax.barh(labels, flat[top], color="black")
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        figs[f"top_{key}"] = fig
    return figs


@common.cache
def metrics_3D(
    targ_cell: str = TARG_CELL,
    receptors: tuple = tuple(RECEPTORS),
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> dict:
    """Receptor x receptor x receptor arrays of 3D KL divergence and EMD."""
    cite = data.cite_cells(cell_categorization, list(receptors))
    df, _, targ = data.sample_filtered(cite, targ_cell, sample_size)
    KL, EMD = KL_EMD_3D(df[list(receptors)].to_numpy(), targ, ~targ, calc_diags=True)
    return {"KL": KL, "EMD": EMD}
