"""Relationship between 1D and 2D distance metrics.

Scatter plots of each receptor's 1D KL divergence and EMD against its 2D
(diagonal, receptor paired with itself) value scaled by `SCALING_FACTOR`,
validating dimensional consistency with a y = x line and R² of the 1D values
about it.

Figures:
- `KL_1Dvs2D`: 1D vs 2D KL divergence after scaling correction (scaled 2D diagonal
  on x, 1D on y), with the y = x reference line (dashed) and R² in the title.
- `EMD_1Dvs2D`: 1D vs 2D EMD with identical formatting.
Prints: the target cell, sample size and receptors analyzed.
"""

import numpy as np
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D, KL_EMD_2D
from ... import common, data, style

TARG_CELL = "Treg"
RECEPTORS = ["CD25", "CD4-1", "CD27", "CD4-2", "CD278", "CD122", "CD28", "TCR-2"]
SAMPLE_SIZE = 100
CELL_CATEGORIZATION = "CellType2"
SCALING_FACTOR = 2**0.5 / 2


def makeFigure():
    metrics = metrics_1D_2D()
    print(f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled.")
    print(f"Receptors analyzed: {', '.join(RECEPTORS)}")
    figs = {}
    for key, label in (("KL", "KL Divergence"), ("EMD", "EMD")):
        vals_1D, vals_2D = metrics[f"{key}_1D"], metrics[f"{key}_2D"] * SCALING_FACTOR
        r2 = 1 - np.sum((vals_1D - vals_2D) ** 2) / np.sum(
            (vals_1D - np.mean(vals_1D)) ** 2
        )
        lims = [min(vals_1D.min(), vals_2D.min()), max(vals_1D.max(), vals_2D.max())]
        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["square_scatter"], layout="constrained"
        )
        ax.scatter(vals_2D, vals_1D, color="black", s=style.POINT_SIZE_FOREGROUND)
        ax.plot(lims, lims, ls="--", color=style.COLORS["target"])
        ax.set_title(f"R²: {r2:.2f}")
        ax.set_xlabel(f"2D {label}")
        ax.set_ylabel(f"1D {label}")
        style.set_tick_count(ax)
        figs[f"{key}_1Dvs2D"] = fig
    return figs


@common.cache
def metrics_1D_2D(
    targ_cell: str = TARG_CELL,
    receptors: tuple = tuple(RECEPTORS),
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> dict:
    """1D and diagonal 2D KL divergence and EMD of each receptor."""
    cite = data.cite_cells(cell_categorization, list(receptors))
    df, _, targ = data.sample_filtered(cite, targ_cell, sample_size)
    abundances = df[list(receptors)].to_numpy()
    KL_1D, EMD_1D = KL_EMD_1D(abundances, targ, ~targ)
    KL_2D, EMD_2D = KL_EMD_2D(abundances, targ, ~targ, calc_1D=True)
    return {
        "KL_1D": KL_1D,
        "EMD_1D": EMD_1D,
        "KL_2D": np.diag(KL_2D),
        "EMD_2D": np.diag(EMD_2D),
    }
