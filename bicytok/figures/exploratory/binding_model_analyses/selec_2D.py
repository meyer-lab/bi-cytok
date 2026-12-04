"""Optimal selectivities of multivalent complexes for receptor pairs.

Optimizes the affinities of a complex of the signal receptor and each pair of
target receptors (2 signal + 1 + 1 ligands; 2 + 2 for a receptor paired with
itself).

Figures:
- `selectivity_heatmap`: symmetric heatmap of binding model selectivity for
  receptor pairs, keeping receptors whose mean selectivity is at least the 25th
  percentile.
Prints: the composition of the sample and the complex settings.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ... import common, data, style

RECEPTORS = [
    "CD122",
    "CD25",
    "CD4-1",
    "CD107a",
    "CD109",
    "CD278",
    "CD28",
    "CD338",
    "CD2",
    "CD194",
    "CD357",
]
SIGNAL = "CD122"
TARG_CELL = "Treg"
OFF_TARG_CELLS = None  # None: all other cell types
DOSE = 1e-10
VALENCIES_PAIR = [[2, 1, 1]]
VALENCIES_SAME = [[2, 2]]
CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZE = 1000
RAND_STATE = 42
KEEP_PERCENTILE = 25


def makeFigure():
    selec, composition = pair_selectivities()
    print(f"Composition of the sample:\n{composition}")
    print(
        f"Signal {SIGNAL} (valency {VALENCIES_PAIR[0][0]}) with each receptor pair "
        f"for {TARG_CELL} at dose {DOSE}, {SAMPLE_SIZE} cells"
    )

    means = selec.mean(axis=1)
    keep = means >= np.percentile(means, KEEP_PERCENTILE)
    fig, ax = plt.subplots(
        figsize=style.FIGSIZE["square_heatmap"], layout="constrained"
    )
    sns.heatmap(
        selec.loc[keep, keep],
        cmap=style.CMAPS["sequential"],
        square=True,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "Selectivity", "shrink": 0.7},
        ax=ax,
    )
    ax.grid(False)
    return {"selectivity_heatmap": fig}


@common.cache
def pair_selectivities(
    receptors: list = RECEPTORS,
    signal: str = SIGNAL,
    targ_cell: str = TARG_CELL,
    off_targ_cells: list | None = OFF_TARG_CELLS,
    dose: float = DOSE,
    valencies_pair: list = VALENCIES_PAIR,
    valencies_same: list = VALENCIES_SAME,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
    rand_state: int = RAND_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Symmetric receptor x receptor optimal selectivities, and the sample's
    cell type counts."""
    sample = data.sample_cells(
        sample_size,
        targ_cell,
        cell_categorization,
        offTargCellTypes=off_targ_cells,
        rand_state=rand_state,
    )
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    selec = pd.DataFrame(np.nan, index=receptors, columns=receptors)
    for i, j in zip(*np.tril_indices(len(receptors)), strict=True):
        pair = [receptors[i]] if i == j else [receptors[i], receptors[j]]
        recs = sample[[signal, *pair]].to_numpy()
        valencies = valencies_same if i == j else valencies_pair
        selec.iloc[i, j] = selec.iloc[j, i] = data.optimal_selectivity(
            recs, targ_mask, dose, valencies
        )[0]
    return selec, sample["Cell Type"].value_counts()
