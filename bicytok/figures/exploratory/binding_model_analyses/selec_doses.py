"""Dose response curves for multivalent ligands.

Optimizes the affinities of complexes of the signal receptor and each set of
target receptors (with their valencies) at each ligand dose.

Figures:
- `dose_vs_selectivity`: dose vs optimal selectivity, one line per ligand
  combination, log x-axis.
- `dose_vs_target_bound`: dose vs mean signal receptor bound on target cells, one
  line per ligand combination, log x-axis.
Prints: the signal receptor, target cells and sample size.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from .... import selectivity_funcs
from ... import common, data, style

SIGNAL = ("CD122", 2)  # receptor, valency
ALL_TARGETS = [
    [("CD25", 2)],
    [("CD338", 2)],
    [("CD27", 2)],
    [("CD4-1", 2)],
]
TARG_CELL = "Treg"
DOSES = np.logspace(-11, -4, num=20)
CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZE = 100


def makeFigure():
    df = dose_responses()
    print(
        f"Signal {SIGNAL[0]} (valency {SIGNAL[1]}), target cells {TARG_CELL}, "
        f"{SAMPLE_SIZE} cells"
    )
    figs = {}
    for name, column in (
        ("selectivity", "Selectivity"),
        ("target_bound", "Target Bound"),
    ):
        fig, ax = plt.subplots(
            figsize=style.FIGSIZE["single_panel"], layout="constrained"
        )
        sns.lineplot(
            df,
            x="Dose",
            y=column,
            hue="Ligand",
            palette=style.CMAPS["categorical"],
            ax=ax,
        )
        ax.set_xscale("log")
        figs[f"dose_vs_{name}"] = fig
    return figs


@common.cache
def dose_responses(
    signal: tuple = SIGNAL,
    all_targets: list = ALL_TARGETS,
    targ_cell: str = TARG_CELL,
    doses: np.ndarray = DOSES,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> pd.DataFrame:
    """Optimal selectivity and the target cells' mean bound signal receptor of
    each complex at each dose."""
    sample = data.sample_cells(sample_size, targ_cell, cell_categorization)
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    for targets in all_targets:
        recs = sample[[signal[0], *(t for t, _ in targets)]].to_numpy()
        valencies = np.array([[signal[1], *(v for _, v in targets)]])
        ligand = " + ".join(f"{t} ({v})" for t, v in targets)
        for dose in doses:
            selec, affs, kx_star = data.optimal_selectivity(
                recs, targ_mask, dose, valencies
            )
            bound = selectivity_funcs.get_cell_bindings(
                recs, affs, dose, valencies, Kx_star=kx_star
            )
            rows.append(
                {
                    "Dose": dose,
                    "Selectivity": selec,
                    "Target Bound": float(bound[targ_mask, 0].mean()),
                    "Ligand": ligand,
                }
            )
    return pd.DataFrame(rows)
