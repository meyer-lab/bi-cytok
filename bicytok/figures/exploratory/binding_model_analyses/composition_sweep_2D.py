"""Valency composition scan of two target receptors.

For each total valency, optimizes the selectivity of every split of the binding
subunits between two target receptors, with a fixed number of signal subunits
(a simulated signal receptor).

Figures:
- `selectivity_vs_composition`: selectivity vs. the share of binding subunits on
  the first target, one line per total valency.
Prints: each composition's optimal affinities, Kx* and selectivity, and the total
processing time.
"""

import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ... import common, data, style

SAMPLE_SIZE = 1000
TARG_CELL = "CD4 TEM"
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
RECEPTORS = ["sim_signal", "CD4-2", "CD195"]  # signal, target 1, target 2
OFF_TARG_CELLS = ["CD4 Proliferating", "CD4 TCM", "CD4 Naive", "Treg", "CD4 CTL"]
SIGNAL_VALENCY = 1
MAX_VALENCY = 6
INIT_VALS = [6.0, 7.0, 7.0, -9.0]
KX_STAR_BOUNDS = (-15, -5)
X_PAD = 5  # percent


def makeFigure():
    df, seconds = composition_selectivities()
    for row in df.itertuples():
        print(
            f"(Signal: {SIGNAL_VALENCY}, Target1: {row.n1}, Target2: {row.n2}) "
            f"Affinities: {row.affs}, Kx*: {row.kx_star:.2e}, "
            f"Selectivity: {row.selectivity:.4f}"
        )
    print(f"Total processing time: {seconds:.2f} seconds")

    signal, target1, target2 = RECEPTORS
    valencies = range(SIGNAL_VALENCY, MAX_VALENCY + 1)
    colors = plt.get_cmap(style.CMAPS["sequential"])(np.linspace(0, 1, len(valencies)))
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    for total, color in zip(valencies, colors, strict=True):
        sub = df[df["total"] == total]
        if total == SIGNAL_VALENCY or sub.empty:
            continue
        pct = 100 * sub["n1"] / (total - SIGNAL_VALENCY)
        ax.plot(
            pct, sub["selectivity"], marker="o", color=color, label=f"Valency {total}"
        )
    ax.set_xlabel(f"% binding subunits that are {target1}\n(100% - {target2})")
    ax.set_ylabel("Selectivity")
    ax.set_title(f"Signal valency of {signal} = {SIGNAL_VALENCY}")
    ax.set_xlim(-X_PAD, 100 + X_PAD)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return {"selectivity_vs_composition": fig}


@common.cache
def composition_selectivities(
    receptors: list = RECEPTORS,
    targ_cell: str = TARG_CELL,
    off_targ_cells: list = OFF_TARG_CELLS,
    dose: float = DOSE,
    signal_valency: int = SIGNAL_VALENCY,
    max_valency: int = MAX_VALENCY,
    init_vals: list = INIT_VALS,
    kx_star_bounds: tuple = KX_STAR_BOUNDS,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> tuple[pd.DataFrame, float]:
    """Optimal selectivity, affinities and Kx* of each composition (`n1`, `n2`
    target subunits) of each total valency, and the seconds it all took."""
    sample = data.sample_cells(
        sample_size,
        targ_cell,
        cell_categorization,
        insert_mock_signal_rec=True,
        offTargCellTypes=off_targ_cells,
    )
    recs = sample[receptors].to_numpy()
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    start = time.time()
    for total in range(signal_valency, max_valency + 1):
        for n1 in range(total - signal_valency + 1):
            n2 = total - signal_valency - n1
            selec, affs, kx_star = data.optimal_selectivity(
                recs,
                targ_mask,
                dose,
                [[signal_valency, n1, n2]],
                init_vals=np.array(init_vals),
                Kx_star_bounds=kx_star_bounds,
            )
            rows.append(
                {
                    "total": total,
                    "n1": n1,
                    "n2": n2,
                    "selectivity": selec,
                    "affs": affs,
                    "kx_star": kx_star,
                }
            )
    return pd.DataFrame(rows), time.time() - start
