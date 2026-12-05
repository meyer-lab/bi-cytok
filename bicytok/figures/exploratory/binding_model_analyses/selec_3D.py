"""Optimal selectivities of complexes of a signal receptor and two targets.

Optimizes the affinities of a complex of the signal receptor and each
combination of two target receptors (2 signal + 1 + 1 ligands; 2 + 2 for a
receptor paired with itself) and ranks the combinations by optimal selectivity.

Figures:
- `top_combinations`: bar plot of the selectivity values of the top (up to 9)
  receptor combinations.
Prints: every combination's selectivity and optimization time, ranked.
"""

import time
from itertools import combinations_with_replacement

import pandas as pd
from matplotlib import pyplot as plt

from ... import common, data, style

RECEPTORS = ["CD25", "CD4-1", "CD27"]
SIGNAL = "CD122"
TARG_CELL = "Treg"
DOSE = 1e-10
VALENCIES_PAIR = [[2, 1, 1]]
VALENCIES_SAME = [[2, 2]]
CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZE = 100
N_TOP = 9


def makeFigure():
    df = combination_selectivities().sort_values("Selectivity", ascending=False)
    print(f"Combinations ranked by selectivity for {TARG_CELL} cells:")
    for rank, row in enumerate(df.itertuples(), 1):
        print(
            f"{rank}. {row.Combination}: Selectivity = {row.Selectivity:.3f} "
            f"({row.seconds:.2f} s)"
        )
    print(
        f"Dose {DOSE}, {SAMPLE_SIZE} cells, signal {SIGNAL}, targets "
        f"{', '.join(RECEPTORS)}, {len(df)} combinations"
    )

    top = df.head(N_TOP).iloc[::-1]
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    ax.bar(top["Combination"], top["Selectivity"], color=style.COLORS["off_target"])
    ax.set_ylabel("Selectivity")
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    return {"top_combinations": fig}


@common.cache
def combination_selectivities(
    receptors: list = RECEPTORS,
    signal: str = SIGNAL,
    targ_cell: str = TARG_CELL,
    dose: float = DOSE,
    valencies_pair: list = VALENCIES_PAIR,
    valencies_same: list = VALENCIES_SAME,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> pd.DataFrame:
    """Optimal selectivity of each two-target combination (with repeats), and
    the seconds its optimization took."""
    sample = data.sample_cells(sample_size, targ_cell, cell_categorization)
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    for rec1, rec2 in combinations_with_replacement(receptors, 2):
        start = time.time()
        same = rec1 == rec2
        recs = sample[[signal, rec1] if same else [signal, rec1, rec2]].to_numpy()
        selec = data.optimal_selectivity(
            recs, targ_mask, dose, valencies_same if same else valencies_pair
        )[0]
        rows.append(
            {
                "Combination": f"{rec1}+{rec2}",
                "Selectivity": selec,
                "seconds": time.time() - start,
            }
        )
    return pd.DataFrame(rows)
