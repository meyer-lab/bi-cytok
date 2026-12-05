"""Optimal selectivities of monovalent complexes.

Optimizes the affinity of a monovalent complex for each CITE-seq receptor alone
and ranks the receptors by their optimal selectivity for the target cell type.

Figures:
- `selectivity`: horizontal bar plot of the top 10 receptors by optimal
  selectivity, highest at top.
Prints: each receptor's optimal selectivity, affinities and Kx*.
"""

import pandas as pd
from matplotlib import pyplot as plt

from ... import common, data, style

RECEPTORS = None  # None: every CITE-seq receptor
TARG_CELL = "Treg"
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZE = 1000
N_TOP = 10


def makeFigure():
    df = monovalent_selectivities()
    for row in df.itertuples():
        print(
            f"Optimized selectivity for {row.receptor}: {row.selectivity:.4f}, "
            f"Optimal affinities (M): {row.affs}, Optimal Kx*: {row.kx_star:.2e}"
        )
    print(
        f"Monovalent complexes for {TARG_CELL} at dose {DOSE}, {SAMPLE_SIZE} cells, "
        f"receptors: {', '.join(df['receptor'])}"
    )

    top = df.nlargest(N_TOP, "selectivity")
    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    ax.barh(top["receptor"], top["selectivity"], color=style.COLORS["target"])
    ax.invert_yaxis()
    ax.set_xlabel("Selectivity")
    ax.set_ylabel("Epitope")
    return {"selectivity": fig}


@common.cache
def monovalent_selectivities(
    receptors: list | None = RECEPTORS,
    targ_cell: str = TARG_CELL,
    dose: float = DOSE,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> pd.DataFrame:
    """Optimal selectivity, affinities and Kx* of a monovalent complex for each
    receptor."""
    sample = data.sample_cells(sample_size, targ_cell, cell_categorization)
    receptors = receptors or list(sample.columns.drop("Cell Type"))
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    for receptor in receptors:
        selec, affs, kx_star = data.optimal_selectivity(
            sample[[receptor]].to_numpy(), targ_mask, dose, [[1]]
        )
        rows.append(
            {
                "receptor": receptor,
                "selectivity": selec,
                "affs": affs,
                "kx_star": kx_star,
            }
        )
    return pd.DataFrame(rows)
