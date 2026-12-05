"""Relationship between 2D distance metrics and 3D selectivity.

Scatter plots of each receptor pair's 2D KL divergence or EMD between target
and off-target cells against the optimal selectivity of a tetravalent complex
(two signal receptor ligands, one ligand per target receptor; a pair of one
receptor binds it with two ligands). Evaluates whether pairwise receptor
distribution differences predict multivalent complex selectivity.

Figures:
- `KL_vs_selectivity`: 2D KL divergence vs selectivity for receptor pairs, points
  color-coded by receptor pair with a legend identifying each pair.
- `EMD_vs_selectivity`: 2D EMD vs selectivity with identical formatting.
Prints: the sampling settings and the table of each pair's metrics and selectivity.
"""

from itertools import product

import pandas as pd
from matplotlib import pyplot as plt

from ...distance_metric_funcs import KL_EMD_2D
from .. import common, data, style

RECEPTORS = ["CD25", "CD4-1", "CD27"]
SIGNAL_RECEPTOR = "CD122"
SAMPLE_SIZE = 100
TARG_CELL = "Treg"
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
VALENCIES_PAIR = [[2, 1, 1]]  # signal, target 1, target 2
VALENCIES_SINGLE = [[2, 2]]  # signal, target (pairs of one receptor)

FIGSIZE = (3.4, 1.8)  # in, room for the legend beside the panel


def makeFigure():
    metrics = pair_metrics()
    print(
        f"{TARG_CELL} vs. all other cells, {SAMPLE_SIZE} cells sampled; signal "
        f"receptor {SIGNAL_RECEPTOR}, dose {DOSE}. Receptors analyzed: {RECEPTORS}"
    )
    print(metrics.to_string())
    return {
        f"{name}_vs_selectivity": metric_vs_selectivity(metrics, column)
        for name, column in (("KL", "KL Divergence"), ("EMD", "EMD"))
    }


def metric_vs_selectivity(metrics: pd.DataFrame, column: str):
    """Selectivity against `column`, one color per pair."""
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    colors = style.categorical_colors(len(metrics))
    for color, (_, row) in zip(colors, metrics.iterrows(), strict=True):
        ax.scatter(
            row[column],
            row["Selectivity"],
            s=style.POINT_SIZE_FOREGROUND,
            color=color,
            label=row["Receptor Pair"],
        )
    ax.legend(title="Receptor Pair", loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_xlabel(column)
    ax.set_ylabel("Selectivity")
    style.set_tick_count(ax)
    return fig


@common.cache
def pair_metrics(
    receptors: tuple = tuple(RECEPTORS),
    signal_receptor: str = SIGNAL_RECEPTOR,
    sample_size: int = SAMPLE_SIZE,
    targ_cell: str = TARG_CELL,
    dose: float = DOSE,
    cell_categorization: str = CELL_CATEGORIZATION,
    valencies_pair: list = VALENCIES_PAIR,
    valencies_single: list = VALENCIES_SINGLE,
) -> pd.DataFrame:
    """2D KL divergence and EMD of each ordered receptor pair and the
    selectivity of a complex binding the signal receptor and the pair."""
    cite = data.cite_cells(cell_categorization)
    df, _, targ = data.sample_filtered(
        cite, targ_cell, sample_size, whitelist=list(receptors)
    )
    rows = []
    for pair in product(receptors, repeat=2):
        KL, EMD = KL_EMD_2D(df[list(pair)].to_numpy(), targ, ~targ, calc_1D=False)
        single = pair[0] == pair[1]
        recs = df[[signal_receptor, *pair[: 1 if single else 2]]].to_numpy()
        valencies = valencies_single if single else valencies_pair
        rows.append(
            {
                "Receptor Pair": " + ".join(pair),
                "KL Divergence": KL[1, 0],
                "EMD": EMD[1, 0],
                "Selectivity": data.optimal_selectivity(recs, targ, dose, valencies)[0],
            }
        )
    return pd.DataFrame(rows)
