"""Relationship between 1D distance metrics and 2D selectivity.

Scatter plots of each filtered receptor's 1D KL divergence or EMD between
target and off-target cells against the optimal selectivity of a complex
binding the signal receptor and that receptor, at bivalent and tetravalent
valencies (marker shape). Evaluates whether single-receptor expression
differences predict bivalent and tetravalent complex selectivity.

Figures:
- `KL_vs_selectivity`: 1D KL divergence vs selectivity, with the top receptors by
  KL divergence and by selectivity colored by whether one or both metrics pick them
  and all other receptors in gray.
- `EMD_vs_selectivity`: 1D EMD vs selectivity with identical formatting.
Prints: the sampling settings and receptors analyzed.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from ...distance_metric_funcs import KL_EMD_1D
from .. import common, data, style

SIGNAL_RECEPTOR = "CD122"
SAMPLE_SIZE = 100
TARG_CELL = "Treg"
TEST_VALENCIES = [1, 2]
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
N_TOP = 7  # top receptors per metric

VALENCY_STYLES = {1: ("Valency 2", "o"), 2: ("Valency 4", "X")}  # label, marker
METRICS = {"KL Divergence": "KL", "EMD": "EMD"}  # column: short name
BACKGROUND_ALPHA = 0.5
HIGHLIGHT_ALPHA = 0.9
FIGSIZE = (3.2, 1.8)  # in, room for the legend beside the panel


def makeFigure():
    metrics = receptor_metrics()
    print(
        f"{TARG_CELL} vs. all other cells, {SAMPLE_SIZE} cells sampled; signal "
        f"receptor {SIGNAL_RECEPTOR}, dose {DOSE}. Receptors analyzed: "
        f"{', '.join(metrics['Receptor'].unique())}"
    )
    return {
        f"{short}_vs_selectivity": metric_vs_selectivity(metrics, column, short)
        for column, short in METRICS.items()
    }


def metric_vs_selectivity(metrics: pd.DataFrame, column: str, short: str):
    """Selectivity against `column`, coloring the top receptors by either."""
    per_receptor = metrics.groupby("Receptor", sort=False)
    top_metric = set(per_receptor[column].first().fillna(0).nlargest(N_TOP).index)
    top_selec = set(per_receptor["Selectivity"].max().nlargest(N_TOP).index)
    categories = {
        f"Both {short} & Selectivity": (top_metric & top_selec, "outlier_both"),
        f"{short} Only": (top_metric - top_selec, "outlier_metric1"),
        "Selectivity Only": (top_selec - top_metric, "outlier_metric2"),
    }

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    layers = [(None, "neutral", BACKGROUND_ALPHA)] + [
        (receptors, color, HIGHLIGHT_ALPHA) for receptors, color in categories.values()
    ]
    for receptors, color, alpha in layers:
        for valency, (_, marker) in VALENCY_STYLES.items():
            sub = metrics[metrics["Valency"] == valency]
            if receptors is not None:
                sub = sub[sub["Receptor"].isin(receptors)]
            ax.scatter(
                sub[column],
                sub["Selectivity"],
                marker=marker,
                s=style.POINT_SIZE_FOREGROUND,
                color=style.COLORS[color],
                alpha=alpha,
                linewidths=0,
            )
    handles = [
        Line2D([], [], ls="", marker="o", color=style.COLORS[color], label=label)
        for label, (_, color) in categories.items()
    ] + [
        Line2D([], [], ls="", marker=marker, color=style.COLORS["neutral"], label=label)
        for label, marker in VALENCY_STYLES.values()
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_xlabel(column)
    ax.set_ylabel("Binding Model Selectivity")
    style.set_tick_count(ax)
    return fig


@common.cache
def receptor_metrics(
    signal_receptor: str = SIGNAL_RECEPTOR,
    sample_size: int = SAMPLE_SIZE,
    targ_cell: str = TARG_CELL,
    valencies: tuple = tuple(TEST_VALENCIES),
    dose: float = DOSE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> pd.DataFrame:
    """1D KL divergence and EMD of each filtered receptor and the selectivity
    of a (signal, receptor) complex at each valency."""
    cite = data.cite_cells(cell_categorization)
    df, _, targ = data.sample_filtered(cite, targ_cell, sample_size)
    rows = []
    for receptor in df.columns[:-1]:
        KL, EMD = (m[0] for m in KL_EMD_1D(df[[receptor]].to_numpy(), targ, ~targ))
        recs = df[[signal_receptor, receptor]].to_numpy()
        for valency in valencies:
            selec = (
                np.nan
                if np.isnan(KL) or np.isnan(EMD)
                else data.optimal_selectivity(recs, targ, dose, [[valency, valency]])[0]
            )
            rows.append(
                {
                    "Receptor": receptor,
                    "Valency": valency,
                    "KL Divergence": KL,
                    "EMD": EMD,
                    "Selectivity": selec,
                }
            )
    return pd.DataFrame(rows)
