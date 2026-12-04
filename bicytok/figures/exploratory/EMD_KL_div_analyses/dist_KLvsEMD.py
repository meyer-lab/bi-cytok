"""Relationship between KL divergence and EMD.

Scatter of each filtered receptor's 1D KL divergence against its EMD (target
vs. off-target cells) with a linear fit; receptors whose residual exceeds
`RESIDUAL_SDS` standard deviations are outliers where the two metrics disagree.

Figures:
- `KL_vs_EMD`: KL divergence vs EMD, points colored by outlier category (Normal,
  High KL/Low EMD, Low KL/High EMD), the linear fit with its R², and the top
  `N_LABELED` outliers of each category labeled by name.
Prints: the receptors analyzed, Pearson correlation, R², slope and number of
epitopes.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

from ....distance_metric_funcs import KL_EMD_1D
from ... import common, data, style

TARG_CELL = "Treg"
SAMPLE_SIZE = 100
CELL_CATEGORIZATION = "CellType2"
RESIDUAL_SDS = 1.5
N_LABELED = 5
POINT_ALPHA = 0.6
OUTLIER_COLORS = {
    "Normal": style.COLORS["outlier_neither"],
    "High KL, Low EMD": style.COLORS["outlier_metric2"],
    "Low KL, High EMD": style.COLORS["outlier_metric1"],
}
FIGSIZE = (3.3, 2.2)
AXES_MARGIN = 0.15  # room for point labels


def makeFigure():
    df = metrics_1D().dropna()
    fit = stats.linregress(df["EMD"], df["KL_Divergence"])
    residual = df["KL_Divergence"] - (fit.intercept + fit.slope * df["EMD"])
    threshold = RESIDUAL_SDS * np.std(residual)
    df["Outlier_Type"] = np.select(
        [residual > threshold, residual < -threshold],
        ["High KL, Low EMD", "Low KL, High EMD"],
        "Normal",
    )
    df["Abs_Residual"] = residual.abs()
    print(f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled.")
    print(f"Receptors analyzed: {', '.join(df['Receptor'])}")
    print(
        f"Pearson correlation: {fit.rvalue:.4f}\nR²: {fit.rvalue**2:.4f}\n"
        f"Slope: {fit.slope:.4f}\nNumber of Epitopes: {len(df)}"
    )

    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.scatter(
        df["EMD"],
        df["KL_Divergence"],
        c=df["Outlier_Type"].map(OUTLIER_COLORS),
        alpha=POINT_ALPHA,
        s=style.POINT_SIZE_FOREGROUND,
        edgecolors="black",
        linewidths=style.LINE_WIDTH_THIN,
    )
    x = np.linspace(df["EMD"].min(), df["EMD"].max(), 100)
    ax.plot(x, fit.intercept + fit.slope * x, "k--")
    outliers = df[df["Outlier_Type"] != "Normal"]
    for _, row in (
        outliers.groupby("Outlier_Type")
        .apply(lambda g: g.nlargest(N_LABELED, "Abs_Residual"), include_groups=False)
        .iterrows()
    ):
        ax.annotate(
            row["Receptor"],
            xy=(row["EMD"], row["KL_Divergence"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=style.FONT_SIZE_ANNOT,
        )
    handles = [
        Line2D([], [], marker="o", ls="", color=color, label=label)
        for label, color in OUTLIER_COLORS.items()
    ] + [
        Line2D(
            [], [], ls="--", color="black", label=f"Linear fit (R²={fit.rvalue**2:.2f})"
        )
    ]
    ax.legend(
        handles=handles,
        title="Epitope Categories",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )
    ax.margins(AXES_MARGIN)
    ax.set_xlabel("EMD")
    ax.set_ylabel("KL Divergence")
    return {"KL_vs_EMD": fig}


@common.cache
def metrics_1D(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> pd.DataFrame:
    """1D KL divergence and EMD of each filtered receptor."""
    cite = data.cite_cells(cell_categorization)
    df, receptors, targ = data.sample_filtered(cite, targ_cell, sample_size)
    KL, EMD = KL_EMD_1D(df[receptors].to_numpy(), targ, ~targ)
    return pd.DataFrame({"Receptor": receptors, "KL_Divergence": KL, "EMD": EMD})
