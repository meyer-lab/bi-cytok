"""Distribution histograms of top and bottom epitopes by various metrics.

For a sample of target and off-target cells (receptors filtered by
`filter_receptor_abundances`), computes the 1D KL divergence, EMD and binding
model selectivity of every receptor and compares the count distributions of the
best and worst receptors by each.

Figures:
- `top_bottom_hists`: grid (6 rows x NUM_HISTS columns) of normalized target vs
  off-target expression densities; rows are top/bottom KL divergence, EMD and
  selectivity receptors, each subplot titled with its metric values and tagged
  with its category.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D
from ....imports import filter_receptor_abundances
from ....selectivity_funcs import optimize_affs
from ... import common, data, style
from . import _hist_common as hc

NUM_HISTS = 10
TARG_CELL = "Treg"
SAMPLE_SIZE = 100
DOSE = 10e-2
VALENCIES = np.array([[1]])
METRICS = {"KL_Divergence": "KL", "EMD": "EMD", "Selectivity": "Selectivity"}
PANEL_SIZE = (1.9, 1.4)  # in
CATEGORY_BOX_ALPHA = 0.7


def makeFigure():
    metrics = receptor_metrics()
    sample = filtered_sample(TARG_CELL, SAMPLE_SIZE)
    targ_mask = (sample["Cell Type"] == TARG_CELL).to_numpy()
    n_targ, n_off_targ = targ_mask.sum(), (~targ_mask).sum()

    rows = []
    for column, label in METRICS.items():
        rows.append((f"Top {label}", metrics.nlargest(NUM_HISTS, column)))
        rows.append((f"Bottom {label}", metrics.nsmallest(NUM_HISTS, column)))
    category_colors = style.categorical_colors(len(rows))
    fig, axs = plt.subplots(
        len(rows),
        NUM_HISTS,
        figsize=(NUM_HISTS * PANEL_SIZE[0], len(rows) * PANEL_SIZE[1]),
        layout="constrained",
        squeeze=False,
    )
    for (category, ranked), axs_row, color in zip(
        rows, axs, category_colors, strict=True
    ):
        for ax, row in zip(axs_row, ranked.itertuples(), strict=False):
            counts = sample[row.Receptor].to_numpy()
            counts = counts / counts.mean()
            for mask, hist_color, label in (
                (targ_mask, style.COLORS["target"], f"{TARG_CELL} (n={n_targ})"),
                (
                    ~targ_mask,
                    style.COLORS["off_target"],
                    f"Off-target (n={n_off_targ})",
                ),
            ):
                sns.histplot(
                    counts[mask],
                    ax=ax,
                    color=hist_color,
                    alpha=hc.HIST_ALPHA,
                    label=label,
                    stat="density",
                )
            ax.set_title(
                f"{row.Receptor}\nKL: {row.KL_Divergence:.2f}, EMD: {row.EMD:.2f}, "
                f"Selectivity: {row.Selectivity:.2f}",
                fontsize=style.FONT_SIZE_ANNOT,
            )
            ax.set_xlabel("Normalized Expression" if ax in axs[-1] else "")
            ax.set_ylabel("Density" if ax is axs_row[0] else "")
            ax.text(
                0.05,
                0.95,
                category,
                transform=ax.transAxes,
                fontsize=style.FONT_SIZE_ANNOT,
                fontweight="bold",
                color=color,
                verticalalignment="top",
                bbox={
                    "facecolor": "white",
                    "alpha": CATEGORY_BOX_ALPHA,
                    "edgecolor": color,
                },
            )
        axs_row[0].legend(loc="upper right")

    ranges = ", ".join(
        f"{label} range: [{metrics[c].min():.2f}, {metrics[c].mean():.2f}, "
        f"{metrics[c].max():.2f}]"
        for c, label in METRICS.items()
    )
    fig.suptitle(
        f"Receptor Distribution Comparison: {TARG_CELL} vs Off-Target\n{ranges}",
        fontsize=style.FONT_SIZE_TITLE,
    )
    return {"top_bottom_hists": fig}


def filtered_sample(targ_cell: str, sample_size: int) -> pd.DataFrame:
    """A sample of cells, with receptors filtered for relevance to `targ_cell`."""
    sample = data.sample_cells(sample_size, targ_cell)
    return filter_receptor_abundances(sample, targ_cell)


@common.cache
def receptor_metrics(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    dose: float = DOSE,
    valencies: np.ndarray = VALENCIES,
) -> pd.DataFrame:
    """1D KL divergence, EMD and optimal selectivity of each filtered receptor."""
    sample = filtered_sample(targ_cell, sample_size)
    receptors = sorted(sample.columns.drop("Cell Type"))
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    counts = sample[receptors].to_numpy()
    kl, emd = KL_EMD_1D(counts, targ_mask, ~targ_mask)
    selectivities = [
        1 / optimize_affs(c[targ_mask, None], c[~targ_mask, None], dose, valencies)[0]
        for c in counts.T
    ]
    return pd.DataFrame(
        {
            "Receptor": receptors,
            "KL_Divergence": kl,
            "EMD": emd,
            "Selectivity": selectivities,
        }
    ).dropna()
