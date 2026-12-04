"""Regularization effects on EMD for high-selectivity receptors.

EMD (target vs. off-target cells) of selected receptors, receptor pairs and
receptor triplets as the optimal transport regularization strength varies. KL
divergence does not depend on regularization and is not shown.

Figures:
- `EMD_vs_regularization_1D`: 1D EMD trends versus regularization strength, one
  line per receptor, its unregularized value as a dashed line.
- `EMD_vs_regularization_2D`: 2D EMD trends for receptor pairs, same formatting.
- `EMD_vs_regularization_3D`: 3D EMD trends for receptor triplets, same formatting.
Prints: the sampling settings, regularization range and combinations per dimension.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D, KL_EMD_2D, KL_EMD_3D
from ... import common, data, style

TARG_CELL = "Treg"
SAMPLE_SIZE = 1000
CELL_CATEGORIZATION = "CellType2"
REG_STRENGTHS = np.logspace(0, 2, 20)
RECEPTORS_1D = [["CD25"], ["CD4-1"], ["CD27"]]
RECEPTOR_PAIRS_2D = [["CD25", "CD4-1"], ["CD25", "CD27"], ["CD4-1", "CD27"]]
RECEPTOR_TRIADS_3D = [["CD25", "CD4-1", "CD27"]]
BASELINE_ALPHA = 0.7
FIGSIZE = (3.2, 1.8)  # room for the legend beside the axes


def makeFigure():
    results = emd_vs_regularization()
    print(
        f"{TARG_CELL} vs. others, {SAMPLE_SIZE} cells sampled; {len(REG_STRENGTHS)} "
        f"regularization strengths from {REG_STRENGTHS[0]:.3f} to {REG_STRENGTHS[-1]:.1f}"
    )
    figs = {}
    for dim, combos in (
        ("1D", RECEPTORS_1D),
        ("2D", RECEPTOR_PAIRS_2D),
        ("3D", RECEPTOR_TRIADS_3D),
    ):
        sub = results[results["dim"] == dim]
        print(f"{dim}: {', '.join(sub['receptors'].unique())}")
        fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
        colors = style.categorical_colors(len(combos))
        for color, (label, rows) in zip(
            colors, sub.groupby("receptors", sort=False), strict=True
        ):
            curve = rows.dropna(subset="regularization")
            ax.plot(
                curve["regularization"],
                curve["EMD"],
                "o-",
                color=color,
                label=label,
                markersize=style.MARKER_SIZE_LINE_BACKGROUND,
            )
            baseline = rows.loc[rows["regularization"].isna(), "EMD"].item()
            ax.axhline(baseline, color=color, ls="--", alpha=BASELINE_ALPHA)
        ax.set_xscale("log")
        ax.set_xlabel("Regularization Strength")
        ax.set_ylabel("EMD")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
        figs[f"EMD_vs_regularization_{dim}"] = fig
    return figs


@common.cache
def emd_vs_regularization(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
    reg_strengths: np.ndarray = REG_STRENGTHS,
    receptors_1D: tuple = tuple(map(tuple, RECEPTORS_1D)),
    pairs_2D: tuple = tuple(map(tuple, RECEPTOR_PAIRS_2D)),
    triads_3D: tuple = tuple(map(tuple, RECEPTOR_TRIADS_3D)),
) -> pd.DataFrame:
    """EMD of each receptor combination at each regularization strength, and
    unregularized (regularization NaN)."""
    whitelist = sorted({r for c in receptors_1D + pairs_2D + triads_3D for r in c})
    cite = data.cite_cells(cell_categorization)
    df, _, targ = data.sample_filtered(
        cite, targ_cell, sample_size, whitelist=whitelist
    )

    def emd(combo, reg):
        abundances = df[list(combo)].to_numpy()
        if len(combo) == 1:
            return KL_EMD_1D(abundances, targ, ~targ, reg_strength=reg)[1][0]
        if len(combo) == 2:
            _, EMD = KL_EMD_2D(abundances, targ, ~targ, calc_1D=False, reg_strength=reg)
            return EMD[1, 0]
        _, EMD = KL_EMD_3D(abundances, targ, ~targ, calc_diags=False, reg_strength=reg)
        return EMD[0, 1, 2]

    return pd.DataFrame(
        {
            "dim": f"{len(combo)}D",
            "receptors": "-".join(combo),
            "regularization": reg,
            "EMD": emd(combo, reg),
        }
        for combo in receptors_1D + pairs_2D + triads_3D
        for reg in [None, *reg_strengths]
    )
