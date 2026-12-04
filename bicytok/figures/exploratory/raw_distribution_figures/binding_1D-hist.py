"""1D receptor distribution with binding model.

Compares one receptor's raw expression distribution with the bound receptor
distribution the binding model predicts at selectivity-optimized affinities, for
target and off-target cells.

Figures:
- `raw_vs_bound`: left, raw receptor expression distribution (histogram + KDE);
  right, bound receptor distribution (histogram + KDE) at optimized affinities.
Prints: the optimal selectivity, affinities and Kx*, and the settings.
"""

import numpy as np
from matplotlib import pyplot as plt

from ....selectivity_funcs import get_cell_bindings, optimize_affs
from ... import common, data, style
from . import _hist_common as hc

RECEPTOR = "CD98"
SAMPLE_SIZE = 1000
CELL_TYPE = "pDC"
OFF_TARG_CELL_TYPES = None
DOSE = 1e-10
VALENCIES = np.array([[4]])
STAT = "count"
NORMALIZE_RAW = False  # divide raw counts by the sample's mean count


def makeFigure():
    sample = data.sample_cells(
        SAMPLE_SIZE, CELL_TYPE, offTargCellTypes=OFF_TARG_CELL_TYPES
    )
    targ_mask = (sample["Cell Type"] == CELL_TYPE).to_numpy()
    counts = sample[RECEPTOR].to_numpy()
    opt = optimized_binding(counts, targ_mask)
    print(
        f"Optimized selectivity: {1 / opt['selec']:.4f}, "
        f"Optimal affinities (log10 M): {[f'{a:.2f}' for a in opt['affs']]}, "
        f"Optimal Kx*: {opt['Kx_star']:.2e}"
    )
    print(
        f"Receptor {RECEPTOR}, target {CELL_TYPE}, {SAMPLE_SIZE} cells, "
        f"dose {DOSE}, valencies {VALENCIES.tolist()}"
    )

    raw = counts / counts.mean() if NORMALIZE_RAW else counts
    width, height = style.FIGSIZE["single_panel"]
    fig, (ax_raw, ax_bound) = plt.subplots(
        1, 2, figsize=(2 * width, height), layout="constrained"
    )
    for ax, values in ((ax_raw, raw), (ax_bound, opt["bound"])):
        for mask, color, label in (
            (targ_mask, style.COLORS["target"], CELL_TYPE),
            (~targ_mask, style.COLORS["off_target"], "Off-target"),
        ):
            hc.hist_kde(ax, values[mask], color, label, STAT, edgecolor="black")
        ax.set_ylabel(hc.STAT_LABELS[STAT])
        ax.legend(loc="upper right")
    ax_raw.set_xlabel(
        "Normalized receptor count"
        if NORMALIZE_RAW
        else f"Number of {RECEPTOR} Antibodies"
    )
    ax_bound.set_xlabel(f"Bound {RECEPTOR}")
    return {"raw_vs_bound": fig}


@common.cache
def optimized_binding(
    counts: np.ndarray,
    targ_mask: np.ndarray,
    dose: float = DOSE,
    valencies: np.ndarray = VALENCIES,
) -> dict:
    """Selectivity-optimal affinities and Kx* for one receptor's `counts`, and
    each cell's bound receptor amount at them."""
    selec, affs, Kx_star = optimize_affs(
        counts[targ_mask].reshape(-1, 1),
        counts[~targ_mask].reshape(-1, 1),
        dose,
        valencies=valencies,
    )
    bound = get_cell_bindings(
        recCounts=counts.reshape(-1, 1),
        monomerAffs=np.array(affs),
        dose=dose,
        valencies=valencies,
        Kx_star=Kx_star,
    )
    return {"selec": selec, "affs": affs, "Kx_star": Kx_star, "bound": bound[:, 0]}
