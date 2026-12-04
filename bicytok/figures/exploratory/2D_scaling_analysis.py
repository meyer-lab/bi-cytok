"""2D receptor scaling analysis: selectivity, EMD and KL divergence.

Scaling each target receptor of a pair independently over a 2D grid (manuscript
figure S2, figureS_2d_scale_invariance.py) shows the binding model is not scale
invariant in 2D. This module decomposes that scaling into a global (common-mode,
s1 = s2 = s) direction, which the shared Kx_star largely absorbs, and a relative
(differential-mode, s1 = s, s2 = 1/s) direction, which it cannot, comparing the raw
model with global geometric-mean Kx_star scaling along each (the heatmap's diagonal
and, for a range symmetric about 1, anti-diagonal, sampled more finely). Then, since
expression matching is scale invariant by construction, it matches the signal and
both targets to a common reference level (`EXPR_MATCH`: "mean" or "non-zero mean")
and sweeps that level, putting the pairs on a common footing.

Figures:
- `scale_correction`: selectivity along the global (left) and relative (right)
  scaling directions, one row per receptor pair, comparing the raw model (affinities
  and Kx_star only) with global geometric-mean Kx_star scaling; the dashed line
  marks the unscaled reference (s = 1) and y-limits are shared within each row.
- `expression_matching`: selectivity under expression matching vs the common
  reference level the signal and both targets are matched to, one line per
  receptor pair.
Prints: the scaling grid, receptor pairs and model settings.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ...imports import match_receptor_abundances
from .. import common, style
from ..figureS_2d_scale_invariance import (
    AFFINITY_BOUNDS,
    CELL_CATEGORIZATION,
    DOSE,
    INIT_1D,
    INIT_2D,
    KX_STAR_BOUNDS,
    RECEPTOR_PAIRS,
    SAMPLE_SIZE,
    SCALE_FACTORS,
    SIGNAL_RECEPTOR,
    SIGNAL_VALENCY,
    TARG_CELL,
    Model,
    global_kx_pool,
    sample_cells,
)

DIAG_SCALES = np.logspace(-3.0, 3.0, num=9)
EXPR_MATCH_SCALES = np.logspace(1, 4, num=9)
EXPR_MATCH = "mean"
# TODO: the qmd also compared per-receptor 1D-Kx scaling ("per_rec_kx"), which called
# get_Kx_scale, defined nowhere in the repo; its curve was always NaN, so it is dropped.
SCHEMES = {
    "raw": ("Raw (Kx* only)", "C3", "o"),
    "global_kx": ("Global gmean Kx* scaling", "C2", "^"),
}
DIRECTIONS = {
    "global": "Global ($s_1 = s_2 = s$)",
    "relative": "Relative ($s_1 = s$, $s_2 = 1/s$)",
}
REFERENCE_ALPHA = 0.4
LEGEND_WIDTH = 1.1  # in, added beside the expression matching panel


def makeFigure():
    figs = {
        "scale_correction": scale_correction_figure(correction_curves()),
        "expression_matching": expression_matching_figure(expr_match_curves()),
    }
    pairs = ", ".join(f"{a} + {b} (valency {v * 2})" for a, b, v in RECEPTOR_PAIRS)
    print(
        f"2D scaling of {TARG_CELL} targeting over a {len(SCALE_FACTORS)}x"
        f"{len(SCALE_FACTORS)} grid of scale factors ({SCALE_FACTORS[0]:.0e} to "
        f"{SCALE_FACTORS[-1]:.0e}) on {SAMPLE_SIZE} sampled cells.\n"
        f"Signal receptor {SIGNAL_RECEPTOR} (valency {SIGNAL_VALENCY}) in the binding "
        f"model but not scaled. Pairs: {pairs}. Affinity bounds {AFFINITY_BOUNDS}, "
        f"Kx_star bounds {KX_STAR_BOUNDS}.\n"
        "EMD and KL divergence on raw 2D receptor counts: KL divergence is expected to "
        "be scale invariant; raw EMD varies with differential scaling."
    )
    return figs


def scale_correction_figure(curves: pd.DataFrame):
    """Selectivity along the global and relative scaling directions per scheme,
    one row per pair, y-limits shared within a row."""
    pairs = list(curves["pair"].unique())
    fig, axes = plt.subplots(
        len(pairs),
        len(DIRECTIONS),
        figsize=(style.FIGURE_WIDTH_DOUBLE, 1.8 * len(pairs)),
        layout="constrained",
        sharey="row",
        squeeze=False,
    )
    for row, pair in zip(axes, pairs, strict=True):
        for ax, (direction, title) in zip(row, DIRECTIONS.items(), strict=True):
            sub = curves[(curves["pair"] == pair) & (curves["direction"] == direction)]
            for scheme, (label, color, marker) in SCHEMES.items():
                ax.plot(sub["s"], sub[scheme], marker=marker, color=color, label=label)
            ax.set_xscale("log")
            ax.axvline(1.0, ls="--", color="black", alpha=REFERENCE_ALPHA)
            ax.set_xlabel("Scale factor $s$")
            ax.set_ylabel("Optimal selectivity")
            ax.set_title(f"{pair}: {title}")
    axes[0, 0].legend()
    return fig


def expression_matching_figure(curves: pd.DataFrame):
    width, height = style.FIGSIZE["single_panel"]
    fig, ax = plt.subplots(figsize=(width + LEGEND_WIDTH, height), layout="constrained")
    colors = style.categorical_colors(curves["pair"].nunique())
    for color, (pair, sub) in zip(
        colors, curves.groupby("pair", sort=False), strict=True
    ):
        ax.plot(sub["level"], sub["selectivity"], marker="o", color=color, label=pair)
    ax.set_xscale("log")
    ax.set_xlabel("Matched reference level")
    ax.set_ylabel("Optimal selectivity")
    ax.legend(title="Receptor pair", loc="upper left", bbox_to_anchor=(1, 1))
    return fig


def _try_selectivity(model, *args, label: str) -> float:
    try:
        return model.pair_selectivity(*args)
    except Exception as e:
        print(f"Optimization failed for {label}: {e}")
        return np.nan


@common.cache
def correction_curves(
    receptor_pairs: list = RECEPTOR_PAIRS,
    scales: np.ndarray = DIAG_SCALES,
    schemes: tuple = tuple(SCHEMES),
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
    signal: str = SIGNAL_RECEPTOR,
    signal_valency: int = SIGNAL_VALENCY,
    dose: float = DOSE,
    affinity_bounds: tuple = AFFINITY_BOUNDS,
    kx_star_bounds: tuple = KX_STAR_BOUNDS,
    init_1d: tuple = INIT_1D,
    init_2d: tuple = INIT_2D,
) -> pd.DataFrame:
    """Selectivity per scheme as both targets are scaled by s (global) or by s
    and 1/s (relative)."""
    sample, targ_mask = sample_cells(targ_cell, sample_size, cell_categorization)
    pool = global_kx_pool(
        targ_cell,
        sample_size,
        cell_categorization,
        signal,
        signal_valency,
        dose,
        affinity_bounds,
        kx_star_bounds,
        init_1d,
    )
    model = Model(
        targ_mask,
        signal_valency,
        dose,
        affinity_bounds,
        kx_star_bounds,
        init_1d,
        init_2d,
        pool,
    )
    sig = sample[signal].to_numpy()
    rows = []
    for rec1, rec2, valency in receptor_pairs:
        base1, base2 = sample[rec1].to_numpy(), sample[rec2].to_numpy()
        for s in scales:
            for direction, (tar1, tar2) in {
                "global": (base1 * s, base2 * s),
                "relative": (base1 * s, base2 / s),
            }.items():
                row = {"pair": f"{rec1} + {rec2}", "direction": direction, "s": s}
                for scheme in schemes:
                    row[scheme] = _try_selectivity(
                        model,
                        sig,
                        tar1,
                        tar2,
                        rec1,
                        rec2,
                        valency,
                        scheme,
                        label=f"{row['pair']}, {direction}, s={s:.1e}, {scheme}",
                    )
                rows.append(row)
    return pd.DataFrame(rows)


@common.cache
def expr_match_curves(
    receptor_pairs: list = RECEPTOR_PAIRS,
    levels: np.ndarray = EXPR_MATCH_SCALES,
    expr_match: str = EXPR_MATCH,
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
    signal: str = SIGNAL_RECEPTOR,
    signal_valency: int = SIGNAL_VALENCY,
    dose: float = DOSE,
    affinity_bounds: tuple = AFFINITY_BOUNDS,
    kx_star_bounds: tuple = KX_STAR_BOUNDS,
    init_2d: tuple = INIT_2D,
) -> pd.DataFrame:
    """Raw-model selectivity of each pair with the signal and both targets
    matched to each reference level."""
    sample, targ_mask = sample_cells(targ_cell, sample_size, cell_categorization)
    model = Model(
        targ_mask, signal_valency, dose, affinity_bounds, kx_star_bounds, (), init_2d
    )
    rows = []
    for rec1, rec2, valency in receptor_pairs:
        rec_mat = sample[[signal, rec1, rec2]].to_numpy()
        for level in levels:
            sig, tar1, tar2 = match_receptor_abundances(rec_mat, expr_match, level).T
            rows.append(
                {
                    "pair": f"{rec1} + {rec2}",
                    "level": level,
                    "selectivity": _try_selectivity(
                        model,
                        sig,
                        tar1,
                        tar2,
                        rec1,
                        rec2,
                        valency,
                        label=f"{rec1} + {rec2}, level={level:.1e}",
                    ),
                }
            )
    return pd.DataFrame(rows)
