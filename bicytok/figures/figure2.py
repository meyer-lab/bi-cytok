"""Figure 2: A mechanistic model is necessary to evaluate the binding selectivity space.

Bootstrap analysis of the variability in KL divergence, EMD and binding model
selectivity of a Treg target receptor pair (CD27, CD4-1; CD122 signal) across sample
sizes and across target cell proportions at a constant total sample size; the effect
of scaling factors (conversion factors) applied to raw receptor counts on each metric;
and a comparison of the three metrics across all receptor pairs of the scans.

Panels:
- `bootstrap_kl` (a): Bootstrap variation in KL divergence across sample sizes.
- `bootstrap_emd` (b): Bootstrap variation in EMD across sample sizes.
- `bootstrap_selec` (c): Bootstrap variation in selectivity across sample sizes.
- `proportion_kl` (d): Bootstrap variation in KL divergence across target cell
  proportions.
- `proportion_emd` (e): Bootstrap variation in EMD across target cell proportions.
- `proportion_selec` (f): Bootstrap variation in selectivity across target cell
  proportions.
- `scale_selec` (g): Binding-model selectivity versus conversion factor (log scale),
  one line per target receptor; a black dashed line marks no scaling.
- `scale_emd` (h): EMD versus conversion factor (log scale).
- `scale_kl` (i): KL divergence versus conversion factor.
- `scan_emd_kl` (j): KL divergence versus EMD across target cell types; each point
  is a receptor pair for a given cell type, and the top pair per axis is starred.
- `scan_selec_kl` (k): KL divergence versus binding-model selectivity across target
  cell types; each point is a receptor pair for a given cell type, and the top pair
  per axis is starred.
- `scan_selec_emd` (l): EMD versus binding-model selectivity across target cell
  types; each point is a receptor pair for a given cell type, and the top pair per
  axis is starred.
A shared cell type legend sits below the scan panels.
"""

import time

import numpy as np
import pandas as pd
import seaborn as sns

from ..distance_metric_funcs import KL_EMD_2D, calculate_KL_EMD
from ..imports import importCITE, sample_receptor_abundances
from ..selectivity_funcs import get_cell_bindings, optimize_affs
from . import common, data, plots, style

LAYOUT = [
    ["bootstrap_kl", "bootstrap_emd", "bootstrap_selec"],
    ["proportion_kl", "proportion_emd", "proportion_selec"],
    ["scale_selec", "scale_emd", "scale_kl"],
    ["scan_emd_kl", "scan_selec_kl", "scan_selec_emd"],
    ["_cell_types"] * 3,
]
HEIGHT_RATIOS = [1, 1, 1, 1.3, 0.55]
HEIGHT = style.FIGURE_HEIGHT_MAX

TARG_CELL = "Treg"
SIGNAL_RECEPTOR = "CD122"
TARGETS = ["CD27", "CD4-1"]
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
SEED = 0

# Bootstrap: metric spread over resamples of fixed size, then of fixed total
# size with a varying target cell proportion
SAMPLE_SIZES = [50, 100, 500, 1000, 5000]
SAMPLE_SIZE_RESAMPLES = 50
PROPORTION_TOTAL = 2500
TARGET_PROPORTIONS = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
PROPORTION_RESAMPLES = 10
BOOTSTRAP_INIT = [6.0, 7.0, 7.0, -9.0]
SAMPLE_SIZE_GROUPS = {s: (s // 2, s - s // 2) for s in SAMPLE_SIZES}
PROPORTION_GROUPS = {
    p: (int(PROPORTION_TOTAL * p), PROPORTION_TOTAL - int(PROPORTION_TOTAL * p))
    for p in TARGET_PROPORTIONS
}

# Scale invariance: metrics as one receptor's counts are multiplied by a factor
SCALE_SAMPLE_SIZE = 1000
SCALE_RECEPTORS = ["CD25", "CD4-1", "CD27"]
SCALE_VALENCY = 1
CONVERSION_FACTORS = np.logspace(-1, 8, num=10)
SCALE_INIT = [6.0, 7.0, -9.0]

SCAN_PANELS = {
    "scan_emd_kl": ("EMD", "KL"),
    "scan_selec_kl": ("Selectivity", "KL"),
    "scan_selec_emd": ("Selectivity", "EMD"),
}

AFFINITIES = ["aff1", "aff2", "aff3"]  # bootstrap_metrics' signal, target affinities
METRIC_LABELS = {"KL_div": "KL Divergence", "EMD": "EMD", "selectivity": "Selectivity"}


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT, height_ratios=HEIGHT_RATIOS)

    boot = bootstrap_metrics(SAMPLE_SIZE_GROUPS, SAMPLE_SIZE_RESAMPLES)
    prop = bootstrap_metrics(PROPORTION_GROUPS, PROPORTION_RESAMPLES)
    for metric, name in (("KL_div", "kl"), ("EMD", "emd"), ("selectivity", "selec")):
        bootstrap_box(axd[f"bootstrap_{name}"], boot, metric, "Sample Size")
        bootstrap_box(axd[f"proportion_{name}"], prop, metric, "Target Cell Proportion")

    scale = scaling_metrics()
    scale_line(axd["scale_selec"], scale, "selectivity", "Optimal Selectivity", True)
    scale_line(axd["scale_emd"], scale, "EMD", "EMD", True)
    scale_line(axd["scale_kl"], scale, "KL_div", "KL Divergence", False)
    axd["scale_selec"].legend(title="Target Receptor")

    cell_types = set()
    for panel, (a, b) in SCAN_PANELS.items():
        df = data.metric_comparison(a, b)
        plots.metric_comparison_scatter(
            axd[panel], df, data.METRICS[a][2], data.METRICS[b][2]
        )
        cell_types.update(df["cell_type"])
    plots.cell_type_legend(axd["_cell_types"], cell_types, ncol=6)

    common.label_panels(fig, axd)
    return fig


def bootstrap_box(ax, metrics: pd.DataFrame, metric: str, xlabel: str) -> None:
    sns.boxplot(metrics, x="key", y=metric, color=style.COLORS[TARG_CELL], ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRIC_LABELS[metric])
    style.set_tick_count(ax, n_x=None)


def affinity_box(ax, metrics: pd.DataFrame, xlabel: str) -> None:
    """Optimal affinities (signal, target 1, target 2) of `bootstrap_metrics`."""
    affs = metrics.melt(
        id_vars="key", value_vars=AFFINITIES, var_name="Affinity", value_name="Value"
    )
    sns.boxplot(
        affs,
        x="key",
        y="Value",
        hue="Affinity",
        palette=style.categorical_colors(len(AFFINITIES)),
        ax=ax,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Affinity Value")
    ax.legend(title="Affinity")


def scale_line(
    ax,
    scale: pd.DataFrame,
    metric: str,
    ylabel: str,
    log_y: bool,
    off_metric: str | None = None,
):
    """`metric` against conversion factor per receptor, with `off_metric`
    (the off-target counterpart) dashed if given."""
    prefix = f"{TARG_CELL}: " if off_metric else ""
    for color, (receptor, sub) in zip(
        style.categorical_colors(len(SCALE_RECEPTORS)),
        scale.groupby("receptor", sort=False),
        strict=True,
    ):
        ax.plot(
            sub["factor"],
            sub[metric],
            marker="o",
            color=color,
            label=f"{prefix}{receptor} (Valency: {SCALE_VALENCY * 2})",
        )
        if off_metric:
            ax.plot(
                sub["factor"],
                sub[off_metric],
                marker="x",
                ls="--",
                color=color,
                label=f"Non-{TARG_CELL}: {receptor}",
            )
    ax.axvline(1, ls="--", color="black", alpha=0.5)
    ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Conversion Factor")
    ax.set_ylabel(ylabel)


@common.cache
def bootstrap_metrics(
    group_sizes: dict,
    resamples: int,
    targ_cell: str = TARG_CELL,
    signal: str = SIGNAL_RECEPTOR,
    targets: tuple = tuple(TARGETS),
    dose: float = DOSE,
    seed: int = SEED,
    cell_categorization: str = CELL_CATEGORIZATION,
    init_vals: tuple = tuple(BOOTSTRAP_INIT),
) -> pd.DataFrame:
    """KL divergence, EMD, selectivity and optimal affinities (signal, target
    1, target 2) of the target receptor pair, and the time each metric took,
    over `resamples` resamples (with replacement) of each `key: (target cells,
    off-target cells)` in `group_sizes`."""
    cite, cell_types = importCITE(cell_categorization)
    df = cite[[signal, *targets]].assign(**{"Cell Type": cell_types})
    is_targ = df["Cell Type"] == targ_cell
    rng = np.random.default_rng(seed)
    rows = []
    for key, (n_targ, n_off) in group_sizes.items():
        for _ in range(resamples):
            sample = pd.concat(
                [
                    df[is_targ].sample(
                        min(n_targ, is_targ.sum()), replace=True, random_state=rng
                    ),
                    df[~is_targ].sample(
                        min(n_off, (~is_targ).sum()), replace=True, random_state=rng
                    ),
                ]
            )
            targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
            start = time.time()
            KL_div, EMD = KL_EMD_2D(
                sample[list(targets)].to_numpy(), targ_mask, ~targ_mask, calc_1D=False
            )
            distance_time = time.time() - start
            recs = sample[[signal, *targets]].to_numpy()
            start = time.time()
            opt_selec, opt_affs, _ = optimize_affs(
                targRecs=recs[targ_mask],
                offTargRecs=recs[~targ_mask],
                dose=dose,
                valencies=np.array([[1, 1, 1]]),
                init_vals=np.array(init_vals),
            )
            rows.append(
                {
                    "key": key,
                    "KL_div": KL_div[1, 0],
                    "EMD": EMD[1, 0],
                    "selectivity": 1 / opt_selec,
                    **{f"aff{i + 1}": a for i, a in enumerate(opt_affs)},
                    "model_time": time.time() - start,
                    "distance_metric_time": distance_time,
                }
            )
    return pd.DataFrame(rows)


@common.cache
def scaling_metrics(
    receptors: tuple = tuple(SCALE_RECEPTORS),
    factors: np.ndarray = CONVERSION_FACTORS,
    targ_cell: str = TARG_CELL,
    signal: str = SIGNAL_RECEPTOR,
    n_cells: int = SCALE_SAMPLE_SIZE,
    valency: int = SCALE_VALENCY,
    cell_categorization: str = CELL_CATEGORIZATION,
    init_vals: tuple = tuple(SCALE_INIT),
    dose: float = DOSE,
) -> pd.DataFrame:
    """Selectivity, EMD, KL divergence, optimal affinities and Kx*, and mean
    bound signal/target receptors on target and off-target cells, as each
    receptor's counts are multiplied by each conversion factor."""
    cite, cell_types = importCITE(cell_categorization)
    cite["Cell Type"] = cell_types
    sample = sample_receptor_abundances(cite, n_cells, targ_cell)
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    for receptor in receptors:
        for factor in factors:
            recs = sample[[signal, receptor]].to_numpy() * [1, factor]
            valencies = np.array([[valency, valency]])
            opt_selec, opt_affs, opt_kx_star = optimize_affs(
                targRecs=recs[targ_mask],
                offTargRecs=recs[~targ_mask],
                dose=dose,
                valencies=valencies,
                affinity_bounds=(6, 12),
                Kx_star_bounds=(-15, -3),
                init_vals=np.array(init_vals),
            )
            KL_div, EMD = calculate_KL_EMD(
                recs[targ_mask, 1:], recs[~targ_mask, 1:], reg_strength=None
            )
            bound = get_cell_bindings(recs, opt_affs, dose, valencies, opt_kx_star)
            targ_bound = bound[targ_mask].mean(axis=0)
            off_bound = bound[~targ_mask].mean(axis=0)
            rows.append(
                {
                    "receptor": receptor,
                    "factor": factor,
                    "selectivity": 1 / opt_selec,
                    "EMD": EMD,
                    "KL_div": KL_div,
                    "signal_aff": opt_affs[0],
                    "target_aff": opt_affs[1],
                    "kx_star": opt_kx_star,
                    "targ_bound_sig": targ_bound[0],
                    "off_bound_sig": off_bound[0],
                    "targ_bound_tar": targ_bound[1],
                    "off_bound_tar": off_bound[1],
                }
            )
    return pd.DataFrame(rows)
