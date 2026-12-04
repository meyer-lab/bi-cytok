"""Figure S2: 2D scale invariance. Extends the 1D scaling analysis to examine how
independently scaling two target receptor distributions affects three metrics:
selectivity (binding model), EMD and KL divergence. A 2D grid of scale factors is
swept, applying scale1 to receptor 1 and scale2 to receptor 2 of each pair (Treg
target, CD122 signal).

Panels (a-i; rows: selectivity, EMD, KL divergence; columns: CD25 + CD4-1,
CD25 + CD27, CD4-1 + CD27):
- `<metric>_<receptor 1>_<receptor 2>`: 2D heatmap with scale1 on the y-axis and
  scale2 on the x-axis; color encodes the metric value (EMD on a log color scale) and
  dashed white lines mark the unscaled reference (scale = 1).
"""

from dataclasses import dataclass

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from ..distance_metric_funcs import calculate_KL_EMD
from ..imports import importCITE, sample_receptor_abundances
from ..selectivity_funcs import optimize_affs
from . import common

TARG_CELL = "Treg"
SAMPLE_SIZE = 1000
CELL_CATEGORIZATION = "CellType2"
DOSE = 1e-10
SIGNAL_RECEPTOR = "CD122"
SIGNAL_VALENCY = 1
RECEPTOR_PAIRS = [("CD25", "CD4-1", 1), ("CD25", "CD27", 1), ("CD4-1", "CD27", 1)]
AFFINITY_BOUNDS = (6, 12)
KX_STAR_BOUNDS = (-15, -3)
INIT_2D = (6.0, 7.0, 7.0, -9.0)
INIT_1D = (6.0, 7.0, -9.0)
SCALE_FACTORS = np.logspace(-3, 3, num=5)
# Scale correction in the grid scan: None or "global 1d kx"
# TODO: the qmd's "per-rec 1d kx" option called get_Kx_scale, which is not defined
# anywhere in the repo (never was), so it is left out.
SCALING = None

METRICS = {
    "selectivity": "Optimal selectivity",
    "EMD": "EMD (log scale)",
    "KL_div": "KL divergence",
}
HEATMAP_CMAP = "viridis"
REFERENCE_ALPHA = 0.6
HEIGHT = 6.0  # in


def makeFigure():
    # Panels named <metric>_<receptor 1>_<receptor 2>, e.g. EMD_CD25_CD27
    panels = {
        f"{metric}_{r1}_{r2}": (metric, r1, r2)
        for metric in METRICS
        for r1, r2, _ in RECEPTOR_PAIRS
    }
    layout = [[f"{m}_{r1}_{r2}" for r1, r2, _ in RECEPTOR_PAIRS] for m in METRICS]
    fig, axd = common.panel_figure(layout, HEIGHT)
    grid = grid_scan()
    for name, ax in axd.items():
        metric, rec1, rec2 = panels[name]
        sub = grid[grid["pair"] == f"{rec1} + {rec2}"]
        heatmap(ax, fig, sub.pivot(index="s1", columns="s2", values=metric), metric)
        ax.set_xlabel(f"{rec2} scale factor")
        ax.set_ylabel(f"{rec1} scale factor")
    common.label_panels(fig, axd)
    return fig


def heatmap(ax, fig, values: pd.DataFrame, metric: str) -> None:
    norm = mcolors.LogNorm() if metric == "EMD" else None
    im = ax.imshow(
        values.to_numpy(), origin="lower", aspect="auto", cmap=HEATMAP_CMAP, norm=norm
    )
    fig.colorbar(im, ax=ax, label=METRICS[metric])
    labels = [f"$10^{{{np.log10(s):.3g}}}$" for s in values.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ref = np.argmin(np.abs(values.columns.to_numpy() - 1.0))
    for line in (ax.axhline, ax.axvline):
        line(ref, ls="--", color="white", alpha=REFERENCE_ALPHA)


@dataclass
class Model:
    """Binding model optimization for one cell sample, with the settings every
    optimization here shares."""

    targ_mask: np.ndarray
    signal_valency: int
    dose: float
    affinity_bounds: tuple
    kx_star_bounds: tuple
    init_1d: tuple
    init_2d: tuple
    kx_pool: dict | None = None  # 1D Kx_star per receptor, for global Kx_star scaling

    def optimize(self, rec_mat, valencies, init) -> tuple[float, float]:
        """Optimal selectivity and log10 Kx_star of receptor matrix `rec_mat`."""
        opt_selec, _, kx = optimize_affs(
            targRecs=rec_mat[self.targ_mask],
            offTargRecs=rec_mat[~self.targ_mask],
            dose=self.dose,
            valencies=np.array([valencies]),
            affinity_bounds=self.affinity_bounds,
            Kx_star_bounds=self.kx_star_bounds,
            init_vals=np.array(init),
        )
        return 1 / opt_selec, kx

    def kx_1d(self, sig, target) -> float:
        """Optimal (linear) Kx_star of a monovalent target with the signal receptor."""
        mat = np.column_stack([sig, target])
        return 10 ** self.optimize(mat, [self.signal_valency, 1], self.init_1d)[1]

    def global_kx_factors(self, sig, tar1, tar2, rec1, rec2):
        """Global Kx_star scaling factors for two (possibly scaled) targets: their
        recomputed 1D Kx_star over the geometric mean of the pool's (the other
        receptors' plus these two). The geometric mean, rather than the max, keeps
        one receptor pinned at the Kx_star bound from setting the reference.
        Known limitation: the 1D Kx_star is a confounded, bound-limited proxy for
        receptor scale, so this only partially enforces scale invariance."""
        kx = [self.kx_1d(sig, t) for t in (tar1, tar2)]
        pool = [v for k, v in self.kx_pool.items() if k not in (rec1, rec2)]
        kx_ref = np.exp(np.mean(np.log([*pool, *kx])))
        return kx[0] / kx_ref, kx[1] / kx_ref

    def pair_selectivity(self, sig, tar1, tar2, rec1, rec2, valency, scheme="raw"):
        """Optimal selectivity of [signal, target 1, target 2] counts, raw or with
        global Kx_star scaling (`scheme` "global_kx")."""
        rec_mat = np.column_stack([sig, tar1, tar2]).astype(float)
        if scheme == "global_kx":
            rec_mat[:, 1:] *= self.global_kx_factors(sig, tar1, tar2, rec1, rec2)
        valencies = [self.signal_valency, valency, valency]
        return self.optimize(rec_mat, valencies, self.init_2d)[0]


def sample_cells(targ_cell: str, sample_size: int, cell_categorization: str):
    """Sampled receptor counts and their target cell mask."""
    cite, cell_types = importCITE(cell_categorization)
    cite["Cell Type"] = cell_types
    sample = sample_receptor_abundances(cite, sample_size, targ_cell)
    return sample, (sample["Cell Type"] == targ_cell).to_numpy()


@common.cache
def global_kx_pool(
    targ_cell: str = TARG_CELL,
    sample_size: int = SAMPLE_SIZE,
    cell_categorization: str = CELL_CATEGORIZATION,
    signal: str = SIGNAL_RECEPTOR,
    signal_valency: int = SIGNAL_VALENCY,
    dose: float = DOSE,
    affinity_bounds: tuple = AFFINITY_BOUNDS,
    kx_star_bounds: tuple = KX_STAR_BOUNDS,
    init_1d: tuple = INIT_1D,
) -> dict:
    """Unscaled 1D Kx_star of every receptor, the global Kx_star reference pool."""
    sample, targ_mask = sample_cells(targ_cell, sample_size, cell_categorization)
    model = Model(
        targ_mask, signal_valency, dose, affinity_bounds, kx_star_bounds, init_1d, ()
    )
    pool = {}
    for rec in sample.columns.drop(["Cell Type", signal]):
        try:
            pool[rec] = model.kx_1d(sample[signal], sample[rec])
        except Exception as e:
            print(f"Global 1D Kx optimization failed for {rec}: {e}")
    return pool


@common.cache
def grid_scan(
    receptor_pairs: list = RECEPTOR_PAIRS,
    scale_factors: np.ndarray = SCALE_FACTORS,
    scaling: str | None = SCALING,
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
    """Selectivity, EMD and KL divergence (raw 2D target distributions) of each
    pair with receptor 1 scaled by s1 and receptor 2 by s2."""
    sample, targ_mask = sample_cells(targ_cell, sample_size, cell_categorization)
    pool = None
    if scaling == "global 1d kx":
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
    scheme = "global_kx" if scaling == "global 1d kx" else "raw"
    sig = sample[signal].to_numpy()
    rows = []
    for rec1, rec2, valency in receptor_pairs:
        for s1 in scale_factors:
            for s2 in scale_factors:
                tar1, tar2 = sample[rec1].to_numpy() * s1, sample[rec2].to_numpy() * s2
                targets = np.column_stack([tar1, tar2])
                kl, emd = calculate_KL_EMD(
                    targets[targ_mask], targets[~targ_mask], reg_strength=None
                )
                rows.append(
                    {
                        "pair": f"{rec1} + {rec2}",
                        "s1": s1,
                        "s2": s2,
                        "selectivity": model.pair_selectivity(
                            sig, tar1, tar2, rec1, rec2, valency, scheme
                        ),
                        "EMD": emd,
                        "KL_div": kl,
                    }
                )
    return pd.DataFrame(rows)
