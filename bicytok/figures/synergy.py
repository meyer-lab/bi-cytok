"""Receptor synergy in a 2D scan: a pair (A, B) is synergistic for a target cell
type when its metric beats both receptors targeted alone,
metric(A, B) > max(metric(A, A), metric(B, B)); its synergy gain is the margin."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize

from . import data, style

SCAN = "selec"
COLUMN = "Selectivity"
EXCLUDE_CELL_TYPES = [
    "CD4 Proliferating",  # low abundance
    "CD8 Proliferating",  # low abundance
    "cDC1",  # dominates top gain pairs
]
SCATTER_LIM = (0.475, 1.01)
SCATTER_ALPHA = 0.5
# Non-synergistic pairs (gain <= 0) are clipped to the flat neutral end
SYNERGY_CMAP = LinearSegmentedColormap.from_list(
    "synergy_gain", [style.COLORS["neutral"], style.COLORS["declined"]]
)


def synergy_pairs(
    scan_key: str = SCAN,
    column: str = COLUMN,
    exclude_cell_types: tuple = tuple(EXCLUDE_CELL_TYPES),
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Every evaluable pair of distinct target receptors per target cell type
    (`cell_type`, `rec1`, `rec2`, `pair_metric`, `mono_rec1`, `mono_rec2`,
    `synergy_gain`, `synergistic`), and per cell type the monospecific metric
    of each valid receptor (non-NaN, not the signal receptor). Symmetric scans
    use the lower triangle; asymmetric scans treat (A, B) and (B, A) as
    distinct pairs."""
    scan = data.load_scan(scan_key)
    receptors = np.array(scan.receptors)
    n = len(receptors)
    keep = receptors != data.SIGNAL_RECEPTOR
    i, j = np.where(~np.eye(n, dtype=bool)) if scan.asym else np.tril_indices(n, k=-1)
    i, j = i[keep[i] & keep[j]], j[keep[i] & keep[j]]

    frames, monos = [], {}
    for k, cell_type in enumerate(scan.cell_types):
        if cell_type in exclude_cell_types:
            continue
        metric = scan.metrics[column][:, :, k]
        mono = np.diag(metric)
        pair = metric[i, j]
        if not scan.asym:  # fall back to the other triangle
            pair = np.where(np.isnan(pair), metric[j, i], pair)
        frames.append(
            pd.DataFrame(
                {
                    "cell_type": cell_type,
                    "rec1": receptors[i],
                    "rec2": receptors[j],
                    "pair_metric": pair,
                    "mono_rec1": mono[i],
                    "mono_rec2": mono[j],
                }
            ).dropna()
        )
        valid = keep & ~np.isnan(mono)
        monos[cell_type] = dict(zip(receptors[valid], mono[valid], strict=True))
    pairs = pd.concat(frames, ignore_index=True)
    pairs["synergy_gain"] = pairs["pair_metric"] - pairs[
        ["mono_rec1", "mono_rec2"]
    ].max(axis=1)
    pairs["synergistic"] = pairs["synergy_gain"] > 0
    return pairs, monos


def synergy_scatter(ax: Axes, pairs: pd.DataFrame, metric: str = COLUMN):
    """Every pair at (max monospecific metric, pair metric), colored by synergy
    gain: synergistic pairs lie above the diagonal and redden with gain, the
    rest are a flat gray. Returns the scatter, for a colorbar."""
    x = pairs[["mono_rec1", "mono_rec2"]].max(axis=1)
    y = pairs["pair_metric"]
    points = ax.scatter(
        x,
        y,
        s=style.POINT_SIZE_XS,
        c=pairs["synergy_gain"],
        cmap=SYNERGY_CMAP,
        norm=Normalize(vmin=0, vmax=pairs["synergy_gain"].max(), clip=True),
        alpha=SCATTER_ALPHA,
        zorder=2,
        linewidths=0,
        rasterized=True,
    )
    lim = max(x.max(), y.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=style.COLORS["reference_line"], ls="--")
    ax.set_xlim(SCATTER_LIM)
    ax.set_ylim(SCATTER_LIM)
    ax.set_box_aspect(1)
    ax.set_xlabel(f"Max monospecific {metric.lower()}")
    ax.set_ylabel(f"Pair {metric.lower()}")
    return points
