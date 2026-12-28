"""Candidate replacements for the overall mean, and whether any has a natural cutoff.

A filter needs a statistic whose distribution over ADTs separates into
something worth keeping and something worth dropping. These are the candidates:
four summaries of an ADT's upper tail across cells, and, for comparison, the
per-group alternative of the highest mean within a cell type.

Each panel marks the widest gap in the sorted values (ignoring the outer 5% at
each end, which one stray ADT would otherwise dominate) and reports whether a
two-component Gaussian mixture on the log values beats a one-component fit by
BIC. A metric with a real cutoff would show a wide gap and a positive dBIC. Read
both with care for the metrics that are counts rather than averages (the two
percentiles and the IQR): those take integer values, so neighbouring ADTs sit
on a lattice and both the gaps and the mixture fit pick up that granularity
rather than any biology.

Figures:
- `outlier_metrics`: the distribution over ADTs of each candidate metric.
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from ... import common, data, style
from . import _filter_common as fc

TAIL_QUANTILE = 0.95  # cells at or above this quantile form an ADT's upper tail
METRIC_LABELS = {
    "max": "Highest single-cell count",
    "p999": "99.9th percentile count",
    "p95": "95th percentile count",
    "tail_mean": "Mean of cells above the 95th percentile",
    "iqr": "Interquartile range of counts",
    "top_cell_type_mean": "Highest cell-type mean (per-group option)",
}
HIST_BINS = 30
GAP_SEARCH_MARGIN = 0.05  # fraction of ADTs ignored at each end of the gap search
LAYOUT = [["max", "p999", "p95"], ["tail_mean", "iqr", "top_cell_type_mean"]]
FIGURE_HEIGHT = 4.2  # in


def makeFigure():
    metrics = outlier_metrics()
    fig, axd = common.panel_figure(LAYOUT, height=FIGURE_HEIGHT)
    for name, ax in axd.items():
        metric_distribution(ax, metrics[name], METRIC_LABELS[name])
        ax.set_ylabel("ADTs" if ax in (axd["max"], axd["tail_mean"]) else "")
    common.label_panels(fig, axd)
    return {"outlier_metrics": fig}


@common.cache
def outlier_metrics(
    cell_categorization: str = data.CELL_CATEGORIZATION,
    tail_quantile: float = TAIL_QUANTILE,
) -> pd.DataFrame:
    """Each candidate metric of every ADT's upper tail, plus the highest mean
    within a cell type."""
    cells = fc.cite(cell_categorization)
    counts = cells.drop(columns="Cell Type")
    values = counts.to_numpy(dtype=float)
    q25, q75, tail_cut, p999 = np.quantile(
        values, [0.25, 0.75, tail_quantile, 0.999], axis=0
    )
    tail_mean = [
        col[col >= cut].mean() for col, cut in zip(values.T, tail_cut, strict=True)
    ]
    per_type = counts.groupby(cells["Cell Type"].to_numpy()).mean()
    return pd.DataFrame(
        {
            "max": counts.max(),
            "p999": p999,
            "p95": tail_cut,
            "tail_mean": tail_mean,
            "iqr": q75 - q25,
            "top_cell_type_mean": per_type.max(),
        },
        index=counts.columns,
    )


def metric_distribution(ax, values: pd.Series, label: str) -> None:
    """How one metric distributes over the ADTs, with the widest gap in it
    marked: a filter on this metric would want to cut at such a gap."""
    positive = np.log10(values[values > 0].to_numpy())
    ax.hist(positive, bins=HIST_BINS, color=style.COLORS["off_target"])
    gap, gap_at = widest_gap(positive)
    ax.axvline(gap_at, color=fc.THRESHOLD_LINE_COLOR, ls="--", lw=style.LINE_WIDTH)
    ax.set_title(label, fontsize=style.FONT_SIZE_ANNOT)
    ax.set_xlabel("Metric value")
    ax.annotate(
        f"widest gap {gap:.2f} dex\nat {10**gap_at:.3g}\n"
        f"$\\Delta$BIC {mixture_delta_bic(positive):+.0f}"
        + (f"\n{(values <= 0).sum()} ADTs at 0" if (values <= 0).any() else ""),
        (0.97, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=style.FONT_SIZE_ANNOT,
    )
    ticks = [t for t in range(int(positive.min()), int(positive.max()) + 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10**t:g}" for t in ticks])


def widest_gap(log_values: np.ndarray) -> tuple[float, float]:
    """The widest spacing between neighbouring ADTs, and where it falls,
    ignoring the sparse ends where a single stray ADT would win."""
    ordered = np.sort(log_values)
    margin = int(GAP_SEARCH_MARGIN * len(ordered))
    middle = ordered[margin : len(ordered) - margin]
    gaps = np.diff(middle)
    widest = int(gaps.argmax())
    return gaps[widest], middle[widest] + gaps[widest] / 2


def mixture_delta_bic(log_values: np.ndarray) -> float:
    """How much better a two-component Gaussian mixture fits than one
    component, in BIC: positive means the values look like two groups."""
    sample = log_values.reshape(-1, 1)
    fits = [GaussianMixture(n, random_state=0).fit(sample).bic(sample) for n in (1, 2)]
    return fits[0] - fits[1]
