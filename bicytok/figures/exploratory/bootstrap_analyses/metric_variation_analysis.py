"""
Bootstrap variability of KL divergence, EMD and binding-model selectivity of
a Treg target receptor pair across sample sizes (half target, half off-target
cells); the metric box plots are figure 2's bootstrap panels. Here: box plots
of the optimal affinities, and the mean computation time of the distance
metrics and of the selectivity optimization per sample size (also printed).
"""

import matplotlib.pyplot as plt

from ... import style
from ...figure2 import (
    SAMPLE_SIZE_GROUPS,
    SAMPLE_SIZE_RESAMPLES,
    TARG_CELL,
    affinity_box,
    bootstrap_metrics,
)

XLABEL = "Sample Size"
TIMES = {
    "disttime": ("distance_metric_time", "Metric Time\nPer Target Pair (s)", True),
    "selectime": ("model_time", "Selectivity Time\nPer Target Pair (s)", False),
}  # figure: (column, y label, log y)


def makeFigure():
    metrics = bootstrap_metrics(SAMPLE_SIZE_GROUPS, SAMPLE_SIZE_RESAMPLES)
    avg_times = metrics.groupby("key")[["model_time", "distance_metric_time"]].mean()
    print(avg_times.rename_axis("sample_size").to_string())

    figs = {name: new_figure() for name in ("affinities", *TIMES)}
    affinity_box(figs["affinities"].axes[0], metrics, XLABEL)
    for name, (column, ylabel, log_y) in TIMES.items():
        ax = figs[name].axes[0]
        ax.plot(
            avg_times.index,
            avg_times[column],
            marker="o",
            color=style.COLORS[TARG_CELL],
        )
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel(XLABEL)
        ax.set_ylabel(ylabel)
    return figs


def new_figure():
    return plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")[0]
