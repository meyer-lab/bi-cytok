"""Bootstrap analysis of metrics across target cell proportions.

Bootstrap variability of KL divergence, EMD and binding-model selectivity of
a Treg target receptor pair as the proportion of target cells varies at a
fixed total sample size; the metric box plots are figure 2's proportion
panels.

Figures:
- `affinities`: bootstrap variation in optimal affinities across target cell
  proportions, grouped by affinity type.
Prints: average computation times for binding model optimization and distance
metric calculations per proportion, and the settings.
"""

import matplotlib.pyplot as plt

from ... import style
from ...figure2 import (
    DOSE,
    PROPORTION_GROUPS,
    PROPORTION_RESAMPLES,
    PROPORTION_TOTAL,
    SIGNAL_RECEPTOR,
    TARG_CELL,
    TARGETS,
    affinity_box,
    bootstrap_metrics,
)


def makeFigure():
    metrics = bootstrap_metrics(PROPORTION_GROUPS, PROPORTION_RESAMPLES)
    avg_times = metrics.groupby("key")[["model_time", "distance_metric_time"]].mean()
    print(avg_times.rename_axis("target_proportion").to_string())
    print(
        f"Total sample size {PROPORTION_TOTAL}, target {TARG_CELL}, signal "
        f"{SIGNAL_RECEPTOR}, targets {TARGETS}, dose {DOSE}, {PROPORTION_RESAMPLES} "
        f"resamples per proportion of {list(PROPORTION_GROUPS)}"
    )

    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    affinity_box(ax, metrics, "Target Cell Proportion")
    return {"affinities": fig}
