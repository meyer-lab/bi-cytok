"""Binding model scaling factor analysis.

How a conversion factor applied to one receptor's raw counts affects the binding
model optimized for Treg selectivity (signal receptor CD122, one target receptor
at a time). Selectivity, EMD and KL divergence against the factor are figure 2's
scaling panels. All figures share a black dashed vertical line at conversion
factor = 1 (no scaling reference), one line per target receptor.

Figures:
- `scale_targ_binding`: target receptor binding vs conversion factor (on-target
  solid, off-target dashed).
- `scale_sig_binding`: signal receptor binding vs conversion factor (on-target
  solid, off-target dashed); carries the legend shared with `scale_targ_binding`.
- `scale_target_aff`: optimal target receptor affinity vs conversion factor.
- `scale_signal_aff`: optimal signal receptor affinity vs conversion factor.
- `scale_kx_star`: optimal Kx_star vs conversion factor.
"""

import matplotlib.pyplot as plt

from .. import style
from ..figure2 import scale_line, scaling_metrics

PANELS = {
    "scale_targ_binding": ("targ_bound_tar", "Average Bound\nTarget Receptors", True),
    "scale_sig_binding": ("targ_bound_sig", "Average Bound\nSignal Receptors", True),
    "scale_target_aff": ("target_aff", "Optimal Affinity (log10 Ka)", False),
    "scale_signal_aff": ("signal_aff", "Optimal Affinity (log10 Ka)", False),
    "scale_kx_star": ("kx_star", "Optimal Kx_star (log10 M)", False),
}  # figure: (metric, y label, log y)
OFF_TARGET = {"targ_bound_tar": "off_bound_tar", "targ_bound_sig": "off_bound_sig"}
# The binding panels share one legend, beside the signal binding panel
OUTSIDE_LEGEND = {"scale_sig_binding"}
NO_LEGEND = {"scale_targ_binding"}
LEGEND_WIDTH = 1.6  # in, added to a figure for its outside legend


def makeFigure():
    scale = scaling_metrics()
    figs = {}
    for name, (metric, ylabel, log_y) in PANELS.items():
        off_metric = OFF_TARGET.get(metric)
        outside = name in OUTSIDE_LEGEND
        width, height = style.FIGSIZE["single_panel"]
        fig, ax = plt.subplots(
            figsize=(width + LEGEND_WIDTH * outside, height), layout="constrained"
        )
        scale_line(ax, scale, metric, ylabel, log_y, off_metric)
        if name not in NO_LEGEND:
            ax.legend(
                title="Cell Type: Target Receptor" if off_metric else "Target Receptor",
                **(dict(loc="center left", bbox_to_anchor=(1, 0.5)) if outside else {}),
            )
        figs[name] = fig
    return figs
