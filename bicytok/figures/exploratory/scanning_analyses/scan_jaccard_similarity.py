"""Agreement (Jaccard index) of top-ranked receptor pairs between scan metrics,
per target cell type and absolute top-N threshold (see jaccard.py). The valency
scenario is Figure 4a and the signal-receptor scenario a supplement
(figureS_jaccard_signal.py); here, the remaining scenarios and per-scenario
diagnostics.

Figures:
- `jaccard_metric_agreement`: agreement between the top-ranked receptor pairs of
  binding-model selectivity, EMD, and KL divergence, across target cell types and
  top-N thresholds (box per comparison and top N; dot size scales with valid pairs).
- `jaccard_randomization`: Jaccard index of randomizations (two selectivity scan
  seeds) across target cell types and top-N thresholds.
- `jaccard_normalization`: agreement between selectivity scans on raw and
  expression-normalized counts.
- `jaccard_filt`: overlap between a scan and post-hoc mean-expression filterings
  of it (each metric ranking its own pool, so filtered-out top hits count as lost).
- `lines_<scenario>` (valency, signal, metric_agreement, randomization,
  normalization): per-cell-type Jaccard traces and their mean vs top N, one panel
  per comparison (diagnostic).

Prints: mean Jaccard per comparison and top N for each `lines_` scenario."""

import matplotlib.pyplot as plt
import numpy as np

from ... import jaccard, style

TOP_N_EXTENDED = [5, 10, 50, 100, 500, 1000]
SCENARIOS = {
    # Selectivity vs. distribution metrics (+ KL vs. EMD)
    "metric_agreement": dict(
        metrics={
            "Selectivity": ("selec", "Selectivity"),
            "EMD": ("dist", "EMD"),
            "KL Divergence": ("dist", "KL_Divergence"),
        },
        comparisons=[
            ("Selectivity", "EMD"),
            ("Selectivity", "KL Divergence"),
            ("EMD", "KL Divergence"),
        ],
        top_n_values=jaccard.TOP_N,
        min_valid_pairs_pct=10,
        scale_dot_size=True,
    ),
    "randomization": dict(
        metrics={
            "Replicate 1": ("selec", "Selectivity"),
            "Replicate 2": ("selec_rand41", "Selectivity"),
        },
        comparisons=[("Replicate 1", "Replicate 2")],
        top_n_values=TOP_N_EXTENDED,
    ),
    # Post-hoc NaN-masking of one scan (filt_scan), so retained pairs share
    # identical values on both sides
    "filt_posthoc": dict(
        metrics={
            "All receptors": ("selec", "Selectivity"),
            "Mean filtered 1.5": ("selec_filt1-5", "Selectivity"),
            "Mean filtered 2.0": ("selec_filt2", "Selectivity"),
            "Mean filtered 3.0": ("selec_filt3", "Selectivity"),
        },
        comparisons=[
            ("All receptors", "Mean filtered 1.5"),
            ("All receptors", "Mean filtered 2.0"),
            ("All receptors", "Mean filtered 3.0"),
        ],
        top_n_values=TOP_N_EXTENDED,
    ),
    # Raw vs. non-zero-mean-normalized counts (target mean 100, Kx* bounds -15 to -5)
    "normalization": dict(
        metrics={
            "Raw counts": ("selec", "Selectivity"),
            "Normalized counts": ("selec_norm_filt_100", "Selectivity"),
        },
        comparisons=[("Raw counts", "Normalized counts")],
        top_n_values=TOP_N_EXTENDED,
    ),
}
LINE_PANEL_SIZE = style.FIGSIZE["single_panel"]
BOX_WIDTH_PER_TOP_N = 0.75  # in
BOX_LEGEND_WIDTH = 1.6  # in, for legends right of the axes
BOX_HEIGHT = 2.7  # in
LINE_ALPHA = 0.65
LEGEND_NCOL_PER_PANEL = 2
LEGEND_ROW_HEIGHT = 0.12  # in


def makeFigure():
    res = {
        "valency": jaccard.compute_jaccard(**jaccard.SCENARIOS["valency"]),
        "signal": jaccard.compute_jaccard(**jaccard.SCENARIOS["signal"]),
        "metric_agreement": jaccard.compute_jaccard(**SCENARIOS["metric_agreement"]),
        "randomization": jaccard.compute_jaccard(**SCENARIOS["randomization"]),
        "normalization": jaccard.compute_jaccard(**SCENARIOS["normalization"]),
        "filt": jaccard.compute_raw_topn_overlap(**SCENARIOS["filt_posthoc"]),
    }
    figs = {}
    for name in ("metric_agreement", "randomization", "normalization", "filt"):
        width = BOX_WIDTH_PER_TOP_N * len(res[name]["top_n_values"])
        fig, ax = plt.subplots(
            figsize=(
                width + BOX_LEGEND_WIDTH * res[name]["scale_dot_size"],
                BOX_HEIGHT,
            ),
            layout="constrained",
        )
        jaccard.jaccard_box(ax, res[name])
        figs[f"jaccard_{name}"] = fig
    for name in (
        "valency",
        "signal",
        "metric_agreement",
        "randomization",
        "normalization",
    ):
        figs[f"lines_{name}"] = jaccard_lines(res[name])
        print(f"\n{name}:")
        jaccard_summary(res[name])
    return figs


def jaccard_lines(res: dict):
    """Per-cell-type Jaccard traces and their mean vs. top N, one panel per
    comparison."""
    results, labels = res["results"], res["comp_labels"]
    n_cols = min(len(labels), 3)
    n_rows = int(np.ceil(len(labels) / n_cols))
    ncol = LEGEND_NCOL_PER_PANEL * n_cols
    legend_rows = int(np.ceil((results["cell_type"].nunique() + 1) / ncol))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(
            LINE_PANEL_SIZE[0] * n_cols,
            LINE_PANEL_SIZE[1] * n_rows + legend_rows * LEGEND_ROW_HEIGHT,
        ),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, label in zip(axes.flat, labels, strict=False):
        comp = results[results["comparison"] == label]
        for ct, trace in comp.groupby("cell_type"):
            trace = trace.sort_values("top_n")
            ax.plot(
                trace["top_n"],
                trace["jaccard"],
                color=style.CELL_TYPE_COLORS[ct],
                alpha=LINE_ALPHA,
                marker="o",
                markersize=style.MARKER_SIZE_LINE_BACKGROUND,
                label=ct,
            )
        means = comp.groupby("top_n")["jaccard"].mean()
        ax.plot(
            means.index,
            means.values,
            color=style.COLORS["aggregate"],
            linewidth=style.LINE_WIDTH_AGGREGATE,
            marker="o",
            markersize=style.MARKER_SIZE_LINE_FOREGROUND,
            zorder=5,
            label="Mean",
        )
        ax.set_xscale("log")
        ax.set_xticks(res["top_n_values"], res["top_n_values"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_xlabel("Top N receptor pairs")
        ax.set_title(label, fontsize=style.FONT_SIZE_LEGEND)
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Jaccard index")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=ncol,
    )
    return fig


def jaccard_summary(res: dict) -> None:
    """Print the mean Jaccard per comparison and top N."""
    summary = (
        res["results"]
        .groupby(["top_n", "comparison"])["jaccard"]
        .mean()
        .unstack("comparison")
        .round(3)
    )
    summary.index = [f"Top {n}" for n in summary.index]
    print(summary.to_string())
