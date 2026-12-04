"""Figure S3: Outliers of binding model selectivity against distance metrics.
Compares two receptor scan metrics across all receptor pairs for a chosen target cell
type, identifying and labeling the pairs that are outliers relative to the overall
metric-vs-metric trend. Each point is a receptor pair, categorized by its residual
from the trend (metric 1 or metric 2 higher than expected given the other) or by
being high on both axes independently; the top pairs of each category are labeled.

Panels:
- `kl_selec_treg` (a): Selectivity vs KL divergence, Treg.
- `emd_selec_cd8tcm` (b): Selectivity vs EMD, CD8 TCM.
- `emd_selec_pdc` (c): Selectivity vs EMD, pDC.
A shared category legend (neither, metric 1 outlier, metric 2 outlier, shared
target) sits below the panels.
"""

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.lines import Line2D

from . import common, data, style

# Percentile cutoffs (0-100) per axis: high_pct_1/2 for the "both" category,
# resid_pct_1/2 for the residual (metric 1 / metric 2 outlier) categories. None
# disables the category it drives.
DEFAULT_THRESHOLDS = {
    "high_pct_1": 90,
    "high_pct_2": 90,
    "resid_pct_1": 3,
    "resid_pct_2": 97,
}

# One scatter per comparison: target cell type, two data.METRICS keys, axis
# normalization ("none", "z-score" or "rank") and thresholds
COMPARISONS = {
    "kl_selec_treg": {
        "targ_cell_type": "Treg",
        "metrics": ("Selectivity", "KL"),
        "axis_norm": "none",
        "thresholds": {
            **DEFAULT_THRESHOLDS,
            "high_pct_1": 95,
            "resid_pct_1": 0,
            "resid_pct_2": 96,
        },
    },
    "emd_selec_cd8tcm": {
        "targ_cell_type": "CD8 TCM",
        "metrics": ("Selectivity", "EMD"),
        "axis_norm": "none",
        "thresholds": {**DEFAULT_THRESHOLDS, "resid_pct_1": None, "resid_pct_2": 94},
    },
    "emd_selec_pdc": {
        "targ_cell_type": "pDC",
        "metrics": ("Selectivity", "EMD"),
        "axis_norm": "none",
        "thresholds": {
            **DEFAULT_THRESHOLDS,
            "high_pct_1": 97,
            "high_pct_2": 97,
            "resid_pct_2": None,
        },
    },
}
N_LABEL = 2  # auto-labeled pairs per category
HIGHLIGHT_PAIRS: list[tuple[str, str]] = []  # pairs always labeled
SHOW_TREND_LINES = False  # OLS fit, residual cutoffs and "both" Euclidean cutoff arc
Z_EPS = 1e-9

CATEGORIES = {  # category: (color, legend label)
    "neither": (style.COLORS["outlier_neither"], "Neither"),
    "high_1": (style.COLORS["outlier_metric1"], "Metric 1 outlier"),
    "high_2": (style.COLORS["outlier_metric2"], "Metric 2 outlier"),
    "both": (style.COLORS["outlier_both"], "Shared target"),
}
NEITHER_ALPHA = 0.6
OUTLIER_ALPHA = 0.85
TREND_ALPHA = 0.5
LABEL_STROKE_WIDTH = 1.5
LABEL_MARGIN = 0.2  # axes margins leaving room for the pair labels

LAYOUT = [list(COMPARISONS), ["_legend"] * len(COMPARISONS)]
HEIGHT_RATIOS = [1, 0.12]
HEIGHT = 2.75  # in


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT, height_ratios=HEIGHT_RATIOS)
    for key, comparison in COMPARISONS.items():
        outlier_scatter(axd[key], outliers(comparison))
        axd[key].set_title(comparison["targ_cell_type"])
    outlier_legend(axd["_legend"], ncol=len(CATEGORIES) + 1)
    common.label_panels(fig, axd)
    return fig


def _pct_or_none(series: pd.Series, pct):
    return np.nanpercentile(series, pct) if pct is not None else None


def _z(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / (series.std() + Z_EPS)


def outliers(comparison: dict) -> dict:
    """Both metrics of every receptor pair for the comparison's cell type (`s1`,
    `s2`), their trend residual, category and normalized distance from the
    origin (`r`), and the pairs to label."""
    (metric_1, metric_2), axis_norm = comparison["metrics"], comparison["axis_norm"]
    thresholds = comparison["thresholds"]
    df = data.metric_comparison(metric_1, metric_2, [comparison["targ_cell_type"]])
    df = df.rename(columns={"Receptor_1": "rec1", "Receptor_2": "rec2"})
    assert len(df) > 0, "No receptor pairs with both metrics"
    if axis_norm == "z-score":
        df["s1"], df["s2"] = _z(df["s1"]), _z(df["s2"])
    elif axis_norm == "rank":
        df["s1"], df["s2"] = df["s1"].rank(), df["s2"].rank()
    suffix = {"none": "", "z-score": " (z-score)", "rank": " (rank)"}[axis_norm]

    slope, intercept = np.polyfit(df["s1"], df["s2"], 1)
    df["resid"] = df["s2"] - (slope * df["s1"] + intercept)
    resid_lo = _pct_or_none(df["resid"], thresholds["resid_pct_1"])
    resid_hi = _pct_or_none(df["resid"], thresholds["resid_pct_2"])
    thresh1 = _pct_or_none(df["s1"], thresholds["high_pct_1"])
    thresh2 = _pct_or_none(df["s2"], thresholds["high_pct_2"])
    no_match = pd.Series(False, index=df.index)
    high1 = df["s1"] >= thresh1 if thresh1 is not None else no_match
    high2 = df["s2"] >= thresh2 if thresh2 is not None else no_match
    df["category"] = "neither"
    if resid_lo is not None:
        df.loc[df["resid"] <= resid_lo, "category"] = "high_1"
    if resid_hi is not None:
        df.loc[df["resid"] >= resid_hi, "category"] = "high_2"
    df.loc[high1 & high2, "category"] = "both"
    df["r"] = np.sqrt(_z(df["s1"]) ** 2 + _z(df["s2"]) ** 2)

    user_rows = []
    for a, b in HIGHLIGHT_PAIRS:
        match = df[
            ((df["rec1"] == a) & (df["rec2"] == b))
            | ((df["rec1"] == b) & (df["rec2"] == a))
        ]
        if match.empty:
            print(f"Warning: requested pair ({a}, {b}) not found.")
        else:
            user_rows.append(match.iloc[[0]])
    user_rows = pd.concat(user_rows) if user_rows else df.iloc[:0]
    label_rows = pd.concat(
        [
            df[df["category"] == "high_1"].nsmallest(N_LABEL, "resid"),
            df[df["category"] == "high_2"].nlargest(N_LABEL, "resid"),
            df[df["category"] == "both"].nlargest(N_LABEL, "r"),
            user_rows,
        ]
    ).drop_duplicates(subset=["rec1", "rec2"])
    return {
        "df": df,
        "targ_cell_type": comparison["targ_cell_type"],
        "axis_labels": [data.METRICS[m][2] + suffix for m in comparison["metrics"]],
        "fit": (slope, intercept, resid_lo, resid_hi),
        "user_rows": user_rows,
        "label_rows": label_rows,
    }


def outlier_scatter(ax, res: dict) -> None:
    """One comparison's categorized, labeled receptor pair scatter."""
    df = res["df"]
    for category, (color, _) in CATEGORIES.items():
        sub = df[df["category"] == category]
        neither = category == "neither"
        ax.scatter(
            sub["s1"],
            sub["s2"],
            s=style.POINT_SIZE_BACKGROUND if neither else style.POINT_SIZE_FOREGROUND,
            color=color,
            alpha=NEITHER_ALPHA if neither else OUTLIER_ALPHA,
            zorder=1 if neither else 3 + (category == "both"),
            linewidths=0,
        )
    if not res["user_rows"].empty:
        ax.scatter(
            res["user_rows"]["s1"],
            res["user_rows"]["s2"],
            marker="D",
            s=style.POINT_SIZE_FOREGROUND,
            color=style.COLORS["outlier_user"],
            zorder=6,
        )
    if SHOW_TREND_LINES:
        trend_lines(ax, df, *res["fit"])

    ax.margins(LABEL_MARGIN)
    texts = []
    for _, row in res["label_rows"].iterrows():
        text = ax.text(
            row["s1"],
            row["s2"],
            f"({row['rec1']}, {row['rec2']})",
            fontsize=style.FONT_SIZE_ANNOT,
        )
        text.set_path_effects(
            [pe.withStroke(linewidth=LABEL_STROKE_WIDTH, foreground="white")]
        )
        texts.append(text)
    adjust_text(
        texts,
        x=df["s1"].to_numpy(),
        y=df["s2"].to_numpy(),
        arrowprops=dict(arrowstyle="-", lw=style.LINE_WIDTH_THIN, color="#555555"),
        ax=ax,
    )
    ax.set_xlabel(res["axis_labels"][0])
    ax.set_ylabel(res["axis_labels"][1])
    style.set_tick_count(ax)


def trend_lines(ax, df, slope, intercept, resid_lo, resid_hi) -> None:
    """OLS fit, residual cutoff lines and the "both" category's top-N_LABEL
    Euclidean cutoff arc."""
    x_line = np.array([df["s1"].min(), df["s1"].max()])
    ax.plot(
        x_line,
        slope * x_line + intercept,
        color=style.COLORS["reference_line"],
        alpha=TREND_ALPHA,
        zorder=2,
    )
    for resid, category in ((resid_hi, "high_2"), (resid_lo, "high_1")):
        if resid is not None:
            ax.plot(
                x_line,
                slope * x_line + intercept + resid,
                ls="--",
                color=CATEGORIES[category][0],
                alpha=TREND_ALPHA,
            )
    top_both = df[df["category"] == "both"].nlargest(N_LABEL, "r")
    if len(top_both) == N_LABEL:
        theta = np.linspace(0, np.pi / 2, 200)
        r = top_both["r"].min()
        arc_x = df["s1"].mean() + r * (df["s1"].std() + Z_EPS) * np.cos(theta)
        arc_y = df["s2"].mean() + r * (df["s2"].std() + Z_EPS) * np.sin(theta)
        keep = (arc_x >= ax.get_xlim()[0]) & (arc_y >= ax.get_ylim()[0])
        ax.plot(
            arc_x[keep],
            arc_y[keep],
            ls=":",
            color=CATEGORIES["both"][0],
            alpha=TREND_ALPHA,
            zorder=3,
        )


def outlier_legend(ax, **kwargs) -> None:
    """The categories' legend filling `ax` (metric 1 is the x-axis metric)."""
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=label)
        for c, label in CATEGORIES.values()
    ]
    if HIGHLIGHT_PAIRS:
        handles.append(
            Line2D(
                [],
                [],
                marker="D",
                ls="",
                color=style.COLORS["outlier_user"],
                label="User-specified pairs",
            )
        )
    ax.set_axis_off()
    ax.legend(handles=handles, loc="center", frameon=False, **kwargs)
