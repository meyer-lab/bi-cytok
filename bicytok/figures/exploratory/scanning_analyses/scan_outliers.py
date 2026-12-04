"""Receptor scan outlier analysis: diagnostics.

The labeled outlier scatters of binding model selectivity against KL divergence or
EMD (one per comparison) are manuscript figure S3 (figureS_scan_outliers.py). The
receptor-feature and representative-distribution analyses here drill into the
first comparison only.

Figures:
- `receptor_features`: violin plots of simple 1D receptor distribution features
  (target vs off-target, combined per pair), one panel per feature, across the
  scatter categories, titled with the Kruskal-Wallis p.
- `representative_pairs`: joint 2D target / off-target distributions with
  marginals of representative pairs, one row per category: neither (closest to
  the median of both metrics), metric 1 / metric 2 outliers (top by that metric)
  and both (top by normalized distance from the origin).

Prints: each comparison's labeled pairs."""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import gridspec
from matplotlib import pyplot as plt
from scipy import stats

from ....imports import importCITE, sample_receptor_abundances
from ... import data, style
from ...figureS_scan_outliers import CATEGORIES, COMPARISONS, outliers

FEATURE_SAMPLE_SIZE = 2000
FEATURE_PAIR_AGGR = "mean"  # combine a pair's two receptors' features: "max" or "mean"
FEATURES = [
    "Log2 Mean FC",
    "Log10 SD Ratio",
    "Skewness Diff",
    "Tail Enrichment",
    "Outlier Mean Inflation",
    "Off-target Overlap Frac",
    "Off-target CV",
    "Off-target Kurtosis",
    "Off-target Tail Mean Ratio",
]
N_REPR = 5  # representative pairs per category
SIG_THRESHOLD = 0.05
SEED = 0
JITTER = 0.12
VIOLIN_ALPHA = 0.65
STRIP_ALPHA = 0.25
SCATTER_ALPHA = 0.3
HIST_ALPHA = 0.55
HIST_BINS = 40
KDE_LEVELS = 4
KDE_MIN_CELLS = 10
AXIS_PERCENTILE = 99.9
AXIS_PAD = 1.15
ABBREV_LENGTH = 14
CATEGORY_LABELS = {
    "neither": "Neither",
    "high_1": "High\nmetric 1",
    "high_2": "High\nmetric 2",
    "both": "Both",
}


def makeFigure():
    results = {key: outliers(c) for key, c in COMPARISONS.items()}
    for res in results.values():
        print_labeled_pairs(res)

    res = next(iter(results.values()))
    scan = data.METRICS[next(iter(COMPARISONS.values()))["metrics"][0]][0]
    cell_categorization = data.scan_params(scan)["general"]["annotation_type"]
    sample, targ_mask = sample_cells(res["targ_cell_type"], cell_categorization)
    pairs = pair_features(res["df"], receptor_features(sample, targ_mask, res["df"]))
    return {
        "receptor_features": feature_violins(pairs, res),
        "representative_pairs": representative_pairs(sample, targ_mask, res),
    }


def print_labeled_pairs(res: dict) -> None:
    label_1, label_2 = res["axis_labels"]
    summary = (
        res["label_rows"][["rec1", "rec2", "s1", "s2", "r", "category"]]
        .rename(
            columns={
                "rec1": "Receptor 1",
                "rec2": "Receptor 2",
                "s1": label_1,
                "s2": label_2,
                "r": "Euclidean dist. (norm.)",
                "category": "Category",
            }
        )
        .sort_values("Category")
        .round(4)
    )
    print(f"\n=== {label_1} vs. {label_2} (target: {res['targ_cell_type']}) ===")
    print(summary.to_string(index=False))


def sample_cells(targ_cell: str, cell_categorization: str):
    cite, cell_types = importCITE(cell_categorization)
    cite["Cell Type"] = cell_types
    sample = sample_receptor_abundances(
        CITE_DF=cite,
        numCells=min(FEATURE_SAMPLE_SIZE, cite.shape[0]),
        targCellType=targ_cell,
        balance=True,
    )
    return sample, (sample["Cell Type"] == targ_cell).to_numpy()


def receptor_features(sample, targ_mask, df) -> pd.DataFrame:
    """1D target vs. off-target distribution features of each scanned receptor."""
    rows = {}
    for rec in sorted((set(df["rec1"]) | set(df["rec2"])) & set(sample.columns)):
        targ = sample.loc[targ_mask, rec].to_numpy(float)
        off = sample.loc[~targ_mask, rec].to_numpy(float)
        t_mean, o_mean, t_std, o_std = targ.mean(), off.mean(), targ.std(), off.std()
        t_trim = targ[targ <= np.percentile(targ, 95)]
        o_trim = off[off <= np.percentile(off, 95)]
        o_tail = off[off >= np.percentile(off, 95)]
        rows[rec] = {
            "Log2 Mean FC": np.log2(t_mean / o_mean)
            if t_mean > 0 and o_mean > 0
            else np.nan,
            "Log10 SD Ratio": np.log10(t_std / o_std)
            if t_std > 0 and o_std > 0
            else np.nan,
            "Skewness Diff": stats.skew(targ) - stats.skew(off),
            "Tail Enrichment": np.mean(targ > o_mean + 2 * o_std)
            - np.mean(off > o_mean + 2 * o_std),
            "Outlier Mean Inflation": np.log2(t_mean / t_trim.mean())
            - np.log2(o_mean / o_trim.mean())
            if len(t_trim) and t_trim.mean() > 0 and len(o_trim) and o_trim.mean() > 0
            else np.nan,
            "Off-target Overlap Frac": np.mean(off > np.percentile(targ, 90)),
            "Off-target CV": o_std / o_mean if o_mean > 0 else np.nan,
            # Excess kurtosis: sensitive to the rare, extreme off-target cells that inflate KL
            "Off-target Kurtosis": stats.kurtosis(off),
            # Top-5% off-target mean over the overall mean: outlier magnitude vs. bulk
            "Off-target Tail Mean Ratio": o_tail.mean() / o_mean
            if len(o_tail) and o_mean > 0
            else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def pair_features(df, rec_features: pd.DataFrame) -> pd.DataFrame:
    """Each pair's category and its two receptors' features, combined."""
    rec_features = rec_features.reindex(sorted(set(df["rec1"]) | set(df["rec2"])))
    feats = np.stack(
        [rec_features.loc[df[c], FEATURES].to_numpy() for c in ("rec1", "rec2")]
    )
    aggr = np.nanmax if FEATURE_PAIR_AGGR == "max" else np.nanmean
    combined = aggr(feats, axis=0)
    return pd.DataFrame(combined, columns=FEATURES).assign(
        category=df["category"].to_numpy()
    )


def feature_violins(pairs: pd.DataFrame, res: dict):
    """Each feature's distribution per scatter category, with Kruskal-Wallis p."""
    fig, axes = plt.subplots(
        3, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, 6), layout="constrained"
    )
    fig.suptitle(
        f"Target: {res['targ_cell_type']}; metric 1: {res['axis_labels'][0]}, "
        f"metric 2: {res['axis_labels'][1]}; pair aggregation: {FEATURE_PAIR_AGGR}",
        fontsize=style.FONT_SIZE_TITLE,
    )
    rng = np.random.default_rng(SEED)
    for ax, feat in zip(axes.flat, FEATURES, strict=True):
        groups = [
            pairs.loc[pairs["category"] == c, feat].dropna().to_numpy()
            for c in CATEGORIES
        ]
        valid = [i for i, g in enumerate(groups) if len(g) > 1]
        if valid:
            parts = ax.violinplot(
                [groups[i] for i in valid],
                positions=valid,
                showmedians=True,
                showextrema=False,
            )
            for body, i in zip(parts["bodies"], valid, strict=True):
                body.set_facecolor(list(CATEGORIES.values())[i][0])
                body.set_alpha(VIOLIN_ALPHA)
            parts["cmedians"].set_color("black")
        for i, (g, (color, _)) in enumerate(
            zip(groups, CATEGORIES.values(), strict=True)
        ):
            ax.scatter(
                i + rng.uniform(-JITTER, JITTER, len(g)),
                g,
                s=style.POINT_SIZE_BACKGROUND,
                alpha=STRIP_ALPHA,
                color=color,
                linewidths=0,
                zorder=3,
            )
        title = feat
        if len(valid) >= 2:
            p_val = stats.kruskal(*[groups[i] for i in valid]).pvalue
            title += f"\nKW p = {p_val:.1e}"
            ax.title.set_color(
                style.COLORS["target"] if p_val < SIG_THRESHOLD else "gray"
            )
        ax.set_title(title)
        ax.set_xticks(range(len(CATEGORIES)), CATEGORY_LABELS.values())
        ax.grid(axis="x", visible=False)
    return fig


def _abbrev(label: str, maxlen: int = ABBREV_LENGTH) -> str:
    return label if len(label) <= maxlen else label[:maxlen].rstrip() + "…"


def _select_repr(group: pd.DataFrame, category: str) -> pd.DataFrame:
    if category == "neither":
        dist = np.hypot(
            group["s1"] - group["s1"].median(), group["s2"] - group["s2"].median()
        )
        return group.loc[dist.nsmallest(N_REPR).index]
    return group.nlargest(
        N_REPR, {"high_1": "s1", "high_2": "s2", "both": "r"}[category]
    )


def representative_pairs(sample, targ_mask, res: dict):
    """Joint target and off-target distributions, with marginal histograms, of
    each category's representative pairs (one row per category)."""
    df = res["df"]
    df = df[df["rec1"].isin(sample.columns) & df["rec2"].isin(sample.columns)]
    label_1, label_2 = res["axis_labels"]
    fig = plt.figure(figsize=(style.FIGURE_WIDTH_DOUBLE, 7.5), layout="constrained")
    fig.suptitle(
        f"Target: {res['targ_cell_type']} (red: target, blue: off-target)",
        fontsize=style.FONT_SIZE_TITLE,
    )
    outer = gridspec.GridSpec(len(CATEGORIES), N_REPR, figure=fig)
    groups = [
        (targ_mask, style.COLORS["target"]),
        (~targ_mask, style.COLORS["off_target"]),
    ]
    for row, category in enumerate(CATEGORIES):
        reprs = _select_repr(df[df["category"] == category], category)
        for col, (_, pair) in enumerate(reprs.iterrows()):
            inner = outer[row, col].subgridspec(
                2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=0, wspace=0
            )
            ax = fig.add_subplot(inner[1, 0])
            ax_top = fig.add_subplot(inner[0, 0], sharex=ax)
            ax_right = fig.add_subplot(inner[1, 1], sharey=ax)
            rec1, rec2 = pair["rec1"], pair["rec2"]
            for mask, color in groups:
                x = sample.loc[mask, rec1].to_numpy(float)
                y = sample.loc[mask, rec2].to_numpy(float)
                ax.scatter(
                    x,
                    y,
                    s=style.POINT_SIZE_XS,
                    alpha=SCATTER_ALPHA,
                    color=color,
                    linewidths=0,
                    rasterized=True,
                )
                if len(x) > KDE_MIN_CELLS:
                    sns.kdeplot(
                        x=x,
                        y=y,
                        color=color,
                        levels=KDE_LEVELS,
                        linewidths=style.LINE_WIDTH_THIN,
                        ax=ax,
                        warn_singular=False,
                    )
                ax_top.hist(x, bins=HIST_BINS, alpha=HIST_ALPHA, color=color)
                ax_right.hist(
                    y,
                    bins=HIST_BINS,
                    alpha=HIST_ALPHA,
                    color=color,
                    orientation="horizontal",
                )
            ax.set_xlim(0, np.percentile(sample[rec1], AXIS_PERCENTILE) * AXIS_PAD)
            ax.set_ylim(0, np.percentile(sample[rec2], AXIS_PERCENTILE) * AXIS_PAD)
            ax.set_xlabel(rec1)
            ylabel = rec2
            if col == 0:
                ylabel = f"[{CATEGORY_LABELS[category].replace(chr(10), ' ')}]\n{rec2}"
            ax.set_ylabel(ylabel)
            style.set_tick_count(ax, 2, 2)
            for marginal in (ax_top, ax_right):
                marginal.set_axis_off()
            ax_top.set_title(
                f"{_abbrev(label_1)}: {pair['s1']:.2f}\n{_abbrev(label_2)}: {pair['s2']:.2f}",
                fontsize=style.FONT_SIZE_ANNOT,
            )
    return fig
