"""Agreement (Jaccard index) of the top-N receptor pairs between scan metrics,
per target cell type and top-N threshold. Pairs are unordered: (A, B) and
(B, A) are one pair, scored by the larger of their values. Each scenario is a
full parameter set: `metrics` (label -> (scan key, CSV column)), `comparisons`
(pairs of labels), `top_n_values`, `min_valid_pairs_pct` (drop cell types with
fewer valid pairs than this % of the most) and `scale_dot_size` (dot size by
valid pair count)."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import data, style

TOP_N = [5, 10, 50, 100]
SCENARIOS = {
    # Fixed bivalent vs. fixed/mixed tetravalent: top hits shift with valency
    "valency": dict(
        metrics={
            "Fixed Bivalent": ("selec", "Selectivity"),
            "Fixed Tetravalent": ("selec_bival", "Selectivity"),
            "Mixed Tetravalent": ("selec_mixval", "Selectivity"),
        },
        comparisons=[
            ("Fixed Bivalent", "Fixed Tetravalent"),
            ("Fixed Bivalent", "Mixed Tetravalent"),
            ("Fixed Tetravalent", "Mixed Tetravalent"),
        ],
        top_n_values=TOP_N,
    ),
    # Selectivity under different signal receptors
    "signal": dict(
        metrics={
            "Generic signal": ("selec", "Selectivity"),
            "CD122 signal": ("selec_sigCD122", "Selectivity"),
            "CD28 signal": ("selec_sigCD28", "Selectivity"),
        },
        comparisons=[
            ("Generic signal", "CD122 signal"),
            ("Generic signal", "CD28 signal"),
            ("CD122 signal", "CD28 signal"),
        ],
        top_n_values=TOP_N,
    ),
}
MIN_COMMON_PAIRS = 10  # cell types need this many pairs valid in every metric
BOX_GROUP_WIDTH = 0.8
DOT_SIZE_RANGE = (style.POINT_SIZE_BACKGROUND, 3 * style.POINT_SIZE_FOREGROUND)
DOT_ALPHA = 0.75
BOX_ALPHA = 0.4


def _metric_series(metrics: dict) -> dict[str, dict[str, pd.Series]]:
    """label -> cell type -> best value per unordered pair (non-NaN)."""
    series = {}
    for label, (scan_key, column) in metrics.items():
        df = data.read_scan(scan_key)[["Cell_Type", "Receptor_1", "Receptor_2", column]]
        df = df.dropna()
        r1, r2 = df["Receptor_1"], df["Receptor_2"]
        df = df.assign(lo=r1.where(r1 <= r2, r2), hi=r2.where(r1 <= r2, r1))
        best = df.groupby(["Cell_Type", "lo", "hi"])[column].max()
        series[label] = {
            ct: s.droplevel(0) for ct, s in best.groupby(level=0) if len(s) > 0
        }
    return series


def _min_pairs_filter(sizes: dict, pct: float) -> dict:
    if not sizes:
        return sizes
    return {ct: n for ct, n in sizes.items() if n >= max(sizes.values()) * pct / 100}


def _top(s: pd.Series, top_n: int) -> set:
    """Index of the `top_n` largest values, ties in index order (as nlargest,
    which is far slower on a MultiIndex)."""
    return set(s.sort_values(ascending=False, kind="stable").index[:top_n])


def _jaccard(a: pd.Series, b: pd.Series, top_n: int) -> float:
    set_a, set_b = _top(a, top_n), _top(b, top_n)
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def compute_jaccard(
    metrics: dict,
    comparisons: list,
    top_n_values: list,
    min_valid_pairs_pct: float = 0,
    global_pair_intersection: bool = True,
    scale_dot_size: bool = False,
) -> dict:
    """Jaccard index of each comparison's top-N pairs, ranked within a shared
    pool: the pairs valid in every metric (`global_pair_intersection`, which
    makes values comparable across comparisons) or in both metrics of the
    comparison. Returns the long-form results and what the plots need."""
    series = _metric_series(metrics)
    pools = {}  # comparison -> cell type -> pairs to rank
    if global_pair_intersection:
        cts = sorted(set.intersection(*(set(series[m]) for m in metrics)))
        common = {
            ct: set.intersection(*(set(series[m][ct].index) for m in metrics))
            for ct in cts
        }
        sizes = {ct: len(p) for ct, p in common.items() if len(p) >= MIN_COMMON_PAIRS}
        if sizes:
            print(
                f"global_pair_intersection=True, min_valid_pairs_pct="
                f"{min_valid_pairs_pct}%  →  threshold: "
                f"{max(sizes.values()) * min_valid_pairs_pct / 100:.0f} pairs "
                f"(max across cell types: {max(sizes.values())})"
            )
        sizes = _min_pairs_filter(sizes, min_valid_pairs_pct)
        print(f"Cell types retained: {sorted(sizes)}")
        pools = {comp: {ct: common[ct] for ct in sizes} for comp in comparisons}
    else:
        for a, b in comparisons:
            common = {
                ct: set(series[a][ct].index) & set(series[b][ct].index)
                for ct in sorted(set(series[a]) & set(series[b]))
            }
            sizes = {
                ct: len(p) for ct, p in common.items() if len(p) >= MIN_COMMON_PAIRS
            }
            sizes = _min_pairs_filter(sizes, min_valid_pairs_pct)
            pools[(a, b)] = {ct: common[ct] for ct in sizes}
            print(f"{a} vs. {b}: {len(sizes)} cell types")

    records = []
    for (a, b), pool in pools.items():
        for ct, pairs in pool.items():
            s_a = series[a][ct][series[a][ct].index.isin(pairs)]
            s_b = series[b][ct][series[b][ct].index.isin(pairs)]
            records += [
                _record(ct, top_n, a, b, _jaccard(s_a, s_b, top_n), len(pairs))
                for top_n in top_n_values
                if top_n <= len(pairs)
            ]
    return _result(records, comparisons, top_n_values, scale_dot_size)


def compute_raw_topn_overlap(
    metrics: dict,
    comparisons: list,
    top_n_values: list,
    min_valid_pairs_pct: float = 0,
    scale_dot_size: bool = False,
) -> dict:
    """As `compute_jaccard`, but each metric ranks its own full pool of valid
    pairs, so a pair missing from one metric (e.g. removed by a post-hoc
    expression filter of the same scan) shows up as a lost top-N hit."""
    series = _metric_series(metrics)
    records = []
    for a, b in comparisons:
        sizes = {
            ct: min(len(series[a][ct]), len(series[b][ct]))
            for ct in sorted(set(series[a]) & set(series[b]))
        }
        for ct in _min_pairs_filter(sizes, min_valid_pairs_pct):
            s_a, s_b = series[a][ct], series[b][ct]
            records += [
                _record(ct, top_n, a, b, _jaccard(s_a, s_b, top_n), sizes[ct])
                for top_n in top_n_values
                if top_n <= min(len(s_a), len(s_b))
            ]
    return _result(records, comparisons, top_n_values, scale_dot_size)


def _record(ct, top_n, a, b, jaccard, n_pairs) -> dict:
    return {
        "cell_type": ct,
        "top_n": top_n,
        "comparison": f"{a} vs. {b}",
        "jaccard": jaccard,
        "n_pairs": n_pairs,
    }


def _result(records, comparisons, top_n_values, scale_dot_size) -> dict:
    results = pd.DataFrame(records)
    if not results.empty:
        print(
            f"Valid pairs range (retained): "
            f"{results['n_pairs'].min()}–{results['n_pairs'].max()}"
        )
    return {
        "results": results,
        "comp_labels": [f"{a} vs. {b}" for a, b in comparisons],
        "top_n_values": top_n_values,
        "scale_dot_size": scale_dot_size,
    }


def comparison_colors(labels: list[str]) -> dict:
    return dict(zip(labels, style.categorical_colors(len(labels)), strict=True))


def styled_boxplot(ax: Axes, values, x: float, width: float, color) -> None:
    """A translucent box in `color`, black median, no fliers."""
    ax.boxplot(
        values,
        positions=[x],
        widths=width,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=style.LINE_WIDTH_AGGREGATE),
        whiskerprops=dict(color=color),
        capprops=dict(color=color),
        flierprops=dict(marker=""),
        boxprops=dict(facecolor=color, alpha=BOX_ALPHA, edgecolor=color),
    )


def jaccard_box(ax: Axes, res: dict, **legend_kwargs) -> None:
    """One box per (comparison, top N); each point is a target cell type.
    `legend_kwargs` place the comparison legend (default: loc="best")."""
    results, comp_labels = res["results"], res["comp_labels"]
    top_n_values = res["top_n_values"]
    colors = comparison_colors(comp_labels)
    box_width = BOX_GROUP_WIDTH / len(comp_labels) * 0.85
    offsets = np.linspace(
        -BOX_GROUP_WIDTH / 2 + box_width / 2,
        BOX_GROUP_WIDTH / 2 - box_width / 2,
        len(comp_labels),
    )
    n_min, n_max = results["n_pairs"].min(), results["n_pairs"].max()

    def dot_size(n):
        lo, hi = DOT_SIZE_RANGE
        return (
            (lo + hi) / 2
            if n_max == n_min
            else lo + (hi - lo) * (n - n_min) / (n_max - n_min)
        )

    rng = np.random.default_rng(0)
    for offset, (label, color) in zip(offsets, colors.items(), strict=True):
        for x, top_n in enumerate(top_n_values):
            sub = results[
                (results["comparison"] == label) & (results["top_n"] == top_n)
            ]
            if sub.empty:
                continue
            styled_boxplot(ax, sub["jaccard"], x + offset, box_width, color)
            jitter = rng.uniform(-box_width * 0.28, box_width * 0.28, size=len(sub))
            ax.scatter(
                x + offset + jitter,
                sub["jaccard"],
                s=dot_size(sub["n_pairs"].to_numpy())
                if res["scale_dot_size"]
                else style.POINT_SIZE_FOREGROUND,
                color=color,
                alpha=DOT_ALPHA,
                zorder=3,
                linewidths=style.LINE_WIDTH_THIN,
                edgecolors="white",
            )

    handles = [
        Patch(facecolor=c, alpha=BOX_ALPHA, edgecolor=c, label=lbl)
        for lbl, c in colors.items()
    ]
    if res["scale_dot_size"]:  # two legends: stack them right of the axes
        ax.figure.legend(handles=handles, title="Comparison", loc="outside right upper")
        size_handles = [
            Line2D(
                [],
                [],
                marker="o",
                color="gray",
                ls="",
                markersize=np.sqrt(dot_size(n)),
                label=f"n = {n:,}",
            )
            for n in (n_min, (n_min + n_max) // 2, n_max)
        ]
        ax.figure.legend(
            handles=size_handles, title="Valid pairs (n)", loc="outside right lower"
        )
    else:
        ax.legend(
            handles=handles, title="Comparison", **({"loc": "best"} | legend_kwargs)
        )
    ax.set_xticks(range(len(top_n_values)), [f"Top {n}" for n in top_n_values])
    ax.set_xlabel("Top N receptor pairs")
    ax.set_ylabel("Jaccard index")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
