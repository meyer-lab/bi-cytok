"""Figure S1: Computes distribution features characterizing how receptor abundances
differ between target (Treg) and off-target cell populations, then examines Spearman
correlations between those features and three selectivity metrics: KL divergence,
EMD and binding model selectivity. Each point in the scatter plots represents one
receptor; a regression line and Spearman rho (colored when p < 0.05) are shown per
panel.

Panels: a 9 row (features) x 3 column (KL divergence, EMD, selectivity) scatter
grid; only the first panel of each feature group is lettered.
- `location` (a): Log2 mean, median and 90th percentile fold change (target /
  off-target) rows.
- `spread` (b): Log10 SD ratio, log10 IQR ratio and CV difference rows.
- `shape` (c): Skewness difference, kurtosis difference and KS statistic rows.
With several target cell types, points are colored by cell type and a cell type
legend is added below.
"""

import numpy as np
import pandas as pd
from scipy import stats

from ..distance_metric_funcs import KL_EMD_1D
from ..imports import (
    filter_receptor_abundances,
    importCITE,
    sample_receptor_abundances,
)
from ..selectivity_funcs import optimize_affs
from . import common, plots, style

SIGNAL_RECEPTOR = "sim_signal"
SAMPLE_SIZE = 1000
TARG_CELL_TYPES: list[str] | None = ["Treg"]  # None: every cell type
VALENCY = 1
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
INIT_VALS = (6.0, 7.0, -9.0)
MIN_MEAN_ABUNDANCE = 5

# Features by group (location, spread, shape); each group's first row is lettered
FEATURE_GROUPS = {
    "location": ["Log2 Mean FC", "Log2 Median FC", "Log2 90th Pct FC"],
    "spread": ["Log10 SD Ratio", "Log10 IQR Ratio", "CV Difference"],
    "shape": ["Skewness Difference", "Kurtosis Difference", "KS Statistic"],
}
FEATURE_NAMES = [f for group in FEATURE_GROUPS.values() for f in group]
METRIC_NAMES = ["KL Divergence", "EMD", "Selectivity"]
SIG_THRESHOLD = 0.05
SIG_COLOR = style.COLORS["target"]
NSIG_COLOR = "gray"
POINT_ALPHA = 0.6
SINGLE_COLOR = style.COLORS["off_target"]  # points of a single cell type
FIT_ALPHA = 0.45

HEIGHT = style.FIGURE_HEIGHT_MAX
LEGEND_HEIGHT_RATIO = 0.3


def makeFigure():
    df = distribution_features()
    cell_types = list(df["Cell_Type"].unique())
    group_starts = {group[0]: name for name, group in FEATURE_GROUPS.items()}
    layout = [
        [
            group_starts[f]
            if f in group_starts and m == METRIC_NAMES[0]
            else f"_{f}|{m}"
            for m in METRIC_NAMES
        ]
        for f in FEATURE_NAMES
    ]
    ratios = [1] * len(FEATURE_NAMES)
    if len(cell_types) > 1:
        layout.append(["_cell_types"] * len(METRIC_NAMES))
        ratios.append(LEGEND_HEIGHT_RATIO)
    fig, axd = common.panel_figure(layout, HEIGHT, height_ratios=ratios)

    for row, feature in zip(layout, FEATURE_NAMES, strict=False):
        for name, metric in zip(row, METRIC_NAMES, strict=True):
            feature_scatter(axd[name], df, feature, metric)
            if feature == FEATURE_NAMES[0]:
                axd[name].set_title(metric)
    if len(cell_types) > 1:
        plots.cell_type_legend(axd["_cell_types"], cell_types, stars=False, ncol=6)

    common.label_panels(fig, axd)
    return fig


def feature_scatter(ax, df: pd.DataFrame, feature: str, metric: str) -> None:
    """Per-receptor `metric` against `feature`, with a linear fit and Spearman
    rho (colored when significant). Points are colored by cell type when
    there are several."""
    multi = df["Cell_Type"].nunique() > 1
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature, metric])
    for cell_type, sub in df.groupby("Cell_Type"):
        ax.scatter(
            sub[feature],
            sub[metric],
            s=style.POINT_SIZE_FOREGROUND,
            alpha=POINT_ALPHA,
            color=style.CELL_TYPE_COLORS[cell_type] if multi else SINGLE_COLOR,
            linewidths=0,
        )
    if len(df) > 2:
        x, y = df[feature].to_numpy(), df[metric].to_numpy()
        m, b = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, m * x_line + b, color="black", ls="--", alpha=FIT_ALPHA)
        rho, p_val = stats.spearmanr(x, y)
        color = SIG_COLOR if p_val < SIG_THRESHOLD else NSIG_COLOR
        ax.annotate(
            f"ρ = {rho:.2f}\np = {p_val:.1e}",
            xy=(0.04, 0.95),
            xycoords="axes fraction",
            va="top",
            fontsize=style.FONT_SIZE_ANNOT,
            color=color,
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white",
                alpha=0.85,
                edgecolor=color,
                linewidth=style.LINE_WIDTH_THIN,
            ),
        )
    ax.set_xlabel(feature)
    style.set_tick_count(ax, 4, 3)


def _log_ratio(log, a: float, b: float) -> float:
    return log(a / b) if a > 0 and b > 0 else np.nan


@common.cache
def distribution_features(
    targ_cell_types: list[str] | None = TARG_CELL_TYPES,
    signal: str = SIGNAL_RECEPTOR,
    sample_size: int = SAMPLE_SIZE,
    valency: int = VALENCY,
    dose: float = DOSE,
    cell_categorization: str = CELL_CATEGORIZATION,
    init_vals: tuple = INIT_VALS,
    min_mean_abundance: float = MIN_MEAN_ABUNDANCE,
) -> pd.DataFrame:
    """Distribution features, 1D KL divergence and EMD, and binding model
    selectivity (with `signal`) of each filtered receptor, per target cell type
    (column `Cell_Type`)."""
    cite, cell_types = importCITE(cell_categorization)
    epitopes_df = cite.assign(**{"Cell Type": cell_types})
    frames = []
    for targ_cell in targ_cell_types or sorted(cell_types.unique()):
        filtered_df = filter_receptor_abundances(
            epitopes_df,
            targ_cell,
            min_mean_abundance=min_mean_abundance,
            whitelist=[signal] if signal != "sim_signal" else None,
        )
        sample_df = sample_receptor_abundances(
            CITE_DF=filtered_df,
            numCells=min(sample_size, filtered_df.shape[0]),
            targCellType=targ_cell,
            balance=True,
            insert_mock_signal_rec=(signal == "sim_signal"),
        )
        on_targ = (sample_df["Cell Type"] == targ_cell).to_numpy()
        df_targ, df_off = sample_df[on_targ], sample_df[~on_targ]
        receptors = [
            r for r in sample_df.columns if r not in ("Cell Type", "sim_signal")
        ]
        records = []
        for receptor in receptors:
            targ = df_targ[receptor].to_numpy(float)
            off = df_off[receptor].to_numpy(float)
            targ_iqr, off_iqr = (
                np.subtract(*np.percentile(a, [75, 25])) for a in (targ, off)
            )
            targ_mean, off_mean = targ.mean(), off.mean()
            kl, emd = KL_EMD_1D(sample_df[[receptor]].to_numpy(), on_targ, ~on_targ)
            selectivity = np.nan
            if receptor != signal:
                recs = sample_df[[signal, receptor]].to_numpy()
                opt_selec, _, _ = optimize_affs(
                    targRecs=recs[on_targ],
                    offTargRecs=recs[~on_targ],
                    dose=dose,
                    valencies=np.array([[valency, valency]]),
                    init_vals=list(init_vals),
                )
                selectivity = 1 / opt_selec
            records.append(
                {
                    "Receptor": receptor,
                    "Log2 Mean FC": _log_ratio(np.log2, targ_mean, off_mean),
                    "Log2 Median FC": _log_ratio(
                        np.log2, np.median(targ), np.median(off)
                    ),
                    "Log2 90th Pct FC": _log_ratio(
                        np.log2, np.percentile(targ, 90), np.percentile(off, 90)
                    ),
                    "Log10 SD Ratio": _log_ratio(np.log10, targ.std(), off.std()),
                    "Log10 IQR Ratio": _log_ratio(np.log10, targ_iqr, off_iqr),
                    "CV Difference": targ.std() / targ_mean - off.std() / off_mean
                    if targ_mean > 0 and off_mean > 0
                    else np.nan,
                    "Skewness Difference": stats.skew(targ) - stats.skew(off),
                    "Kurtosis Difference": stats.kurtosis(targ) - stats.kurtosis(off),
                    "KS Statistic": stats.ks_2samp(targ, off).statistic,
                    "KL Divergence": float(kl[0]),
                    "EMD": float(emd[0]),
                    "Selectivity": selectivity,
                }
            )
        frames.append(pd.DataFrame(records).assign(Cell_Type=targ_cell))
    return pd.concat(frames, ignore_index=True)
