"""Overlap of single-receptor selectivity predictions with cell-type defining markers.

Inline 1D scan comparing single-receptor predictions against the cell-type
defining surface markers of Hao et al. For each cell type with defining
markers, receptors are filtered to those with sufficient expression and higher
mean abundance in target than off-target cells (defining markers are always
kept). Each receptor is scored by binding model selectivity (prototype signal
receptor + 1 target receptor), 1D KL divergence and 1D EMD. Recall is the
fraction of a cell type's defining markers (present after filtering) found in
the top-N receptors by each metric.

Figures:
- `recall_heatmap`: three-panel heatmap (Selectivity | KL Divergence | EMD) of the
  fraction of each cell type's defining markers recovered in the top-N predicted
  receptors, annotated with raw overlap counts.
Prints: the cell types analyzed.
"""

import warnings

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from ...distance_metric_funcs import KL_EMD_1D
from ...imports import import_annotation_markers
from .. import common, data, style

CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZE = 500
DOSE = 1e-10
VALENCY = [[1, 1]]  # signal (x1) + single target receptor (x1)
INIT = [6.0, 7.0, -9.0]  # signal affinity, target affinity, log10 Kx_star
TOP_N_VALUES = [1, 5, 10, 20, 30]
MOCK_SIGNAL = "sim_signal"  # prototype signal receptor added by sampling

METRIC_TITLES = {
    "selectivity": "Selectivity\n(Signal + 1 Target)",
    "KL": "KL Divergence\n(1D)",
    "EMD": "EMD\n(1D)",
}
HEIGHT = 4.5  # in


def makeFigure():
    scan = marker_scan()
    markers = import_annotation_markers()
    print(f"Cell types analyzed ({len(scan)}): {list(scan)}")

    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, HEIGHT), layout="constrained"
    )
    overlaps = {m: overlap_table(scan, markers, m, TOP_N_VALUES) for m in METRIC_TITLES}
    cell_types = sorted(set().union(*(set(o["cell_type"]) for o in overlaps.values())))
    for i, (ax, (metric, overlap)) in enumerate(
        zip(axes, overlaps.items(), strict=True)
    ):
        overlap = overlap.assign(
            label=[
                f"{k}/{m}"
                for k, m in overlap[["n_overlap", "n_defining_in_scan"]].to_numpy()
            ]
        )
        pivot = {
            col: overlap.pivot(index="cell_type", columns="n", values=col).reindex(
                index=cell_types, columns=TOP_N_VALUES
            )
            for col in ("recall", "label")
        }
        sns.heatmap(
            pivot["recall"],
            cmap=style.CMAPS["sequential"],
            vmin=0,
            vmax=1,
            annot=pivot["label"].fillna(""),
            fmt="",
            annot_kws={"fontsize": style.FONT_SIZE_ANNOT},
            linewidths=style.LINE_WIDTH_THIN,
            linecolor="lightgray",
            cbar=False,
            yticklabels=i == 0,
            ax=ax,
        )
        ax.set_facecolor(style.COLORS["neutral"])  # cell types without a recall
        ax.grid(False)
        ax.set_title(METRIC_TITLES[metric])
        ax.set_xlabel("Top-N Predicted Receptors")
        ax.set_ylabel("Cell Type" if i == 0 else "")
        ax.tick_params(axis="y", rotation=0)
    fig.colorbar(
        axes[0].collections[0],
        ax=axes,
        label="Recall (overlap / markers after filtering)",
    )
    return {"recall_heatmap": fig}


def overlap_table(
    scan: dict, markers: dict[str, set[str]], metric: str, top_n_values: list[int]
) -> pd.DataFrame:
    """Defining-marker recall of each cell type's top-N receptors by `metric`,
    out of the defining markers that passed filtering."""
    rows = []
    for ct, res in scan.items():
        defining = markers[ct] & set(res["receptors"])
        if not defining:
            continue
        scores = np.nan_to_num(res[metric], nan=-np.inf)
        ranked = [res["receptors"][i] for i in np.argsort(-scores, kind="stable")]
        for n in top_n_values:
            n_overlap = len(set(ranked[:n]) & defining)
            rows.append(
                {
                    "cell_type": ct,
                    "n": n,
                    "recall": n_overlap / len(defining),
                    "n_overlap": n_overlap,
                    "n_defining_in_scan": len(defining),
                }
            )
    return pd.DataFrame(rows)


@common.cache
def marker_scan(
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
    dose: float = DOSE,
    valency: list = VALENCY,
    init: list = INIT,
    mock_signal: str = MOCK_SIGNAL,
) -> dict[str, dict]:
    """Per cell type with defining markers: its filtered receptors and their
    selectivity, 1D KL divergence and 1D EMD."""
    markers = import_annotation_markers()
    cite = data.cite_cells(cell_categorization)
    results = {}
    for ct in sorted(set(cite["Cell Type"]) & set(markers)):
        whitelist = sorted((markers[ct] & set(cite.columns)) | {mock_signal})
        df, _, targ = data.sample_filtered(
            cite, ct, sample_size, whitelist=whitelist, mock_signal=True
        )
        receptors = [c for c in df.columns if c not in {"Cell Type", mock_signal}]
        if not receptors:
            print(f"  {ct}: no receptors passed filtering, skipped.")
            continue
        KL, EMD = KL_EMD_1D(df[receptors].to_numpy(dtype=float), targ, ~targ)
        selec = np.full(len(receptors), np.nan)
        for j, receptor in enumerate(receptors):
            recs = df[[mock_signal, receptor]].to_numpy(dtype=float)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    selec[j] = data.optimal_selectivity(
                        recs, targ, dose, valency, init_vals=np.array(init)
                    )[0]
            except Exception:
                pass
        results[ct] = {
            "receptors": receptors,
            "selectivity": selec,
            "KL": KL,
            "EMD": EMD,
        }
    return results
