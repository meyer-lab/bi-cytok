"""Bootstrap off-target proportions vs literature blood densities.

Bootstraps the off-target cell type proportions of random CITE-seq samples over
a range of sample sizes, to find the size at which they become consistent, and
compares them with literature blood cell type densities (Sender et al.).

Figures:
- `off_target_proportions`: bootstrap variation in each off-target cell type's
  proportion across sample sizes.
- `literature_comparison`: bootstrapped off-target proportions aggregated into the
  literature cell types and normalized within the shared mononuclear types, with
  the literature proportions as dashed lines; cells only one source has (CITE-seq
  unmapped types; PBMC-excluded granulocytes) are raw source fractions in a
  separated context region.
Prints: the literature cell type densities and their proportions.
"""

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from .... import imports
from ... import style

TISSUE = "Blood"
# Literature blood cell types -> the CITE-seq CellType2 annotations they comprise
LITERATURE_TO_CITE = {
    "B cells": ["B naive", "B memory", "B intermediate"],
    "NK cells": ["NK", "NK Proliferating", "NK_CD56bright"],
    "Plasma cells": ["Plasmablast"],
    "T cells": [
        "CD4 Naive",
        "CD4 CTL",
        "CD4 TCM",
        "CD4 TEM",
        "CD8 Naive",
        "CD8 TCM",
        "CD8 TEM",
        "Treg",
        "CD4 Proliferating",
        "CD8 Proliferating",
        "dnT",
        "gdT",
        "MAIT",
    ],
    "Basophils": [],
    "Eosinophils": [],
    "Neutrophils": [],
    "Dendritic cells": ["cDC1", "cDC2", "pDC", "ASDC"],
    "Monocytes": ["CD14 Mono", "CD16 Mono"],
}
SAMPLE_SIZES = [50, 100, 500, 1000, 5000]
RANDOMIZATIONS = 50
TARG_CELL = "Treg"
CELL_CATEGORIZATION = "CellType2"

UNMAPPED_LABEL = "Unmapped\n(CITE only)"
GRANULOCYTE_LABEL = "Granulocytes\n(PBMC-excluded)"
FIGSIZE_CELL_TYPES = (3.5, 6.0)
FIGSIZE_LITERATURE = (style.FIGURE_WIDTH_DOUBLE, 2.6)
CONTEXT_ALPHA = 0.12
TEXT_HEADROOM = 0.12  # y range added above the data for the context label
BOX_KWARGS = {
    "palette": style.CMAPS["categorical"],
    "linewidth": style.LINE_WIDTH_THIN,
    "fliersize": style.MARKER_SIZE_LINE_BACKGROUND,
}


def makeFigure():
    literature = literature_proportions()
    props = bootstrap_off_target_proportions()
    return {
        "off_target_proportions": cell_type_boxes(props),
        "literature_comparison": literature_comparison(props, literature),
    }


def literature_proportions(tissue: str = TISSUE) -> pd.Series:
    """Literature cell type proportions of `tissue` (and print the densities)."""
    densities = imports.import_cell_densities(tissue).set_index("cell_type")["density"]
    props = densities / densities.sum()
    summary = pd.DataFrame({"density": densities, "proportion": props})
    print(f"Literature-validated {tissue} cell type densities:")
    print(summary.sort_values("density", ascending=False).to_string())
    return props


def bootstrap_off_target_proportions(
    sample_sizes: list = SAMPLE_SIZES,
    randomizations: int = RANDOMIZATIONS,
    targ_cell: str = TARG_CELL,
    cell_categorization: str = CELL_CATEGORIZATION,
) -> pd.DataFrame:
    """Each off-target cell type's share of each bootstrap sample (half target,
    half off-target cells, drawn with replacement), with its `sample_size`."""
    _, cell_types = imports.importCITE(cell_categorization)
    off_targ = cell_types[cell_types != targ_cell]
    off_targ_cts = sorted(off_targ.unique(), key=style.CELL_TYPES.index)
    rows = []
    for size in sample_sizes:
        n_off = min(size - size // 2, off_targ.size)
        for _ in range(randomizations):
            counts = off_targ.sample(n_off, replace=True).value_counts()
            rows.append((counts.reindex(off_targ_cts, fill_value=0) / size).to_dict())
    df = pd.DataFrame(rows, columns=off_targ_cts)
    df["sample_size"] = [str(s) for s in sample_sizes for _ in range(randomizations)]
    return df


def cell_type_boxes(props: pd.DataFrame):
    melted = props.melt(
        id_vars="sample_size", var_name="Off-target cell type", value_name="Proportion"
    )
    fig, ax = plt.subplots(figsize=FIGSIZE_CELL_TYPES, layout="constrained")
    sns.boxplot(
        melted,
        y="Off-target cell type",
        x="Proportion",
        hue="sample_size",
        ax=ax,
        **BOX_KWARGS,
    )
    ax.set_xlabel("Off-target proportion")
    ax.legend(title="Sample size", loc="upper left", bbox_to_anchor=(1.02, 1))
    return fig


def literature_comparison(props: pd.DataFrame, literature: pd.Series):
    """Bootstrapped proportions aggregated into literature cell types, normalized
    within the types both sources share, beside the literature's; cells only one
    source has are shown as raw fractions in a shaded context region."""
    matched = [lt for lt, cts in LITERATURE_TO_CITE.items() if set(cts) & set(props)]
    mapped = {ct for lt in matched for ct in LITERATURE_TO_CITE[lt] if ct in props}
    order = [*matched, UNMAPPED_LABEL, GRANULOCYTE_LABEL]

    cts = props.drop(columns="sample_size")
    agg = pd.DataFrame(
        {
            lt: cts[[c for c in LITERATURE_TO_CITE[lt] if c in cts]].sum(axis=1)
            for lt in matched
        }
    )
    agg = agg.div(agg.sum(axis=1), axis=0)
    agg[UNMAPPED_LABEL] = cts.drop(columns=list(mapped)).sum(axis=1) / cts.sum(axis=1)
    agg[GRANULOCYTE_LABEL] = 0.0  # absent from PBMC-derived CITE-seq
    agg["Sample size"] = props["sample_size"]
    melted = agg.melt(
        id_vars="Sample size", var_name="Cell type", value_name="Proportion"
    )

    lit = literature.loc[matched] / literature.loc[matched].sum()
    lit[UNMAPPED_LABEL] = 0.0  # no literature counterpart
    lit[GRANULOCYTE_LABEL] = literature.drop(matched).sum()

    fig, ax = plt.subplots(figsize=FIGSIZE_LITERATURE, layout="constrained")
    sns.boxplot(
        melted,
        x="Cell type",
        y="Proportion",
        hue="Sample size",
        order=order,
        ax=ax,
        **BOX_KWARGS,
    )
    for i, cell_type in enumerate(order):
        ax.hlines(
            lit[cell_type],
            i - 0.5,
            i + 0.5,
            color="black",
            linestyle="--",
            linewidth=style.LINE_WIDTH_AGGREGATE,
            zorder=10,
            label="Literature" if i == 0 else None,
        )
    divider = len(matched) - 0.5
    ax.axvspan(divider, len(order) - 0.5, color="grey", alpha=CONTEXT_ALPHA, zorder=0)
    ax.axvline(divider, color="grey", linestyle=":")
    ax.set_ylim(top=ax.get_ylim()[1] + TEXT_HEADROOM)
    ax.text(
        (divider + len(order) - 0.5) / 2,
        ax.get_ylim()[1],
        "Not normalized\n(raw source fraction)",
        ha="center",
        va="top",
        fontsize=style.FONT_SIZE_ANNOT,
        color="grey",
    )
    ax.set_ylabel("Proportion\n(shared types normalized)")
    ax.tick_params(axis="x", rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.legend(title="Sample size", loc="upper left", bbox_to_anchor=(1.02, 1))
    return fig
