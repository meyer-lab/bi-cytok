"""Transcript-based cell type annotation of the Hao et al. scRNA-seq data.

The 10X scRNA-seq counts are normalized, reduced to highly variable genes and
Leiden-clustered globally. Broad lineages (B, CD4 T, NK and dendritic cells)
are subset, re-clustered and annotated at finer resolution, giving two-level
transcript-only annotations (CellType1 per global cluster, CellType2 per
sub-cluster). With WRITE_EXPORTS, also writes the per-cluster marker genes for
review to data/transcript-based_annotations/ and the annotations to the
CellType1_RNA/CellType2_RNA columns of data/CITE_cell_type_annotations.parquet.

Figures:
- `qc_top_gene_expression`: expression distributions of the top-expressed genes.
- `qc_cell_metrics`: per-cell QC metrics (genes and total counts per cell, violins).
- `<lineage>_umap`: Leiden sub-clusters and pre-annotated (CITE-seq) cell types of
  the lineage on its UMAP.
- `<lineage>_markers`: canonical marker dot plot per sub-cluster of the lineage
  (color = scaled mean expression, size = fraction expressing).
- `global_annotations`: transcript-based (CellType1/2) vs. CITE-seq annotations on
  the global UMAP.
Prints: canonical markers missing from the HVG set and, with WRITE_EXPORTS, the
export paths.
"""

import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib import pyplot as plt

from ...annotation_funcs import (
    add_reference_annotations,
    cluster_cells,
    compute_cell_metrics,
    load_scRNAseq_data,
    normalize_and_log,
    rank_marker_genes,
    reduce_dims,
    subset_cells,
)
from .. import common, style

DATA_PATH = "/home/sama/Hao_et_al_CITE-seq_data/RNA_data"
PREFIX = "GSM5008737_RNA_3P-"
ANNOT_DIR = common.REPO_DIR / "data" / "transcript-based_annotations"
ANNOT_PATH = common.REPO_DIR / "data" / "CITE_cell_type_annotations.parquet"
WRITE_EXPORTS = False  # overwrite the marker gene files and the RNA annotation columns

N_TOP_EXPRESSED = 3
MIN_MEAN = 0.0005
MAX_MEAN = 10
MIN_DISP = 0.5
N_GLOBAL_PCS = 50
N_NEIGHBORS = 15
GLOBAL_LEIDEN_RESOLUTION = 0.5
N_TOP_MARKER_GENES = 20

# Global Leiden clusters per broad lineage, assigned from the exported cluster markers
BROAD_CLUSTER_ASSIGNMENTS = {
    "B_cell": ["14", "15"],
    "CD4_T_cell": ["5", "7"],
    "NK_cell": ["11", "13"],
    "DC": ["17", "18"],
}
SUBCLUSTER_LEIDEN_RESOLUTIONS = [0.2, 0.4, 0.2, 0.15]  # in lineage order
N_SUBCLUSTER_PCS = 40

# Cell type to identify within each lineage (marker export prompt)
SUBCLUSTER_TARGETS = {
    "B_cell": "Bmem",
    "CD4_T_cell": "Treg",
    "NK_cell": "non-proliferating non-CD56bright NK",
    "DC": "cDC1",
}
GLOBAL_INSTRUCTION = (
    "Top marker genes per cluster ranked by Wilcoxon test score. "
    "Please identify which clusters are likely **CD4+ T cells**, **B cells**, "
    "**NK cells**, or **dendritic cells** based on canonical marker gene expression."
)
SUBCLUSTER_INSTRUCTION = (
    "Top marker genes per sub-cluster ranked by Wilcoxon test score. "
    "Please identify which sub-clusters are likely **{target}** based on canonical "
    "marker expression."
)

# Pre-annotated cell types highlighted per lineage; others are gray
RELEVANT_SUBTYPES = {
    "B_cell": {"B memory", "B intermediate", "B naive"},
    "NK_cell": {"NK", "NK Proliferating", "NK_CD56bright"},
    "DC": {"cDC1", "cDC2", "pDC", "ASDC"},
    "CD4_T_cell": {
        "CD4 TEM",
        "CD4 TCM",
        "CD4 CTL",
        "CD4 Naive",
        "CD4 Proliferating",
        "CD8 TEM",
        "CD8 TCM",
        "CD8 Naive",
        "CD8 Proliferating",
        "Treg",
    },
}

# Canonical markers per lineage for the dot plots; genes absent from the
# lineage's highly variable genes are skipped
CANONICAL_MARKERS = {
    "B_cell": [
        "MS4A1",  # CD20 -- pan-B
        "CD19",  # pan-B
        "CD21",  # CR2 -- follicular/memory B
        "MME",  # transitional B cells
        "CD9",
        "CD38",
        "PAX5",
        "FCER2",
        "IL4R",  # naive B cells
        "IGHM",
        "AIM2",  # memory B cells
        "IGHG1",
        "IGHG2",
        "IGHG3",
        "IGHG4",
        "IGHA1",
        "IGHA2",
        "TNFRSF13B",
        "ITGAX",  # effector B cells
        "FCRL4",
        "FCRL5",
        "ZEB2",
    ],
    "CD4_T_cell": [
        "FOXP3",  # master Treg TF
        "IL2RA",  # CD25 -- Treg activation marker
        "CTLA4",  # co-inhibitory; high in Tregs
        "TIGIT",  # co-inhibitory; enriched in Tregs
        "IL10",  # effector Treg cytokine
    ],
    "NK_cell": [
        "GNLY",  # granulysin -- cytotoxic NK
        "PRF1",  # perforin -- cytotoxic NK
        "GZMB",  # granzyme B -- cytotoxic NK
        "FCGR3A",  # CD16 -- high on CD56dim cytotoxic NK
        "NCAM1",  # CD56 -- high on CD56bright
        "XCL1",  # NK-derived chemokine; high on CD56bright
        "CCR7",
        "KIT",
        "CD8A",  # NKT markers
        "CD3E",
    ],
    "DC": [
        "AXL",  # ASDC markers
        "SIGLEC6",
        "HAMP",
        "CLEC9A",  # cDC1 markers
        "XCR1",
        "IDO1",
        "C1orf54",
        "CD1C",  # cDC2 markers
        "FCN1",
        "PILRA",
        "PTCRA",  # pDC markers
        "SMIM5",
        "LAMP5",
        "IL3RA",
        "JCHAIN",
    ],
}

# Level 1 (CellType1) per global Leiden cluster; None or omitted -> "Other"
GLOBAL_CLUSTER_ANNOTATIONS: dict[str, str | None] = {
    "0": None,
    "1": None,
    "2": None,
    "3": None,
    "4": None,
    "5": "CD4 T",
    "6": None,
    "7": "CD4 T",
    "8": None,
    "9": None,
    "10": None,
    "11": "NK",
    "12": None,
    "13": "NK",
    "14": "B",
    "15": "B",
    "16": None,
    "17": "DC",
    "18": "DC",
}

# Level 2 (CellType2) per sub-cluster of each lineage; None or omitted -> "Other"
SUBCLUSTER_ANNOTATIONS: dict[str, dict[str, str | None]] = {
    "B_cell": {
        "0": "B memory",
        "1": "B naive",
        "2": "B naive",
        "3": None,
        "4": "B naive",
        "5": None,
    },
    "CD4_T_cell": {
        "0": None,
        "1": None,
        "2": None,
        "3": None,
        "4": None,
        "5": None,
        "6": None,
        "7": "Treg",
        "8": None,
        "9": None,
        "10": None,
    },
    "NK_cell": {
        "0": "NK",
        "1": "NK",
        "2": None,
        "3": "NK",
        "4": None,
        "5": "NK_CD56bright",
        "6": None,
    },
    "DC": {
        "0": "pDC",
        "1": "cDC2",
        "2": "ASDC",
        "3": "cDC1",
        "4": "cDC2",
    },
}

GLOBAL_PANELS = {  # annotation column: title
    "CellType1": "CellType1 (transcript-based)",
    "CellType2": "CellType2 (transcript-based)",
    "pre_annotated_level1": "CellType1 (CITE-seq)",
    "pre_annotated_level2": "CellType2 (CITE-seq)",
}
OTHER = "Other"
UMAP = ["UMAP1", "UMAP2"]
OTHER_ALPHA = 0.15  # faint, as CELL_TYPE_COLORS["Treg"] is also gray
HIST_BINS = 50
HIST_ALPHA = 0.7
VIOLIN_FIGSIZE = (3.2, 1.8)  # in
LEGEND_MARKERSCALE = 4
DOT_SIZE_MAX = 40  # dot area (pt^2) of a gene expressed by every cell in a group
DOTPLOT_CELL = 0.17  # in per gene / sub-cluster
DOTPLOT_MARGINS = (2.0, 1.0)  # in, for labels, colorbar and legend


def makeFigure():
    res = annotation_inputs()
    cells = res["cells"]
    cells["CellType1"] = cells["leiden"].map(GLOBAL_CLUSTER_ANNOTATIONS).fillna(OTHER)
    cells["CellType2"] = OTHER
    for lineage, sub_map in SUBCLUSTER_ANNOTATIONS.items():
        if lineage in res["subs"]:
            labels = res["subs"][lineage]["cells"]["leiden_sub"].map(sub_map).dropna()
            cells.loc[labels.index, "CellType2"] = labels

    figs = qc_figures(res["qc"])
    for lineage, sub in res["subs"].items():
        missing = [g for g in CANONICAL_MARKERS[lineage] if g not in sub["expr"]]
        if missing:
            print(f"{lineage}: canonical markers not in HVG set (skipped): {missing}")
        figs[f"{lineage}_umap"] = lineage_umaps(lineage, sub["cells"])
        figs[f"{lineage}_markers"] = marker_dotplot(
            sub["expr"], sub["cells"]["leiden_sub"], f"{lineage} canonical markers"
        )

    fig, axes = plt.subplots(
        2, 2, figsize=(style.FIGURE_WIDTH_DOUBLE, 6), layout="constrained"
    )
    for ax, (column, title) in zip(axes.flat, GLOBAL_PANELS.items(), strict=True):
        umap_scatter(ax, cells, column, title, on_data=True)
    figs["global_annotations"] = fig

    if WRITE_EXPORTS:
        export(res, cells)
    return figs


def qc_figures(qc: dict) -> dict:
    fig, axes = plt.subplots(
        1,
        len(qc["top_genes"]),
        figsize=(style.FIGURE_WIDTH_DOUBLE, style.FIGSIZE["single_panel"][1]),
        layout="constrained",
    )
    for ax, (gene, expr) in zip(axes, qc["top_genes"].items(), strict=True):
        ax.hist(expr, bins=HIST_BINS, alpha=HIST_ALPHA, edgecolor="black")
        ax.set_title(f"Expression Distribution: {gene}")
        ax.set_xlabel("Expression Level")
        ax.set_ylabel("Number of Cells")
        style.set_tick_count(ax)
    figs = {"qc_top_gene_expression": fig}

    fig, axes = plt.subplots(1, 2, figsize=VIOLIN_FIGSIZE, layout="constrained")
    for ax, (key, title) in zip(
        axes,
        (
            ("n_genes", "Number of Genes per Cell"),
            ("total_counts", "Total Counts per Cell"),
        ),
        strict=True,
    ):
        sns.violinplot(y=qc[key], cut=0, linewidth=style.LINE_WIDTH_THIN, ax=ax)
        ax.set_title(title)
        ax.set_ylabel(key)
    figs["qc_cell_metrics"] = fig
    return figs


def lineage_umaps(lineage: str, cells: pd.DataFrame):
    """A lineage's Leiden sub-clusters and its pre-annotated cell types of
    interest on its UMAP."""
    relevant = cells["pre_annotated_level2"].isin(RELEVANT_SUBTYPES[lineage])
    cells = cells.assign(highlight=cells["pre_annotated_level2"].where(relevant, OTHER))
    fig, axes = plt.subplots(
        1, 2, figsize=(style.FIGURE_WIDTH_DOUBLE, 2.4), layout="constrained"
    )
    umap_scatter(axes[0], cells, "leiden_sub", f"{lineage} sub-clusters")
    umap_scatter(axes[1], cells, "highlight", f"{lineage} annotations")
    return fig


def umap_scatter(ax, cells: pd.DataFrame, column: str, title: str, on_data=False):
    """Cells on the UMAP colored by `column` ("Other" in gray), labeled in a
    legend or at each category's median."""
    labels = cells[column].astype(str)
    cats = sorted(
        set(labels) - {OTHER},
        key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 0, c),
    )
    if set(cats) <= style.CELL_TYPE_COLORS.keys():
        colors = style.CELL_TYPE_COLORS
    else:
        cmap = style.CMAPS["categorical" if len(cats) <= 10 else "categorical_large"]
        colors = dict(zip(cats, style.categorical_colors(len(cats), cmap), strict=True))
    points = {"s": style.POINT_SIZE_XS, "linewidths": 0, "rasterized": True}
    other = cells.loc[labels == OTHER, UMAP]
    ax.scatter(
        *other.T.values, color=style.COLORS["neutral"], alpha=OTHER_ALPHA, **points
    )
    for cat in cats:
        xy = cells.loc[labels == cat, UMAP]
        ax.scatter(*xy.T.values, color=colors[cat], label=cat, **points)
        if on_data:
            ax.text(*xy.median(), cat, fontsize=style.FONT_SIZE_ANNOT, ha="center")
    if not on_data:
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=LEGEND_MARKERSCALE
        )
    ax.set(title=title, xlabel=UMAP[0], ylabel=UMAP[1], xticks=[], yticks=[])
    ax.set_aspect("equal")
    ax.grid(False)


def marker_dotplot(expr: pd.DataFrame, groups: pd.Series, title: str):
    """Mean expression (scaled 0-1 per gene) and fraction of expressing cells
    of each gene per group, as in `scanpy.pl.dotplot(standard_scale="var")`."""
    order = sorted(groups.unique(), key=int)
    mean = expr.groupby(groups).mean().loc[order]
    frac = (expr > 0).groupby(groups).mean().loc[order]
    scaled = (mean - mean.min()) / (mean.max() - mean.min())
    x, y = np.meshgrid(range(expr.shape[1]), range(len(order)))
    fig, ax = plt.subplots(
        figsize=(
            DOTPLOT_MARGINS[0] + DOTPLOT_CELL * expr.shape[1],
            DOTPLOT_MARGINS[1] + DOTPLOT_CELL * len(order),
        ),
        layout="constrained",
    )
    dots = ax.scatter(
        x.ravel(),
        y.ravel(),
        s=frac.to_numpy().ravel() * DOT_SIZE_MAX,
        c=scaled.to_numpy().ravel(),
        cmap=style.CMAPS["sequential"],
        vmin=0,
        vmax=1,
        edgecolors="black",
        linewidths=style.LINE_WIDTH_THIN,
    )
    ax.set_xticks(range(expr.shape[1]), expr.columns, rotation=90)
    ax.set_yticks(range(len(order)), order)
    ax.set(xlim=(-0.5, expr.shape[1] - 0.5), ylim=(len(order) - 0.5, -0.5))
    ax.set(title=title, ylabel="Sub-cluster")
    ax.grid(False)
    fig.colorbar(dots, ax=ax, label="Mean expression\n(scaled)", shrink=0.8)
    fig.legend(
        *dots.legend_elements(
            prop="sizes", num=4, func=lambda s: s / DOT_SIZE_MAX, color="gray"
        ),
        title="Fraction\nexpressing",
        loc="outside right upper",
    )
    return fig


def export(res: dict, cells: pd.DataFrame) -> None:
    """Write the per-cluster marker genes for review and the transcript-based
    annotations into the CITE-seq annotation file."""
    ANNOT_DIR.mkdir(exist_ok=True)
    write_markers(
        res["global_markers"],
        "Cluster",
        "Leiden Cluster Marker Genes",
        GLOBAL_INSTRUCTION,
        "cluster_markers_for_annotation.md",
    )
    for lineage, sub in res["subs"].items():
        write_markers(
            sub["markers"],
            "Sub-cluster",
            f"{lineage} Sub-cluster Marker Genes",
            SUBCLUSTER_INSTRUCTION.format(target=SUBCLUSTER_TARGETS[lineage]),
            f"{lineage}_subclusters_for_annotation.md",
        )

    # CITE-seq rows align by position with the scRNA-seq cells
    annot_df = pd.read_parquet(ANNOT_PATH)
    assert annot_df.shape[0] == cells.shape[0], "Annotation rows and cells misaligned"
    annot_df["CellType1_RNA"] = cells["CellType1"].to_numpy()
    annot_df["CellType2_RNA"] = cells["CellType2"].to_numpy()
    annot_df.to_parquet(ANNOT_PATH, compression="zstd")
    print(f"Updated RNA annotations for {annot_df.shape[0]} cells in {ANNOT_PATH}")
    print(annot_df[["CellType1", "CellType2", "CellType1_RNA", "CellType2_RNA"]].head())


def write_markers(markers: dict, group_label: str, title: str, instruction: str, name):
    lines = [f"# {title}", "", instruction, ""]
    for group, genes in markers.items():
        lines += [f"## {group_label} {group}", ", ".join(genes), ""]
    (ANNOT_DIR / name).write_text("\n".join(lines))
    print(f"Exported marker genes for {len(markers)} groups to {ANNOT_DIR / name}")


@common.cache
def annotation_inputs(
    data_path: str = DATA_PATH,
    prefix: str = PREFIX,
    n_top_expressed: int = N_TOP_EXPRESSED,
    min_mean: float = MIN_MEAN,
    max_mean: float = MAX_MEAN,
    min_disp: float = MIN_DISP,
    n_global_pcs: int = N_GLOBAL_PCS,
    n_neighbors: int = N_NEIGHBORS,
    global_resolution: float = GLOBAL_LEIDEN_RESOLUTION,
    broad_cluster_assignments: dict = BROAD_CLUSTER_ASSIGNMENTS,
    subcluster_resolutions: list = SUBCLUSTER_LEIDEN_RESOLUTIONS,
    n_subcluster_pcs: int = N_SUBCLUSTER_PCS,
    canonical_markers: dict = CANONICAL_MARKERS,
    n_top_marker_genes: int = N_TOP_MARKER_GENES,
) -> dict:
    """Clusters the scRNA-seq data globally and per broad lineage. Returns QC
    values (raw counts), global cells (UMAP, Leiden cluster, CITE-seq
    annotations), and per lineage its cells (UMAP, sub-cluster, CITE-seq
    annotation) and log-normalized canonical marker expression, plus each
    clustering's top marker genes per cluster."""
    adata = compute_cell_metrics(load_scRNAseq_data(data_path, prefix))
    top = adata.var_names[np.argsort(adata.X.mean(axis=0).A1)[-n_top_expressed:]]
    qc = {
        "top_genes": {g: adata[:, g].X.toarray().ravel() for g in top},
        "n_genes": adata.obs["n_genes"].to_numpy(),
        "total_counts": adata.obs["total_counts"].to_numpy(),
    }
    # Read directly rather than through importCITE, which drops doublets; these
    # labels are attached by row position to every scRNA-seq cell
    annot_df = pd.read_parquet(ANNOT_PATH)
    reference = {f"pre_annotated_level{i}": annot_df[f"CellType{i}"] for i in (1, 2)}

    adata = normalize_and_log(adata)
    adata_global = reduce_dims(adata, min_mean, max_mean, min_disp, n_global_pcs)
    adata_global = cluster_cells(
        adata_global, n_global_pcs, n_neighbors, global_resolution, "leiden"
    )
    adata_global = add_reference_annotations(adata_global, reference)
    adata_global = rank_marker_genes(adata_global, "leiden")

    subs = {}
    for (lineage, cluster_ids), resolution in zip(
        broad_cluster_assignments.items(), subcluster_resolutions, strict=True
    ):
        if not cluster_ids:
            print(f"Skipping {lineage}: no clusters assigned")
            continue
        adata_sub = subset_cells(adata, adata_global, cluster_ids)
        adata_sub = reduce_dims(adata_sub, min_mean, max_mean, min_disp, n_global_pcs)
        adata_sub = cluster_cells(
            adata_sub, n_subcluster_pcs, n_neighbors, resolution, "leiden_sub"
        )
        adata_sub = rank_marker_genes(adata_sub, "leiden_sub")
        present = [g for g in canonical_markers[lineage] if g in adata_sub.var_names]
        subs[lineage] = {
            "cells": umap_cells(adata_sub, ["leiden_sub", "pre_annotated_level2"]),
            "expr": sc.get.obs_df(adata_sub, keys=present, use_raw=True),
            "markers": top_markers(adata_sub, "leiden_sub", n_top_marker_genes),
        }
    return {
        "qc": qc,
        "cells": umap_cells(adata_global, ["leiden", *reference]),
        "global_markers": top_markers(adata_global, "leiden", n_top_marker_genes),
        "subs": subs,
    }


def umap_cells(adata: sc.AnnData, columns: list[str]) -> pd.DataFrame:
    """Each cell's UMAP coordinates and `columns` of its annotations."""
    umap = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names, columns=UMAP)
    return umap.join(adata.obs[columns].astype(str))


def top_markers(adata: sc.AnnData, groupby: str, n: int) -> dict[str, list[str]]:
    """Each group's top `n` marker genes by Wilcoxon score."""
    ranked = sc.get.rank_genes_groups_df(adata, group=None)
    return {
        g: ranked[ranked["group"] == g].nlargest(n, "scores")["names"].tolist()
        for g in sorted(adata.obs[groupby].unique(), key=int)
    }
