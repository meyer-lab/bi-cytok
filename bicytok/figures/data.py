"""Data shared across figures: scan result locations and loaders."""

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA_DIR = Path("/home/sama/receptor_sweep_data")

# Scan results: a CSV (one row per cell type and receptor pair) with a YAML of
# the scan's parameters beside it
SCANS = {
    "selec": "20260520_selec_scan_full",
    "dist": "20260520_dist_scan_full_filt",
    "selec_bival": "20260529_selec_scan_full_bival",
    "dist_expr_matched": "20260529_dist_scan_full_expr-matched_filt",
    "selec_sigCD122": "20260604_selec_scan_full_sigCD122",
    "selec_mixval": "20260608_selec_scan_full_mix-val",
    "selec_sigCD28": "20260609_selec_scan_full_sigCD28",
    "selec_rand42_prot1": "20260720_selec_scan_rand42_prot1",
    "selec_rand42_prot2": "20260720_selec_scan_rand42_prot2",
    "selec_RNA_annot": "20260721_selec_scan_full_RNA-annot",
    "selec_norm_filt_kxup": "20260723_selec_scan_full_norm_filt_kxup",
    "selec_norm_filt_100": "20260804_selec_scan_full_norm_filt_100",
    "selec_rand41": "20260804_selec_scan_full_rand41",
    "selec_filt1-5": "post-hoc_filt_results/20260520_selec_scan_full_filt1-5",
    "selec_filt2": "post-hoc_filt_results/20260520_selec_scan_full_filt2",
    "selec_filt3": "post-hoc_filt_results/20260520_selec_scan_full_filt3",
}
SIGNAL_RECEPTOR = "Prototype_Signal_Receptor"  # selectivity scans' generic signal arm

# Scan metrics that figures compare: scan, CSV column, axis label
METRICS = {
    "EMD": ("dist", "EMD", "EMD"),
    "KL": ("dist", "KL_Divergence", "KL divergence"),
    "Selectivity": ("selec", "Selectivity", "Binding model selectivity"),
}
SCAN_TYPE_FOR_COLUMN = {
    "Selectivity": "selectivity",
    "EMD": "KL_EMD",
    "KL_Divergence": "KL_EMD",
}


@dataclass(frozen=True)
class Scan:
    """A scan's results as (receptor, receptor, cell type) arrays, indexed by
    `receptors` and `cell_types` (both sorted); missing pairs are NaN."""

    params: dict
    receptors: list[str]
    cell_types: list[str]
    metrics: dict[str, np.ndarray]  # CSV column -> array; affinities add a 4th axis

    @property
    def scan_type(self) -> str:
        return self.params["scan_type"]

    @property
    def asym(self) -> bool:
        """Whether (A, B) and (B, A) are distinct pairs (asymmetric valency)."""
        return self.params.get("binding_model", {}).get("asym_targs", False)


def scan_path(scan: str) -> Path:
    return DATA_DIR / f"{SCANS[scan]}.csv"


@functools.cache
def scan_params(scan: str) -> dict:
    """The parameters YAML written beside scan `scan`'s CSV."""
    return yaml.safe_load(scan_path(scan).with_suffix(".yaml").read_text())


@functools.cache
def read_scan(scan: str) -> pd.DataFrame:
    """Scan `scan`'s results, one row per cell type and receptor pair."""
    return pd.read_csv(scan_path(scan))


@functools.cache
def load_scan(scan: str) -> Scan:
    """Scan `scan`'s results as arrays: `Selectivity`, `Kx_star` and
    `Affinity` (last axis: signal, receptor 1, receptor 2) for selectivity
    scans, `KL_Divergence` and `EMD` for distance scans."""
    df = read_scan(scan)
    receptors = sorted(set(df["Receptor_1"]) | set(df["Receptor_2"]))
    cell_types = sorted(df["Cell_Type"].unique())
    i = df["Receptor_1"].map({r: n for n, r in enumerate(receptors)}).to_numpy()
    j = df["Receptor_2"].map({r: n for n, r in enumerate(receptors)}).to_numpy()
    k = df["Cell_Type"].map({c: n for n, c in enumerate(cell_types)}).to_numpy()
    shape = (len(receptors), len(receptors), len(cell_types))
    metrics = {}
    for column in ("Selectivity", "Kx_star", "KL_Divergence", "EMD"):
        if column in df:
            metrics[column] = np.full(shape, np.nan)
            metrics[column][i, j, k] = df[column]
    affinities = sorted(c for c in df if c.startswith("Affinity_Receptor_"))
    if affinities:
        metrics["Affinity"] = np.full((*shape, len(affinities)), np.nan)
        metrics["Affinity"][i, j, k] = df[affinities].to_numpy()
    return Scan(scan_params(scan), receptors, cell_types, metrics)


def metric_comparison(
    metric_a: str, metric_b: str, cell_types: list[str] | None = None
) -> pd.DataFrame:
    """Two scan metrics side by side (columns `s1`, `s2`) per cell type and
    receptor pair, over `cell_types` or every cell type both scans share."""
    frames = []
    for metric in (metric_a, metric_b):
        scan, column, _ = METRICS[metric]
        assert scan_params(scan)["scan_type"] == SCAN_TYPE_FOR_COLUMN[column]
        frames.append(
            read_scan(scan)[["Cell_Type", "Receptor_1", "Receptor_2", column]].rename(
                columns={column: f"s{len(frames) + 1}"}
            )
        )
    df = frames[0].merge(frames[1], on=["Cell_Type", "Receptor_1", "Receptor_2"])
    df = df.rename(columns={"Cell_Type": "cell_type"}).dropna(subset=["s1", "s2"])
    if cell_types is not None:
        df = df[df["cell_type"].isin(cell_types)]
    return df.reset_index(drop=True)
