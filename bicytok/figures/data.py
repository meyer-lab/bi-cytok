"""Data shared across figures: scan result locations and loaders."""

import functools
from pathlib import Path

import pandas as pd
import yaml

DATA_DIR = Path("/home/sama/receptor_sweep_data")

SCANS = {
    "selec": DATA_DIR / "20260520_selec_scan_full.csv",
    "dist": DATA_DIR / "20260520_dist_scan_full_filt.csv",
    "selec_bival": DATA_DIR / "20260529_selec_scan_full_bival.csv",
    "selec_mixval": DATA_DIR / "20260608_selec_scan_full_mix-val.csv",
}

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


@functools.cache
def scan_params(scan: str) -> dict:
    """The parameters YAML written beside scan `scan`'s CSV."""
    return yaml.safe_load(SCANS[scan].with_suffix(".yaml").read_text())


@functools.cache
def read_scan(scan: str) -> pd.DataFrame:
    """Scan `scan`'s results, one row per cell type and receptor pair."""
    return pd.read_csv(SCANS[scan])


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
