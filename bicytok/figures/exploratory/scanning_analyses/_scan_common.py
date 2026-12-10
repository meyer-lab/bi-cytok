"""Scan loading and per-pair helpers shared by the scanning analyses."""

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from ... import data, style

METRIC_LABELS = {
    "Selectivity": "Binding model selectivity",
    "KL_Divergence": "KL divergence",
    "EMD": "EMD",
}
SELEC_COLUMNS = [
    "Cell_Type",
    "Receptor_1",
    "Receptor_2",
    "Selectivity",
    "Kx_star",
    "Affinity_Receptor_0",
    "Affinity_Receptor_1",
    "Affinity_Receptor_2",
]


def scan_metric(key: str, kl_metric: str) -> tuple[data.Scan, np.ndarray, str]:
    """Scan `key`, its metric array [rec, rec, cell type] and the metric's label:
    selectivity for selectivity scans, `kl_metric` (KL_Divergence or EMD) for
    distance scans."""
    scan = data.load_scan(key)
    column = "Selectivity" if scan.scan_type == "selectivity" else kl_metric
    return scan, scan.metrics[column], METRIC_LABELS[column]


def pair_indices(scan: data.Scan) -> tuple[np.ndarray, np.ndarray]:
    """(row, column) indices of the scanned receptor pairs: the lower triangle,
    or every pair for asymmetric scans."""
    k = len(scan.receptors) - 1 if scan.asym else 0
    return np.tril_indices(len(scan.receptors), k=k)


def target_labels(scan: data.Scan) -> tuple[str, str]:
    """Axis labels for target receptors 1 and 2, with valencies if asymmetric."""
    if not scan.asym:
        return "Target 1", "Target 2"
    valency = scan.params["binding_model"]["complex_valency_signal-target1-target2"]
    return f"Target 1, Valency {valency[0][1]}", f"Target 2, Valency {valency[0][2]}"


def gray_upper_triangle(ax, n: int) -> None:
    """Cover a symmetric n x n heatmap's unscanned upper triangle in gray."""
    for i in range(n):
        for j in range(i + 1, n):
            ax.add_patch(
                Rectangle((j, i), 1, 1, color=style.COLORS["neutral"], zorder=3)
            )


def selec_rows(key: str) -> pd.DataFrame:
    """Selectivity scan `key`'s successfully optimized rows (failed and
    unscanned pairs, NaN in every output, dropped)."""
    assert data.scan_params(key)["scan_type"] == "selectivity", (
        f"{key} is not a selectivity scan; Kx* and affinities are only optimized there."
    )
    return data.read_scan(key)[SELEC_COLUMNS].dropna(subset=["Selectivity"])


def pair_gains(df: pd.DataFrame, signal: str = data.SIGNAL_RECEPTOR) -> pd.DataFrame:
    """`selec_rows`' two-target pairs (no diagonal or signal receptor) with
    their synergy gain: selectivity / the larger of the two receptors'
    monospecific (diagonal) selectivities, and its log2. Diagonal entries model
    one receptor carrying the combined target valency, so total valency is
    held fixed."""
    mono = df[df["Receptor_1"] == df["Receptor_2"]].set_index(
        ["Cell_Type", "Receptor_1"]
    )["Selectivity"]
    assert mono.index.is_unique, "Duplicate monospecific (cell type, receptor) entries."
    pairs = df[
        (df["Receptor_1"] != df["Receptor_2"])
        & (df["Receptor_1"] != signal)
        & (df["Receptor_2"] != signal)
    ].copy()
    mono1, mono2 = (
        mono.reindex(list(zip(pairs["Cell_Type"], pairs[r], strict=True))).to_numpy()
        for r in ("Receptor_1", "Receptor_2")
    )
    pairs["gain"] = pairs["Selectivity"] / np.maximum(mono1, mono2)
    pairs["log2_gain"] = np.log2(pairs["gain"])
    return pairs.dropna(subset=["gain"])


def pair_key(df: pd.DataFrame) -> np.ndarray:
    """Per-pair key (cell type + sorted receptor pair) to match pairs across scans."""
    recs = np.sort(df[["Receptor_1", "Receptor_2"]].to_numpy(), axis=1)
    return df["Cell_Type"].to_numpy() + "|" + recs[:, 0] + "|" + recs[:, 1]
