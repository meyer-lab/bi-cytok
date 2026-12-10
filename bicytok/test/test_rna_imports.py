"""
Unit test file for scRNA-seq loading and count normalization.
"""

import numpy as np

from ..imports import importRNA, normalize_counts


def test_importRNA_contract():
    """importRNA must return the same shape of output as importCITE."""
    RNA_DF, cell_types = importRNA("CellType2")

    assert RNA_DF.shape[0] == cell_types.shape[0]
    assert cell_types.name == "Cell Type"
    assert not [
        col
        for col in RNA_DF.columns
        if col.startswith("Unnamed") or col.startswith("CellType")
    ]
    assert np.issubdtype(RNA_DF.to_numpy().dtype, np.number)


def test_normalize_counts_equalizes_depth():
    """Cells sequenced at different depths must end up on a common scale."""
    counts = np.array([[1.0, 1.0, 2.0], [10.0, 10.0, 20.0], [0.0, 0.0, 0.0]])

    normalized = normalize_counts(counts, target_sum=100, log=False)

    assert np.allclose(normalized[0], normalized[1])
    assert np.allclose(normalized[:2].sum(axis=1), 100)
    assert np.isfinite(normalized).all()  # empty cell must not divide by zero


def test_normalize_counts_log_and_passthrough():
    counts = np.array([[1.0, 3.0], [2.0, 2.0]])

    assert np.allclose(
        normalize_counts(counts, target_sum=None, log=True), np.log1p(counts)
    )
    assert np.allclose(normalize_counts(counts, target_sum=None, log=False), counts)
