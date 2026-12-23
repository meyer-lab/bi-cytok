"""Selectivity of a pre-specified receptor combination.

Optimizes the affinities of one complex of the given receptors (the first is the
signal receptor) and valencies for the target cell type against all others.

Figures: none; prints the processing time and the calculated selectivity.
"""

import time

import numpy as np

from .... import imports
from ... import common, data

SAMPLE_SIZE = 100
TARG_CELL = "Treg"
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
RECEPTORS = ["CD122", "CD25", "CD4-1", "CD27"]
VALENCIES = np.array([[1, 1, 1, 1]])


def makeFigure():
    selectivity, seconds = combination_selectivity()
    print(f"Processing time for {RECEPTORS}: {seconds} seconds")
    print(
        f"Selectivity for {RECEPTORS} with valencies {VALENCIES} at dose {DOSE}: "
        f"{selectivity}"
    )
    print(
        f"Target cells: {TARG_CELL}, against all other cell types; {SAMPLE_SIZE} "
        f"cells; signal receptor {RECEPTORS[0]}"
    )
    return {}


@common.cache
def combination_selectivity(
    receptors: list = RECEPTORS,
    valencies: np.ndarray = VALENCIES,
    targ_cell: str = TARG_CELL,
    dose: float = DOSE,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> tuple[float, float]:
    """Optimal selectivity of the complex and the seconds its optimization took."""
    filtered = imports.filter_receptor_abundances(
        data.cite_cells(cell_categorization), targ_cell, whitelist=receptors
    )
    sample = imports.sample_receptor_abundances(
        filtered, min(sample_size, filtered.shape[0]), targ_cell
    )
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    start = time.time()
    selectivity, _, _ = data.optimal_selectivity(
        sample[receptors].to_numpy(), targ_mask, dose, valencies
    )
    return selectivity, time.time() - start
