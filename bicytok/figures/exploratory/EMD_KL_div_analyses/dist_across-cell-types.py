"""Top distance metrics across cell types.

For each cell type (against all other cells, balanced samples), the receptor
with the highest 1D KL divergence and EMD, identifying cell-type-specific
markers.

Figures:
- `top_KL`: epitopes with the top KL divergence value for each cell type ("cell
  type: epitope" on x), in descending order.
- `top_EMD`: epitopes with the top EMD value for each cell type, same formatting.
Prints: the sample size and cell types.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from ....distance_metric_funcs import KL_EMD_1D
from ... import common, data, style
from ._dist_common import bar_chart

SAMPLE_SIZE = 100
CELL_CATEGORIZATION = "CellType2"
FIGSIZE = (style.FIGURE_WIDTH_DOUBLE, 2.6)


def makeFigure():
    top = top_receptor_per_cell_type()
    print(f"{SAMPLE_SIZE} cells sampled per cell type.")
    print(f"Cell types: {', '.join(top['cell_type'])}")
    figs = {}
    for key, label in (("KL", "KL Divergence"), ("EMD", "EMD")):
        sub = top.sort_values(key, ascending=False)
        fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
        bar_chart(
            ax,
            sub["cell_type"] + ": " + sub[f"{key}_receptor"],
            sub[key],
            label,
            "black",
        )
        ax.set_xlabel("Cell Type: Epitope")
        figs[f"top_{key}"] = fig
    return figs


@common.cache
def top_receptor_per_cell_type(
    sample_size: int = SAMPLE_SIZE, cell_categorization: str = CELL_CATEGORIZATION
) -> pd.DataFrame:
    """Each cell type's receptor with the highest 1D KL divergence and EMD."""
    cite = data.cite_cells(cell_categorization)
    rows = []
    for cell_type in cite["Cell Type"].unique():
        df, receptors, targ = data.sample_filtered(
            cite, cell_type, sample_size, balance=True
        )
        KL, EMD = (
            np.nan_to_num(v) for v in KL_EMD_1D(df[receptors].to_numpy(), targ, ~targ)
        )
        rows.append(
            {
                "cell_type": cell_type,
                "KL": KL.max(),
                "KL_receptor": receptors[KL.argmax()],
                "EMD": EMD.max(),
                "EMD_receptor": receptors[EMD.argmax()],
            }
        )
    return pd.DataFrame(rows)
