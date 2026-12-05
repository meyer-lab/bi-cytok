"""Valency composition scan of three target receptors.

For each total valency, optimizes the selectivity of every split of the binding
subunits among three target receptors, with a fixed number of signal subunits
(a simulated signal receptor). Off-target cells are sampled in set proportions
and receptor abundances optionally scaled to a common mean.

Figures:
- `ternary_selectivity`: one ternary heatmap per total valency (each vertex = 100%
  allocation to that binding receptor, color = selectivity on a shared scale, star
  = optimal composition, labeled with its subunit counts).
Prints: the sampled cell type composition, each composition's optimal affinities,
Kx* and selectivity, and the total processing time.
"""

import time

import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon

from ... import common, data, style

SAMPLE_SIZE = 2500
TARG_CELL = "CD4 TEM"
DOSE = 1e-10
CELL_CATEGORIZATION = "CellType2"
RECEPTORS = ["sim_signal", "Integrin-7", "CD45RO", "CD4-1"]  # signal, 3 targets
OFF_TARG_CELLS = ["CD4 TCM", "CD8 TEM", "CD4 CTL", "CD4 Naive"]
CD8_PROP = 0.33
OFF_TARG_PROPS = [(1 - CD8_PROP) / 3, CD8_PROP, (1 - CD8_PROP) / 3, (1 - CD8_PROP) / 3]
SIGNAL_VALENCY = 1
MAX_VALENCY = 6
INIT_VALS = [6.0, 7.0, 7.0, 7.0, -9.0]
KX_STAR_BOUNDS = (-15, -5)
AFFINITY_BOUNDS = (3.0, 15.0)
EXPR_MATCH_INDEX = 3  # scale every receptor to this one's mean; None to skip

FIG_HEIGHT = 1.7  # in
GRID_RESOLUTION = 200
CONTOUR_LEVELS = 50
STAR_SIZE = 3 * style.POINT_SIZE_FOREGROUND
VERTEX_LABEL_OFFSET = 0.06
AXIS_PAD = 0.08  # around the triangle, in units of its side
TOP_PAD = 0.2  # above the top vertex, leaving room for its label
SQRT3_2 = np.sqrt(3) / 2


def makeFigure():
    df, composition, seconds = composition_selectivities()
    print(f"Sampled cell types:\n{composition}")
    targets = RECEPTORS[1:]
    for row in df.itertuples(index=False):
        counts = ", ".join(f"{t}: {n}" for t, n in zip(targets, row.n, strict=True))
        print(
            f"(Signal: {SIGNAL_VALENCY}, {counts}) Affinities: {row.affs}, "
            f"Kx*: {row.kx_star:.2e}, Selectivity: {row.selectivity:.4f}"
        )
    print(f"Total processing time: {seconds:.2f} seconds")

    totals = range(SIGNAL_VALENCY + 1, MAX_VALENCY + 1)
    plotted = df[df["total"].isin(totals)]["selectivity"]
    norm = plt.Normalize(plotted.min(), plotted.max())
    cmap = style.CMAPS["sequential"]
    fig, axes = plt.subplots(
        1,
        len(totals),
        figsize=(style.FIGURE_WIDTH_DOUBLE, FIG_HEIGHT),
        layout="constrained",
    )
    for ax, total in zip(axes, totals, strict=True):
        sub = df[df["total"] == total]
        binding = total - SIGNAL_VALENCY
        x, y = bary_to_cart(np.stack(sub["n"]) / binding)
        xi, yi = np.meshgrid(*[np.linspace(0, 1, GRID_RESOLUTION)] * 2)
        zi = mtri.LinearTriInterpolator(mtri.Triangulation(x, y), sub["selectivity"])(
            xi, yi
        )
        ax.contourf(xi, yi, zi, levels=CONTOUR_LEVELS, cmap=cmap, norm=norm, zorder=0)
        ax.scatter(
            x,
            y,
            c=sub["selectivity"],
            cmap=cmap,
            norm=norm,
            s=style.POINT_SIZE_FOREGROUND,
            edgecolors="white",
            linewidths=style.LINE_WIDTH_THIN,
            zorder=4,
        )
        best = np.argmax(sub["selectivity"].to_numpy())
        ax.scatter(
            x[best],
            y[best],
            marker="*",
            s=STAR_SIZE,
            color="white",
            edgecolors="black",
            linewidths=style.LINE_WIDTH_THIN,
            zorder=5,
        )
        ax.annotate(
            str(tuple(int(n) for n in sub["n"].iloc[best])),
            xy=(x[best], y[best]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=style.FONT_SIZE_ANNOT,
            bbox={
                "fc": "white",
                "ec": "none",
                "alpha": style.LEGEND_FRAMEALPHA,
                "pad": 0.5,
            },
            zorder=6,
        )
        draw_ternary_frame(ax, targets, gridlines=binding)
        ax.set_title(f"Total valency {total}\n(binding = {binding})")
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        label="Selectivity",
        shrink=0.7,
    )
    fig.suptitle(
        f"Selectivity vs. binding receptor composition "
        f"(signal: {RECEPTORS[0]}, valency {SIGNAL_VALENCY})",
        fontsize=style.FONT_SIZE_TITLE,
    )
    return {"ternary_selectivity": fig}


def bary_to_cart(fracs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian coordinates of ternary fractions (columns t1, t2, t3), with t1
    at the bottom left, t2 at the bottom right and t3 at the top."""
    t2, t3 = fracs[..., 1], fracs[..., 2]
    return t2 + t3 / 2, SQRT3_2 * t3


def draw_ternary_frame(ax, labels: list[str], gridlines: int) -> None:
    """Triangle border, `gridlines` lines parallel to each side, vertex labels."""
    corners = np.array([[0, 0], [1, 0], [0.5, SQRT3_2]])
    ax.add_patch(
        Polygon(
            corners, fill=False, edgecolor="black", linewidth=style.LINE_WIDTH, zorder=3
        )
    )
    for f in np.linspace(0, 1, gridlines + 2)[1:-1]:
        g = 1 - f
        for ends in (
            [[f, g, 0], [f, 0, g]],  # constant t1
            [[g, f, 0], [0, f, g]],  # constant t2
            [[g, 0, f], [0, g, f]],  # constant t3
        ):
            ax.plot(
                *bary_to_cart(np.array(ends)),
                color="gray",
                lw=style.LINE_WIDTH_THIN,
                alpha=style.GRID_ALPHA,
                zorder=1,
            )
    off = VERTEX_LABEL_OFFSET
    for (x, y), label, va in zip(
        [(0, -off), (1, -off), (0.5, SQRT3_2 + off)],
        labels,
        ["top", "top", "bottom"],
        strict=True,
    ):
        ax.text(x, y, label, ha="center", va=va, fontsize=style.FONT_SIZE_TICK)
    ax.set_xlim(-AXIS_PAD, 1 + AXIS_PAD)
    ax.set_ylim(-AXIS_PAD, SQRT3_2 + TOP_PAD)
    ax.set_aspect("equal")
    ax.axis("off")


@common.cache
def composition_selectivities(
    receptors: list = RECEPTORS,
    targ_cell: str = TARG_CELL,
    off_targ_cells: list = OFF_TARG_CELLS,
    off_targ_props: list = OFF_TARG_PROPS,
    dose: float = DOSE,
    signal_valency: int = SIGNAL_VALENCY,
    max_valency: int = MAX_VALENCY,
    init_vals: list = INIT_VALS,
    kx_star_bounds: tuple = KX_STAR_BOUNDS,
    affinity_bounds: tuple = AFFINITY_BOUNDS,
    expr_match_index: int | None = EXPR_MATCH_INDEX,
    cell_categorization: str = CELL_CATEGORIZATION,
    sample_size: int = SAMPLE_SIZE,
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Optimal selectivity, affinities and Kx* of each composition (`n`: the
    three targets' subunit counts) of each total valency, the sample's cell type
    counts, and the seconds the optimizations took."""
    sample = data.sample_cells(
        sample_size,
        targ_cell,
        cell_categorization,
        insert_mock_signal_rec=True,
        offTargCellTypes=off_targ_cells,
        off_targ_proportions=off_targ_props,
    )
    recs = sample[receptors].to_numpy()
    if expr_match_index is not None:
        recs = recs * recs[:, expr_match_index].mean() / recs.mean(axis=0)
    targ_mask = (sample["Cell Type"] == targ_cell).to_numpy()
    rows = []
    start = time.time()
    for total in range(signal_valency, max_valency + 1):
        binding = total - signal_valency
        for n1 in range(binding + 1):
            for n2 in range(binding - n1 + 1):
                n = (n1, n2, binding - n1 - n2)
                selec, affs, kx_star = data.optimal_selectivity(
                    recs,
                    targ_mask,
                    dose,
                    [[signal_valency, *n]],
                    init_vals=np.array(init_vals),
                    Kx_star_bounds=kx_star_bounds,
                    affinity_bounds=affinity_bounds,
                )
                rows.append(
                    {
                        "total": total,
                        "n": n,
                        "selectivity": selec,
                        "affs": affs,
                        "kx_star": kx_star,
                    }
                )
    return pd.DataFrame(rows), sample["Cell Type"].value_counts(), time.time() - start
