"""Maximum 1D vs 2D scan metric per target cell type: does the best receptor pair
beat the best single receptor? 1D scores are the scan matrix's diagonal (both
target slots on one receptor), 2D scores the best pair of distinct receptors;
the signal receptor is excluded from both."""

import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from . import data, style

LOWVAL_SCAN = "selec"  # fixed bivalent: pairing rarely beats one receptor (Figure 3)
HIGHVAL_SCAN = "selec_bival"  # fixed tetravalent (Figure 4)
MIXVAL_SCAN = "selec_mixval"  # mixed (asymmetric) tetravalent
# Label red points only if the 2D/1D ratio drops below this threshold
SCATTER_LABEL_DECLINE_THRESHOLD = 0.99
GAIN_YLIM_MIN = (np.log2(0.98), 0.02)  # gain bars always show at least this range
BAR_LABEL_ROTATION = 60
LABEL_EXPAND = (1.5, 2.0)  # adjust_text padding around labels (x, y)
GAIN_YLIM_PAD = 0.4  # fraction of the largest |gain|, room for the ratio labels


def signal_index(scan: data.Scan) -> int | None:
    """Index of a selectivity scan's signal receptor (None for distance scans)."""
    if scan.scan_type != "selectivity":
        return None
    signal = scan.params["binding_model"]["signal_receptor"]
    return scan.receptors.index(
        data.SIGNAL_RECEPTOR if signal == "prototype" else signal
    )


def top_hits_df(scan_key: str, column: str = "Selectivity") -> pd.DataFrame:
    """Per cell type: max 1D metric and its receptor, max 2D metric and its pair,
    2D/1D and log2(2D/1D); sorted by max 2D."""
    scan = data.load_scan(scan_key)
    metric = scan.metrics[column]
    n = len(scan.receptors)
    rows, cols = (
        np.where(~np.eye(n, dtype=bool)) if scan.asym else np.tril_indices(n, k=-1)
    )
    sig = signal_index(scan)
    if sig is not None:
        keep = (rows != sig) & (cols != sig)
        rows, cols = rows[keep], cols[keep]

    records = []
    for k, cell_type in enumerate(scan.cell_types):
        diag = np.diag(metric[:, :, k]).copy()
        if sig is not None:
            diag[sig] = np.nan
        pairs = metric[rows, cols, k]
        best_1d, best_2d = int(np.nanargmax(diag)), int(np.nanargmax(pairs))
        ratio = pairs[best_2d] / diag[best_1d] if diag[best_1d] > 0 else np.nan
        records.append(
            {
                "Cell Type": cell_type,
                "Max 1D": diag[best_1d],
                "Best 1D Receptor": scan.receptors[best_1d],
                "Max 2D": pairs[best_2d],
                "Best 2D Receptor 1": scan.receptors[rows[best_2d]],
                "Best 2D Receptor 2": scan.receptors[cols[best_2d]],
                "2D/1D": ratio,
                "log2(2D/1D)": np.log2(ratio) if ratio > 0 else np.nan,
            }
        )
    print(
        f"{data.SCANS[scan_key]}: scan_type={scan.scan_type}, asym_targs={scan.asym}, "
        f"{n} receptors, {len(scan.cell_types)} cell types"
    )
    return (
        pd.DataFrame(records)
        .sort_values("Max 2D", ascending=False)
        .reset_index(drop=True)
    )


def improved_colors(improved) -> list:
    return [
        style.COLORS["improved"] if i else style.COLORS["declined"] for i in improved
    ]


def top_hits_scatter(
    ax: Axes,
    df: pd.DataFrame,
    metric: str = "selectivity",
    decline_threshold: float = SCATTER_LABEL_DECLINE_THRESHOLD,
) -> None:
    """Max 1D vs max 2D per cell type; blue = pairing helps (2D >= 1D), red =
    pairing hurts. Blue points are labeled, red ones only below
    `decline_threshold`. Draw it after the figure's other panels, as label
    placement depends on the final layout."""
    s1d, s2d = df["Max 1D"].to_numpy(), df["Max 2D"].to_numpy()
    lim = (min(s1d.min(), s2d.min()) * 0.995, max(s1d.max(), s2d.max()) * 1.005)
    # Final bounds before adjust_text, which keeps labels inside the current axes
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.plot(lim, lim, ls="--", color=style.COLORS["reference_line"], zorder=0)
    improved = df["2D/1D"] >= 1.0
    colors = improved_colors(improved)
    ax.scatter(
        s1d,
        s2d,
        c=colors,
        s=style.POINT_SIZE_FOREGROUND,
        zorder=3,
        edgecolors="white",
        linewidths=style.LINE_WIDTH_THIN,
    )
    labeled = improved | (df["2D/1D"] < decline_threshold)
    texts = [
        ax.text(x, y, name, fontsize=style.FONT_SIZE_ANNOT, color=c, alpha=0.9)
        for x, y, name, c, show in zip(
            s1d, s2d, df["Cell Type"], colors, labeled, strict=True
        )
        if show
    ]
    ax.figure.draw_without_rendering()  # settle the layout adjust_text measures in
    adjust_text(
        texts,
        x=s1d,
        y=s2d,
        arrowprops=dict(
            arrowstyle="-",
            lw=style.LINE_WIDTH_THIN,
            color=style.COLORS["reference_line"],
        ),
        expand=LABEL_EXPAND,
        ax=ax,
    )
    ax.set_xlabel(f"Max single-target {metric}")
    ax.set_ylabel(f"Max target-pair {metric}")
    handles = [
        Line2D([], [], color=style.COLORS[key], marker="o", ls="", label=label)
        for key, label in (("improved", "Pairing helps"), ("declined", "Pairing hurts"))
    ]
    ax.legend(handles=handles, loc="lower right")


def gain_bars(ax: Axes, df: pd.DataFrame, metric: str = "Selectivity") -> None:
    """log2(2D/1D) per cell type, annotated with the raw ratio; positive means
    pairing helps. The log scale resolves small gains."""
    df = df.sort_values("log2(2D/1D)").reset_index(drop=True)
    gains = df["log2(2D/1D)"]
    bars = ax.bar(
        df["Cell Type"],
        gains,
        color=improved_colors(gains >= 0),
        edgecolor="white",
        linewidth=style.LINE_WIDTH_THIN,
    )
    ax.axhline(0, color="black", ls="--", alpha=0.5)
    pad = max(abs(gains.min()), abs(gains.max())) * GAIN_YLIM_PAD
    ax.set_ylim(
        min(gains.min() - pad, GAIN_YLIM_MIN[0]),
        max(gains.max() + pad, GAIN_YLIM_MIN[1]),
    )
    offset = 0.003 * np.ptp(ax.get_ylim())
    for bar, gain, ratio in zip(bars, gains, df["2D/1D"], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            gain + (offset if gain >= 0 else -offset),
            f"{ratio:.3f}×",
            ha="center",
            va="bottom" if gain >= 0 else "top",
            fontsize=style.FONT_SIZE_ANNOT,
            rotation=90,
        )
    ax.set_ylabel(f"log$_2$(2D / 1D {metric})")
    ax.tick_params(axis="x", rotation=BAR_LABEL_ROTATION)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", visible=False)


def spread_labels(ax: Axes, texts: list, line_spacing: float = 1.2) -> None:
    """Move `texts` (one column of labels at their data y) apart vertically so
    none overlap, keeping their order and staying within the y limits. Call
    once the layout is final (`fig.draw_without_rendering()`)."""
    if not texts:
        return
    lo, hi = ax.get_ylim()
    font_px = texts[0].get_fontsize() * line_spacing / 72 * ax.figure.dpi
    gap = (hi - lo) * font_px / ax.get_window_extent().height
    texts = sorted(texts, key=lambda t: t.get_position()[1], reverse=True)
    y = np.array([t.get_position()[1] for t in texts])
    y[0] = min(y[0], hi - gap / 2)
    for k in range(1, len(y)):  # push down past the label above
        y[k] = min(y[k], y[k - 1] - gap)
    y[-1] = max(y[-1], lo + gap / 2)
    for k in range(len(y) - 2, -1, -1):  # then up past the label below
        y[k] = max(y[k], y[k + 1] + gap)
    for text, new_y in zip(texts, y, strict=True):
        text.set_y(new_y)
