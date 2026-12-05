"""Plots shared by the EMD/KL divergence analyses."""

from matplotlib.axes import Axes


def bar_chart(ax: Axes, labels, values, ylabel: str, color: str) -> None:
    """Vertical bars with rotated category labels."""
    ax.bar(labels, values, color=color)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.grid(axis="x", visible=False)
