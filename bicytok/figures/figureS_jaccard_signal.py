"""Supplemental figure: agreement (Jaccard index) of top receptor pairs between
selectivity scans with different signal receptors (generic, CD122, CD28)."""

from . import common, jaccard, style

LAYOUT = [["jaccard_signal"]]
HEIGHT = 2.6  # in


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT, width=style.FIGURE_WIDTH_SINGLE)
    jaccard.jaccard_box(
        axd["jaccard_signal"], jaccard.compute_jaccard(**jaccard.SCENARIOS["signal"])
    )
    common.label_panels(fig, axd)
    return fig
