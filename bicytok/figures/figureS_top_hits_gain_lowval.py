"""Supplemental figure: low valency (fixed bivalent) log2 selectivity gain from
receptor pairing, log2(2D/1D), per target cell type."""

from . import common, top_hits

LAYOUT = [["gain_lowval"]]
HEIGHT = 2.8  # in


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT)
    top_hits.gain_bars(axd["gain_lowval"], top_hits.top_hits_df(top_hits.LOWVAL_SCAN))
    common.label_panels(fig, axd)
    return fig
