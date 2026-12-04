"""Figure 3: Despite frequent synergy, optimal binding selectivity is almost
always derived from the most differential receptor."""

from . import common, synergy, top_hits

LAYOUT = [["synergy_scatter", "top_hits_lowval"]]
HEIGHT = 3.2  # in


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT)
    pairs, _ = synergy.synergy_pairs()
    points = synergy.synergy_scatter(axd["synergy_scatter"], pairs)
    fig.colorbar(
        points,
        ax=axd["synergy_scatter"],
        label="Synergy gain",
    )
    top_hits.top_hits_scatter(
        axd["top_hits_lowval"], top_hits.top_hits_df(top_hits.LOWVAL_SCAN)
    )
    common.label_panels(fig, axd)
    return fig
