"""Figure 4: High, asymmetric valency boosts multispecific selectivity beyond
single-receptor targeting."""

from . import common, jaccard, top_hits

LAYOUT = [["jaccard_valency", "top_hits_highval"]]
WIDTH_RATIOS = [1.4, 1]
HEIGHT = 3.2  # in
# The valency boxes fill the panel, so its legend goes below the x label
LEGEND_BELOW = dict(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def makeFigure():
    fig, axd = common.panel_figure(LAYOUT, HEIGHT, width_ratios=WIDTH_RATIOS)
    jaccard.jaccard_box(
        axd["jaccard_valency"],
        jaccard.compute_jaccard(**jaccard.SCENARIOS["valency"]),
        **LEGEND_BELOW,
    )
    # TODO: the manuscript caption calls panel b "mixed tetravalent", but
    # HIGHVAL_SCAN is the fixed tetravalent scan (as in the qmd)
    top_hits.top_hits_scatter(
        axd["top_hits_highval"], top_hits.top_hits_df(top_hits.HIGHVAL_SCAN)
    )
    common.label_panels(fig, axd)
    return fig
