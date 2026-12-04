"""Figure 3: Despite frequent synergy, optimal binding selectivity is almost
always derived from the most differential receptor.

Identifies synergistic bispecific targeting in the low valency (fixed bivalent)
selectivity scan, where a pair (A, B) is synergistic when its metric exceeds the
monospecific metric of either receptor alone, and compares the maximum selectivity
achievable from a single target receptor (1D) and from a receptor pair (2D).

Panels:
- `synergy_scatter` (a): Monospecific versus bispecific selectivity across all target
  cell types; every pair is positioned at (the larger of its two monospecific
  selectivities, the bispecific pair selectivity), colored by synergy gain:
  synergistic pairs lie above the y = x diagonal and redden with gain, the rest
  (on or below the diagonal) are a flat gray.
- `top_hits_lowval` (b): Low valency (fixed bivalent): maximum achievable selectivity
  from a single target receptor (1D) versus the best receptor pair (2D), per target
  cell type; points on the dashed diagonal gain nothing from pairing (blue = pairing
  helps, 2D >= 1D; red = 2D < 1D).
"""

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
