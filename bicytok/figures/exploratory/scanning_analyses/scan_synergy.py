"""Receptor synergy in the default selectivity scan: a pair (A, B) is
synergistic when metric(A, B) > max(metric(A, A), metric(B, B)), and a receptor
is synergistic for a target cell type when it is in >= 1 synergistic pair.

Prints, per target cell type, the synergistic / non-synergistic receptor
counts, then the top pairs by synergy gain. Figure: the fraction of receptors
that are synergistic at each gain cutoff (>= 1 pair with gain >= cutoff), mean
+/- 1 SD over target cell types. The max-1D vs 2D scatter is Figure 3a
(figure3.py) and the V-shape slopegraphs are figureS_synergy_vshape.py."""

import matplotlib.pyplot as plt
import numpy as np

from ... import style, synergy

N_GAIN_CUTOFFS = 50
N_TOP_PAIRS = 15
SD_BAND_ALPHA = 0.2


def makeFigure():
    pairs, monos = synergy.synergy_pairs()
    syn = pairs[pairs["synergistic"]]
    print_summary(pairs, monos)

    cutoffs = np.linspace(0, syn["synergy_gain"].max(), N_GAIN_CUTOFFS)
    freq = synergy_frequency(syn, monos, cutoffs)
    mean, sd = freq.mean(axis=0), freq.std(axis=0)

    fig, ax = plt.subplots(figsize=style.FIGSIZE["single_panel"], layout="constrained")
    ax.plot(
        cutoffs,
        mean,
        color=style.COLORS["aggregate"],
        linewidth=style.LINE_WIDTH_AGGREGATE,
        label="Mean across cell types",
    )
    ax.fill_between(
        cutoffs,
        np.clip(mean - sd, 0, 1),
        np.clip(mean + sd, 0, 1),
        color=style.COLORS["aggregate"],
        alpha=SD_BAND_ALPHA,
        linewidth=0,
        label="±1 SD",
    )
    ax.set_xlim(cutoffs[0], cutoffs[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Synergy gain cutoff ({synergy.COLUMN.lower()})")
    ax.set_ylabel("Fraction of\nsynergistic receptors")
    ax.legend()
    return {"synergy_frequency": fig}


def synergy_frequency(syn, monos, cutoffs) -> np.ndarray:
    """Per target cell type (rows), the fraction of its valid receptors in >= 1
    synergistic pair with gain >= each cutoff (columns)."""
    rows = []
    for ct, mono in monos.items():
        sub = syn[syn["cell_type"] == ct]
        above = [sub[sub["synergy_gain"] >= c] for c in cutoffs]
        rows.append([len((set(a["rec1"]) | set(a["rec2"])) & set(mono)) for a in above])
        rows[-1] = np.array(rows[-1]) / len(mono)
    return np.array(rows)


def print_summary(pairs, monos) -> None:
    syn = pairs[pairs["synergistic"]]
    for ct, mono in monos.items():
        sub = syn[syn["cell_type"] == ct]
        n_syn = len((set(sub["rec1"]) | set(sub["rec2"])) & set(mono))
        print(
            f"{ct:25s}  valid: {len(mono):3d}  synergistic: {n_syn:3d}  "
            f"non-synergistic: {len(mono) - n_syn:3d}  pairs: {len(sub)}"
        )
    print(f"\nTotal synergistic pairs across all cell types: {len(syn)}")
    print(f"\nTop {N_TOP_PAIRS} pairs by synergy gain:")
    top = syn.nlargest(N_TOP_PAIRS, "synergy_gain").drop(columns="synergistic")
    print(top.to_string(index=False))
    print(
        f"Total non-synergistic pairs across all cell types: {(~pairs['synergistic']).sum()}"
    )
