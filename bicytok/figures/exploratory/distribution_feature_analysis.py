"""Distribution feature correlation with selectivity metrics.

Computes features of how receptor abundances differ between target and off-target
cells (location: log2 mean/median/90th percentile fold change; spread: log10 SD and
IQR ratios, CV difference; shape: skewness and kurtosis differences, KS statistic)
and their Spearman correlation with 1D KL divergence, EMD and binding model
selectivity, one point per receptor. The scatter grid is manuscript figure S1
(figureS_distribution_features.py).

Figures: none; prints the analysis summary (cell types, settings, filtered receptor
counts per cell type and feature grouping).
"""

from ..figureS_distribution_features import (
    DOSE,
    MIN_MEAN_ABUNDANCE,
    SAMPLE_SIZE,
    SIG_THRESHOLD,
    SIGNAL_RECEPTOR,
    VALENCY,
    distribution_features,
)


def makeFigure():
    df = distribution_features()
    counts = df.groupby("Cell_Type", sort=False).size()
    print(
        f"Spearman correlation of 9 receptor distribution features with three "
        f"selectivity metrics across {len(counts)} target cell type(s): "
        f"{', '.join(counts.index)}.\n"
        f"Signal receptor {SIGNAL_RECEPTOR}, valency [{VALENCY}, {VALENCY}], dose "
        f"{DOSE}, {SAMPLE_SIZE} sampled cells per cell type.\n"
        f"Filtered receptor counts (mean abundance > {MIN_MEAN_ABUNDANCE} and higher target expression, "
        f"plus whitelisted signal receptor): "
        f"{', '.join(f'{c}: {n}' for c, n in counts.items())}.\n"
        f"Features: location (rows 1-3), spread (rows 4-6), shape (rows 7-9); "
        f"significance threshold p < {SIG_THRESHOLD}."
    )
    return {}
