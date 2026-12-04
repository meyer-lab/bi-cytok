"""KL divergence and EMD for various Gaussian distributions.

Demonstrates how the two metrics respond to changes in distribution mean and
variance, as context for interpreting empirical results.

Figures:
- `gaussian_examples`: 3x3 grid comparing a reference Gaussian with target
  Gaussians of varied mean and standard deviation, showing both densities, their
  overlapping area, the KL divergence and EMD of samples from each (annotated) and
  (μ, σ) in each title; legend in the first panel only.
"""

import numpy as np
from matplotlib import pyplot as plt
from scipy import stats

from ....distance_metric_funcs import KL_EMD_1D
from ... import style

REF_MEAN = 10.0
REF_SIGMA = 2.0
TARGET_CONFIGS = [  # title, mean, sigma
    ("Same Mean, Same Std.", REF_MEAN, REF_SIGMA),
    ("Same Mean, Larger Std.", REF_MEAN, 3.0),
    ("Same Mean, Even Larger Std.", REF_MEAN, 4.0),
    ("Same Mean, Same Std.", REF_MEAN, REF_SIGMA),
    ("Larger Mean, Same Std.", 15.0, REF_SIGMA),
    ("Even Larger Mean, Same Std.", 20.0, REF_SIGMA),
    ("Larger Mean, Same Std.", 15.0, REF_SIGMA),
    ("Larger Mean, Larger Std.", 15.0, 3.0),
    ("Larger Mean, Even Larger Std.", 15.0, 4.0),
]
N_SAMPLES = 1500
N_GRID = 1000
SEED = 1
OVERLAP_ALPHA = 0.3
DENSITY_YLIM = (0, 0.3)  # headroom for the annotation and legend
FIGSIZE = (style.FIGURE_WIDTH_DOUBLE, 5.2)


def makeFigure():
    rng = np.random.default_rng(SEED)
    fig, axs = plt.subplots(3, 3, figsize=FIGSIZE, layout="constrained")
    targ_mask = np.repeat([True, False], N_SAMPLES)
    for ax, (title, mean, sigma) in zip(axs.flat, TARGET_CONFIGS, strict=True):
        samples = np.concatenate(
            [
                rng.normal(REF_MEAN, REF_SIGMA, N_SAMPLES),
                rng.normal(mean, sigma, N_SAMPLES),
            ]
        ).reshape(-1, 1)
        KL, EMD = KL_EMD_1D(samples, targ_mask, ~targ_mask)

        x = np.linspace(0, 2 * max(REF_MEAN, mean), N_GRID)
        ref_pdf = stats.norm.pdf(x, REF_MEAN, REF_SIGMA)
        target_pdf = stats.norm.pdf(x, mean, sigma)
        ax.plot(x, ref_pdf, color=style.COLORS["off_target"], label="Reference")
        ax.plot(x, target_pdf, color=style.COLORS["target"], label="Target")
        ax.fill_between(
            x,
            np.minimum(ref_pdf, target_pdf),
            color=style.COLORS["neutral"],
            alpha=OVERLAP_ALPHA,
            label="Overlapping Area",
        )
        ax.annotate(
            f"KL: {KL[0]:.4f}\nEMD: {EMD[0]:.4f}",
            xy=(0.05, 0.95),
            xycoords="axes fraction",
            va="top",
            fontsize=style.FONT_SIZE_ANNOT,
            bbox={"boxstyle": "round", "fc": "w", "alpha": style.LEGEND_FRAMEALPHA},
        )
        ax.set_title(f"{title}\n(μ={mean:.1f}, σ={sigma:.1f})")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.set_ylim(DENSITY_YLIM)
    axs.flat[0].legend(loc="upper right")
    return {"gaussian_examples": fig}
