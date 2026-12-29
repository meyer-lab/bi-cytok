"""Exploratory optimization analysis for EMD and KL divergence algorithms.

Investigates three potential improvements for a fairer comparison against the
binding-model selectivity metric:
1. Increasing `EMD_MAX_ITER` in POT's Network Simplex solver (`ot.solve`,
   `reg=None`): warning rate, accuracy gain vs. `max_iter=1_000_000`, and
   runtime overhead across sample sizes.
2. Parallelizing EMD in POT (`0.9.7+`): confirms that `numThreads` /
   `processes` are deprecated in exact Network Simplex (`ot.lp.emd` / `emd2`),
   and benchmarks POT's `ot.batch.solve_batch` (unregularized proximal point
   and regularized log-Sinkhorn on JAX GPU) against exact Network Simplex
   parallelized externally across CPU cores.
3. Increasing `KDE_GRID_SIZE` for 2D KL divergence: evaluates whether finer
   meshes resolve the high-sample-size (`n=5000`) U-shaped CV instability and
   quantifies the runtime-vs-mesh-size scaling across sample sizes.

All distance-metric benchmarks use strictly balanced target/off-target sizes
(`n_targ == n_off == n // 2`) on abundant cell types (`N >= 2500`).

Figures:
- `emd_max_iter`: warning rate, relative error vs. converged EMD, and solve
  time across `max_iter` values and sample sizes.
- `kl_mesh_stability`: KL bootstrap CV, relative bias, and Spearman rank
  correlation across sample sizes for `KDE_GRID_SIZE` from 10 to 100.
- `kl_mesh_runtime`: mean KL computation time vs. `KDE_GRID_SIZE` (log-log)
  across sample sizes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.neighbors import KernelDensity

from ....distance_metric_funcs import (
    BW_METHOD,
    ENTROPY_EPS,
    KDE_A_TOL,
    KDE_GRID_MARGIN,
    KDE_R_TOL,
)
from ....imports import importCITE, match_receptor_abundances
from ... import common, style

CELL_CATEGORIZATION = "CellType2"
N_CELL_TYPES = 5
N_PAIRS_PER_CELL_TYPE = 10
MIN_AVAIL_CELLS = 2500  # guarantees strict 50/50 balance up to n=5000
MIN_AVG_COUNT = 5.0
OFF_TARG_RATIO_THRESHOLD = 1.0
EXPR_MATCH = "non-zero mean"
EXPR_MATCH_TARGET = 1000.0
N_WORKERS = 20
SEED = 0

EMD_SAMPLE_SIZES = (500, 1000, 5000)
EMD_RESAMPLES = 5
EMD_MAX_ITERS = (10_000, 50_000, 100_000, 500_000, 1_000_000)

KL_SAMPLE_SIZES = (50, 100, 500, 1000, 5000)
KL_RESAMPLES = 15
KL_GRID_SIZES = (10, 20, 30, 50, 75, 100)


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _select_abundant_cts_and_pairs(
    cite: pd.DataFrame,
    cell_types: pd.Series,
    n_cell_types: int = N_CELL_TYPES,
    n_pairs: int = N_PAIRS_PER_CELL_TYPE,
    min_avail: int = MIN_AVAIL_CELLS,
    seed: int = SEED,
) -> dict[str, list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    mean_expr = cite.mean(axis=0)
    eligible = sorted(mean_expr[mean_expr >= MIN_AVG_COUNT].index.tolist())

    ct_counts = cell_types.value_counts()
    abundant_cts = sorted(ct_counts[ct_counts >= min_avail].index.tolist())
    chosen_cts = sorted(
        rng.choice(abundant_cts, size=min(n_cell_types, len(abundant_cts)), replace=False).tolist()
    )

    sub = cite[eligible]
    ct_pairs: dict[str, list[tuple[str, str]]] = {}
    for ct in chosen_cts:
        is_targ = (cell_types == ct).to_numpy()
        mt = sub.iloc[is_targ].mean(axis=0)
        mo = sub.iloc[~is_targ].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(mt > 0, mo / mt, np.inf)
        valid = [r for r, rat in zip(eligible, ratio, strict=True) if rat < OFF_TARG_RATIO_THRESHOLD]
        all_pairs = list(combinations(valid, 2))
        idx = rng.choice(len(all_pairs), size=min(n_pairs, len(all_pairs)), replace=False)
        ct_pairs[ct] = [all_pairs[int(i)] for i in sorted(idx)]
    return ct_pairs


def _emd_max_iter_worker(
    ct: str,
    pair: str,
    sample_size: int,
    samples_2d: np.ndarray,
    max_iters: tuple[int, ...],
) -> list[dict]:
    """Solve exact EMD across `max_iters` for all resamples of one pair."""
    n_half = samples_2d.shape[1] // 2
    rows: list[dict] = []
    for r_idx in range(samples_2d.shape[0]):
        arr = samples_2d[r_idx]
        norm = arr / np.mean(arr, axis=0)
        d1, d2 = norm[:n_half], norm[n_half:]
        M = ot.dist(d1, d2, metric="euclidean")
        for mi in max_iters:
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                res = ot.solve(M, reg=None, max_iter=mi)
                hit_max = any("numItermax" in str(w.message) for w in caught)
            dt = time.perf_counter() - t0
            rows.append(
                {
                    "cell_type": ct,
                    "pair": pair,
                    "sample_size": sample_size,
                    "resample": r_idx,
                    "max_iter": mi,
                    "emd": float(res.value_linear),
                    "hit_max_iter": hit_max,
                    "solve_time_s": dt,
                }
            )
    return rows


def _kl_grid_worker(
    ct: str,
    pair: str,
    sample_size: int,
    samples_2d: np.ndarray,
    grid_sizes: tuple[int, ...],
) -> list[dict]:
    """Evaluate 2D KL divergence across `grid_sizes` for all resamples of one pair."""
    n_half = samples_2d.shape[1] // 2
    rows: list[dict] = []
    for r_idx in range(samples_2d.shape[0]):
        arr = samples_2d[r_idx]
        norm = arr / np.mean(arr, axis=0)
        d1, d2 = norm[:n_half], norm[n_half:]

        t_fit0 = time.perf_counter()
        kde1 = KernelDensity(atol=KDE_A_TOL, rtol=KDE_R_TOL, bandwidth=BW_METHOD).fit(d1)
        kde2 = KernelDensity(atol=KDE_A_TOL, rtol=KDE_R_TOL, bandwidth=BW_METHOD).fit(d2)
        min_abun = np.minimum(d1.min(axis=0), d2.min(axis=0)) - KDE_GRID_MARGIN
        max_abun = np.maximum(d1.max(axis=0), d2.max(axis=0)) + KDE_GRID_MARGIN
        fit_time = time.perf_counter() - t_fit0

        for g in grid_sizes:
            t_sc0 = time.perf_counter()
            grids = np.meshgrid(
                np.linspace(min_abun[0], max_abun[0], g),
                np.linspace(min_abun[1], max_abun[1], g),
            )
            pts = np.stack([grid.ravel() for grid in grids], axis=-1)
            p1 = np.exp(kde1.score_samples(pts))
            p2 = np.exp(kde2.score_samples(pts))
            kl1 = stats.entropy(p2 + ENTROPY_EPS, p1 + ENTROPY_EPS, base=2)
            kl2 = stats.entropy(p1 + ENTROPY_EPS, p2 + ENTROPY_EPS, base=2)
            kl_val = float((kl1 + kl2) / 2.0)
            score_time = time.perf_counter() - t_sc0
            rows.append(
                {
                    "cell_type": ct,
                    "pair": pair,
                    "sample_size": sample_size,
                    "resample": r_idx,
                    "grid_size": g,
                    "n_grid_pts": g * g,
                    "KL_div": kl_val,
                    "fit_time_s": fit_time,
                    "score_time_s": score_time,
                    "total_time_s": fit_time + score_time,
                }
            )
    return rows


@common.cache
def run_emd_max_iter_benchmark(
    sample_sizes: tuple[int, ...] = EMD_SAMPLE_SIZES,
    max_iters: tuple[int, ...] = EMD_MAX_ITERS,
    n_cell_types: int = N_CELL_TYPES,
    n_pairs: int = N_PAIRS_PER_CELL_TYPE,
    resamples: int = EMD_RESAMPLES,
    n_workers: int = N_WORKERS,
    seed: int = SEED,
) -> pd.DataFrame:
    cite, cell_types = importCITE(CELL_CATEGORIZATION)
    ct_pairs = _select_abundant_cts_and_pairs(
        cite, cell_types, n_cell_types=n_cell_types, n_pairs=n_pairs, seed=seed
    )
    used = sorted({r for pairs in ct_pairs.values() for p in pairs for r in p})
    mat = match_receptor_abundances(
        cite[used].to_numpy(dtype=float), EXPR_MATCH, EXPR_MATCH_TARGET
    )
    rec_to_col = {r: i for i, r in enumerate(used)}
    rng = np.random.default_rng(seed + 10)

    tasks = []
    for ct, pairs in ct_pairs.items():
        is_targ = (cell_types == ct).to_numpy()
        t_all = np.flatnonzero(is_targ)
        o_all = np.flatnonzero(~is_targ)
        for n in sample_sizes:
            n_half = n // 2
            boot_idx = np.stack(
                [
                    np.concatenate(
                        [
                            rng.choice(t_all, size=n_half, replace=True),
                            rng.choice(o_all, size=n_half, replace=True),
                        ]
                    )
                    for _ in range(resamples)
                ],
                axis=0,
            )
            for r1, r2 in pairs:
                samples_2d = mat[boot_idx][:, :, [rec_to_col[r1], rec_to_col[r2]]]
                tasks.append((ct, f"{r1} + {r2}", n, samples_2d, max_iters))

    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, initializer=_init_worker
    ) as pool:
        futs = [pool.submit(_emd_max_iter_worker, *t) for t in tasks]
        for f in futs:
            rows.extend(f.result())
    return pd.DataFrame(rows)


@common.cache
def run_kl_mesh_benchmark(
    sample_sizes: tuple[int, ...] = KL_SAMPLE_SIZES,
    grid_sizes: tuple[int, ...] = KL_GRID_SIZES,
    n_cell_types: int = N_CELL_TYPES,
    n_pairs: int = N_PAIRS_PER_CELL_TYPE,
    resamples: int = KL_RESAMPLES,
    n_workers: int = N_WORKERS,
    seed: int = SEED,
) -> pd.DataFrame:
    cite, cell_types = importCITE(CELL_CATEGORIZATION)
    ct_pairs = _select_abundant_cts_and_pairs(
        cite, cell_types, n_cell_types=n_cell_types, n_pairs=n_pairs, seed=seed
    )
    used = sorted({r for pairs in ct_pairs.values() for p in pairs for r in p})
    mat = match_receptor_abundances(
        cite[used].to_numpy(dtype=float), EXPR_MATCH, EXPR_MATCH_TARGET
    )
    rec_to_col = {r: i for i, r in enumerate(used)}
    rng = np.random.default_rng(seed + 20)

    tasks = []
    for ct, pairs in ct_pairs.items():
        is_targ = (cell_types == ct).to_numpy()
        t_all = np.flatnonzero(is_targ)
        o_all = np.flatnonzero(~is_targ)
        for n in sample_sizes:
            n_half = n // 2
            boot_idx = np.stack(
                [
                    np.concatenate(
                        [
                            rng.choice(t_all, size=n_half, replace=True),
                            rng.choice(o_all, size=n_half, replace=True),
                        ]
                    )
                    for _ in range(resamples)
                ],
                axis=0,
            )
            for r1, r2 in pairs:
                samples_2d = mat[boot_idx][:, :, [rec_to_col[r1], rec_to_col[r2]]]
                tasks.append((ct, f"{r1} + {r2}", n, samples_2d, grid_sizes))

    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, initializer=_init_worker
    ) as pool:
        futs = [pool.submit(_kl_grid_worker, *t) for t in tasks]
        for f in futs:
            rows.extend(f.result())
    return pd.DataFrame(rows)


def _solve_exact_one(M: np.ndarray) -> float:
    return float(ot.solve(M, reg=None, max_iter=500_000).value_linear)


@common.cache
def run_pot_parallel_benchmark(seed: int = SEED) -> pd.DataFrame:
    """Compare exact Network Simplex (1-core, 16-core pool, n_threads=8) vs.
    POT's `ot.batch.solve_batch` (proximal unregularized & log-Sinkhorn) on JAX GPU."""
    import jax
    import jax.numpy as jnp
    import ot.batch

    jax.config.update("jax_enable_x64", True)

    cite, cell_types = importCITE(CELL_CATEGORIZATION)
    ct_pairs = _select_abundant_cts_and_pairs(
        cite, cell_types, n_cell_types=1, n_pairs=16, seed=seed
    )
    ct, pairs = next(iter(ct_pairs.items()))
    used = sorted({r for p in pairs for r in p})
    mat = match_receptor_abundances(
        cite[used].to_numpy(dtype=float), EXPR_MATCH, EXPR_MATCH_TARGET
    )
    rec_to_col = {r: i for i, r in enumerate(used)}
    is_targ = (cell_types == ct).to_numpy()
    t_all = np.flatnonzero(is_targ)
    o_all = np.flatnonzero(~is_targ)
    rng = np.random.default_rng(seed + 30)

    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=16, mp_context=ctx, initializer=_init_worker
    ) as pool:
        for n, batch_size in ((100, 16), (500, 16), (1000, 16), (5000, 4)):
            n_half = n // 2
            t_idx = rng.choice(t_all, size=n_half, replace=True)
            o_idx = rng.choice(o_all, size=n_half, replace=True)
            idx = np.concatenate([t_idx, o_idx])
            M_list = []
            for r1, r2 in pairs[:batch_size]:
                arr = mat[idx][:, [rec_to_col[r1], rec_to_col[r2]]]
                norm = arr / np.mean(arr, axis=0)
                M_list.append(ot.dist(norm[:n_half], norm[n_half:], metric="euclidean"))
            M_batch = np.stack(M_list, axis=0)

            # 1. Exact Network Simplex (1 core)
            t0 = time.perf_counter()
            exact_vals = np.array([_solve_exact_one(m) for m in M_list])
            t_1c = (time.perf_counter() - t0) / batch_size
            rows.append(
                {
                    "sample_size": n,
                    "batch_size": batch_size,
                    "method": "Exact Network Simplex (1 CPU)",
                    "time_per_prob_s": t_1c,
                    "mean_rel_err": 0.0,
                    "max_rel_err": 0.0,
                }
            )

            # 2. Exact Network Simplex with n_threads=8 (verify deprecation/no-op)
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                nt_vals = np.array(
                    [
                        float(ot.solve(m, reg=None, n_threads=8, max_iter=500_000).value_linear)
                        for m in M_list
                    ]
                )
                n_dep = sum(1 for w in caught if "deprecated" in str(w.message).lower())
            t_nt = (time.perf_counter() - t0) / batch_size
            err_nt = np.abs(nt_vals - exact_vals) / exact_vals
            rows.append(
                {
                    "sample_size": n,
                    "batch_size": batch_size,
                    "method": f"Exact ot.solve(n_threads=8) [dep_warn={n_dep > 0}]",
                    "time_per_prob_s": t_nt,
                    "mean_rel_err": float(err_nt.mean()),
                    "max_rel_err": float(err_nt.max()),
                }
            )

            # 3. Exact Network Simplex across 16 CPU workers
            t0 = time.perf_counter()
            par_vals = np.array(list(pool.map(_solve_exact_one, M_list)))
            t_par = (time.perf_counter() - t0) / batch_size
            err_par = np.abs(par_vals - exact_vals) / exact_vals
            rows.append(
                {
                    "sample_size": n,
                    "batch_size": batch_size,
                    "method": "Exact Network Simplex (16 CPU pool)",
                    "time_per_prob_s": t_par,
                    "mean_rel_err": float(err_par.mean()),
                    "max_rel_err": float(err_par.max()),
                }
            )

            # 4. ot.batch.solve_batch proximal (unregularized) & log_sinkhorn on JAX GPU
            M_jax = jnp.array(M_batch, dtype=jnp.float64)
            gpu_configs = [
                ("ot.batch proximal (reg=None, inner_reg=1e-3, 200it)", dict(reg=None, method="proximal", inner_reg=1e-3, max_iter=200)),
                ("ot.batch proximal (reg=None, inner_reg=0.1, 500it)", dict(reg=None, method="proximal", inner_reg=0.1, max_iter=500)),
                ("ot.batch log_sinkhorn (reg=0.05, 500it)", dict(reg=0.05, method="log_sinkhorn", max_iter=500)),
            ]
            for label, kwargs in gpu_configs:
                try:
                    _ = ot.batch.solve_batch(M_jax, **kwargs).value_linear.block_until_ready()
                    t0 = time.perf_counter()
                    res = ot.batch.solve_batch(M_jax, **kwargs)
                    vals = np.array(res.value_linear.block_until_ready())
                    t_gpu = (time.perf_counter() - t0) / batch_size
                    err = np.abs(vals - exact_vals) / exact_vals
                    rows.append(
                        {
                            "sample_size": n,
                            "batch_size": batch_size,
                            "method": label,
                            "time_per_prob_s": t_gpu,
                            "mean_rel_err": float(err.mean()),
                            "max_rel_err": float(err.max()),
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "sample_size": n,
                            "batch_size": batch_size,
                            "method": f"{label} [FAILED: {type(exc).__name__}]",
                            "time_per_prob_s": np.nan,
                            "mean_rel_err": np.nan,
                            "max_rel_err": np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def summarize_kl_mesh(kl_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_max = int(kl_df["sample_size"].max())
    pair_rows = []
    for (g, ct, pair, n), sub in kl_df.groupby(
        ["grid_size", "cell_type", "pair", "sample_size"]
    ):
        vals = sub["KL_div"].dropna()
        med = float(vals.median()) if len(vals) else np.nan
        mean = float(vals.mean()) if len(vals) else np.nan
        std = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        pair_rows.append(
            {
                "grid_size": int(g),
                "cell_type": ct,
                "pair": pair,
                "sample_size": int(n),
                "median": med,
                "cv": std / mean if mean and np.isfinite(mean) else np.nan,
            }
        )
    ps = pd.DataFrame(pair_rows)
    ref = ps[ps["sample_size"] == n_max][
        ["grid_size", "cell_type", "pair", "median"]
    ].rename(columns={"median": "ref_median"})
    ps = ps.merge(ref, on=["grid_size", "cell_type", "pair"], how="left")
    ps["rel_bias"] = ps["median"] / ps["ref_median"]

    ref_idx = ref.set_index(["grid_size", "cell_type", "pair"])
    rank_rows = []
    for (g, ct, n, _r_idx), sub in kl_df.groupby(
        ["grid_size", "cell_type", "sample_size", "resample"]
    ):
        ct_ref = ref_idx.loc[(g, ct)]
        merged = sub.set_index("pair").join(ct_ref, how="inner").dropna(subset=["KL_div", "ref_median"])
        rho = (
            float(spearmanr(merged["KL_div"], merged["ref_median"]).statistic)
            if len(merged) >= 3 and merged["KL_div"].nunique() > 1
            else np.nan
        )
        rank_rows.append(
            {"grid_size": int(g), "cell_type": ct, "sample_size": int(n), "spearman": rho}
        )
    return ps, pd.DataFrame(rank_rows)


def plot_emd_max_iter(emd_df: pd.DataFrame) -> plt.Figure:
    ref = emd_df[emd_df["max_iter"] == emd_df["max_iter"].max()][
        ["cell_type", "pair", "sample_size", "resample", "emd"]
    ].rename(columns={"emd": "emd_ref"})
    m = emd_df.merge(ref, on=["cell_type", "pair", "sample_size", "resample"])
    m["rel_err"] = (m["emd"] - m["emd_ref"]).abs() / m["emd_ref"]

    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, 2.2), layout="constrained"
    )
    colors = style.categorical_colors(len(EMD_SAMPLE_SIZES))
    for color, n in zip(colors, EMD_SAMPLE_SIZES, strict=True):
        sub = m[m["sample_size"] == n].groupby("max_iter")
        xs = sub["hit_max_iter"].mean().index.to_numpy()
        axes[0].plot(xs, 100 * sub["hit_max_iter"].mean().to_numpy(), marker="o", color=color, label=f"n={n}")
        axes[1].plot(xs, 100 * sub["rel_err"].mean().to_numpy(), marker="o", color=color, label=f"n={n}")
        axes[2].plot(xs, sub["solve_time_s"].mean().to_numpy(), marker="o", color=color, label=f"n={n}")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("EMD max_iter")
    axes[0].set_ylabel("numItermax Warning (%)")
    axes[0].set_title("Convergence Warnings")
    axes[1].set_ylabel("Mean Rel. Error vs 1M (%)")
    axes[1].set_title("Truncation Error")
    axes[2].set_ylabel("Mean Solve Time (s)")
    axes[2].set_yscale("log")
    axes[2].set_title("Runtime")
    axes[0].legend(title="Sample Size")
    return fig


def plot_kl_mesh_stability(ps: pd.DataFrame, rank_df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, 2.3), layout="constrained"
    )
    colors = plt.colormaps.get_cmap("viridis")(np.linspace(0.1, 0.9, len(KL_GRID_SIZES)))
    for color, g in zip(colors, KL_GRID_SIZES, strict=True):
        sub_p = ps[ps["grid_size"] == g].groupby("sample_size")
        sub_r = rank_df[rank_df["grid_size"] == g].groupby("sample_size")
        xs = sub_p["cv"].median().index.to_numpy()
        axes[0].plot(xs, sub_p["cv"].median().to_numpy(), marker="o", color=color, label=f"G={g}")
        axes[1].plot(xs, sub_p["rel_bias"].median().to_numpy(), marker="o", color=color, label=f"G={g}")
        axes[2].plot(xs, sub_r["spearman"].median().to_numpy(), marker="o", color=color, label=f"G={g}")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Sample Size")
    axes[0].set_ylabel("Median Bootstrap CV")
    axes[0].set_title("KL Variability")
    axes[1].axhline(1.0, ls="--", color=style.COLORS["reference_line"])
    axes[1].set_ylabel("Median(n) / Median(5000)")
    axes[1].set_title("KL Relative Bias")
    axes[2].set_ylabel("Median Spearman r")
    axes[2].set_ylim(0.5, 1.02)
    axes[2].set_title("KL Rank Stability")
    axes[2].legend(title="Grid Size (G×G)", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return fig


def plot_kl_mesh_runtime(kl_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.8, 2.3), layout="constrained")
    colors = style.categorical_colors(len(KL_SAMPLE_SIZES))
    for color, n in zip(colors, KL_SAMPLE_SIZES, strict=True):
        sub = kl_df[kl_df["sample_size"] == n].groupby("grid_size")["total_time_s"].mean()
        ax.plot(sub.index, sub.values, marker="o", color=color, label=f"n={n}")
    # O(G^2) reference slope anchored at G=30, n=5000
    g_ref = np.array([20.0, 100.0])
    t_anchor = float(
        kl_df[(kl_df["sample_size"] == 5000) & (kl_df["grid_size"] == 30)]["total_time_s"].mean()
    )
    ax.plot(
        g_ref,
        t_anchor * (g_ref / 30.0) ** 2,
        ls="--",
        color="black",
        alpha=0.6,
        label=r"$\propto G^2$ ref",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("KL Grid Size G (G×G mesh)")
    ax.set_ylabel("Mean KL Time per Eval (s)")
    ax.legend(title="Sample Size", loc="upper left", bbox_to_anchor=(1.02, 1.0))
    return fig


def makeFigure():
    emd_df = run_emd_max_iter_benchmark()
    par_df = run_pot_parallel_benchmark()
    kl_df = run_kl_mesh_benchmark()
    ps, rank_df = summarize_kl_mesh(kl_df)

    # Print comprehensive tables
    ref = emd_df[emd_df["max_iter"] == emd_df["max_iter"].max()][
        ["cell_type", "pair", "sample_size", "resample", "emd"]
    ].rename(columns={"emd": "emd_ref"})
    m = emd_df.merge(ref, on=["cell_type", "pair", "sample_size", "resample"])
    m["rel_err"] = (m["emd"] - m["emd_ref"]).abs() / m["emd_ref"]
    print("\n=== 1. EMD MAX_ITER BENCHMARK ===")
    emd_sum = (
        m.groupby(["sample_size", "max_iter"])
        .agg(
            warn_pct=("hit_max_iter", lambda s: 100.0 * s.mean()),
            mean_rel_err_pct=("rel_err", lambda s: 100.0 * s.mean()),
            p95_rel_err_pct=("rel_err", lambda s: 100.0 * s.quantile(0.95)),
            max_rel_err_pct=("rel_err", lambda s: 100.0 * s.max()),
            mean_time_s=("solve_time_s", "mean"),
        )
        .round(4)
    )
    print(emd_sum.to_string())

    print("\n=== 2. POT PARALLELIZATION BENCHMARK ===")
    print(par_df.round(5).to_string(index=False))

    print("\n=== 3. KL MESH SIZE STABILITY (MEDIAN CV / BIAS / SPEARMAN) ===")
    cv_piv = ps.pivot_table(index="sample_size", columns="grid_size", values="cv", aggfunc="median")
    bias_piv = ps.pivot_table(index="sample_size", columns="grid_size", values="rel_bias", aggfunc="median")
    rho_piv = rank_df.pivot_table(index="sample_size", columns="grid_size", values="spearman", aggfunc="median")
    time_piv = kl_df.pivot_table(index="sample_size", columns="grid_size", values="total_time_s", aggfunc="mean")
    print("Median CV:\n", cv_piv.round(4).to_string())
    print("\nMedian Rel Bias (n/5000):\n", bias_piv.round(4).to_string())
    print("\nMedian Spearman r:\n", rho_piv.round(4).to_string())
    print("\nMean KL Runtime (s):\n", time_piv.round(5).to_string())

    return {
        "emd_max_iter": plot_emd_max_iter(emd_df),
        "kl_mesh_stability": plot_kl_mesh_stability(ps, rank_df),
        "kl_mesh_runtime": plot_kl_mesh_runtime(kl_df),
    }
