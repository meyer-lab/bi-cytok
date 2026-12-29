"""Exploratory multi-pair, multi-cell-type bootstrap stability analysis.

Extends Figure 2's single-pair (Treg; CD27, CD4-1) bootstrap resampling analysis
to a random subset of target cell types and target-enriched receptor pairs,
evaluating the stability of KL divergence, EMD, and binding-model selectivity
across cell sample sizes, while tracking per-metric runtimes and system usage.

CPU distance metrics (KL divergence and EMD) are parallelized across a spawned
multiprocessing pool and overlapped with GPU binding-model optimization on JAX.

Figures:
- `relative_variability`: bootstrap coefficient of variation (CV) across all
  sampled (cell type, receptor pair) combinations vs sample size.
- `relative_bias`: ratio of each pair's bootstrap median at sample size n to
  its bootstrap median at the largest sample size vs sample size.
- `rank_stability`: Spearman rank correlation of receptor-pair rankings within
  each cell type against the largest sample size's reference ranking.
- `cell_type_breakdown`: median bootstrap CV per target cell type across sample
  sizes for each metric.
- `runtime_scaling`: steady-state per-evaluation wall time of distance metrics
  and binding-model optimization vs sample size.
Prints: selected cell types and pairs, stability summary tables, steady-state
and JIT-compilation runtime breakdowns, other-user system usage during the run,
and 6-hour feasibility projections for Aretha.
"""

from __future__ import annotations

import argparse
import getpass
import multiprocessing as mp
import os
import subprocess
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

from ....distance_metric_funcs import KL_EMD_2D
from ....imports import (
    importCITE,
    match_receptor_abundances,
    sample_prototype_signal_receptor,
)
from ... import common, style

# Full exploratory stability analysis configuration (fits <6h on Aretha)
CELL_CATEGORIZATION = "CellType2"
SAMPLE_SIZES = (50, 100, 500, 1000, 5000)
N_CELL_TYPES = 16
N_PAIRS_PER_CELL_TYPE = 120
RESAMPLES = 50
N_EMD_WORKERS = 36
MIN_AVG_COUNT = 5.0
OFF_TARG_RATIO_THRESHOLD = 1.0
EXPR_MATCH = "non-zero mean"
EXPR_MATCH_TARGET = 1000.0
DOSE = 1e-10
VALENCIES = ((1, 1, 1),)
BOOTSTRAP_INIT = (6.0, 7.0, 7.0, -9.0)
SEED = 0
PROTOTYPE_SEED = 42

METRICS = (
    ("KL_div", "KL Divergence", style.COLORS["off_target"]),
    ("EMD", "EMD", style.COLORS["CD8 T"]),
    ("selectivity", "Selectivity", style.COLORS["target"]),
)
SIX_HOURS_S = 6 * 3600


def _init_emd_worker() -> None:
    """Keep each CPU worker single-threaded in BLAS/OpenMP to avoid oversubscription."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _kl_emd_pair_worker(
    samples_2d: np.ndarray,
    n_targ: int,
) -> list[tuple[float, float, float, bool, int]]:
    """Compute 2D KL divergence and EMD for all resamples of one receptor pair.

    Runs in a spawned CPU worker process without importing JAX/CUDA.
    `samples_2d` has shape `(resamples, n_targ + n_off, 2)`.
    Returns list of `(kl_val, emd_val, elapsed_s, ok, n_max_iter_warnings)`.
    """
    n_total = samples_2d.shape[1]
    targ_mask = np.zeros(n_total, dtype=bool)
    targ_mask[:n_targ] = True
    off_mask = ~targ_mask

    results: list[tuple[float, float, float, bool, int]] = []
    for r_idx in range(samples_2d.shape[0]):
        t0 = time.perf_counter()
        n_warn = 0
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                kl_mat, emd_mat = KL_EMD_2D(
                    samples_2d[r_idx], targ_mask, off_mask, calc_1D=False
                )
                n_warn = sum(
                    1 for w in caught if "numItermax" in str(w.message)
                )
            kl_val = float(kl_mat[1, 0])
            emd_val = float(emd_mat[1, 0])
            ok = bool(np.isfinite(kl_val) and np.isfinite(emd_val))
        except Exception:
            kl_val, emd_val, ok = np.nan, np.nan, False
        results.append((kl_val, emd_val, time.perf_counter() - t0, ok, n_warn))
    return results


class SystemMonitor:
    """Background monitor sampling CPU/RAM usage by user and GPU load."""

    def __init__(self, interval_s: float = 10.0):
        self.interval_s = interval_s
        self.self_user = getpass.getuser()
        self.records: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> dict:
        load1, load5, load15 = os.getloadavg()
        self_cpu = 0.0
        self_mem = 0.0
        other_cpu = 0.0
        other_mem = 0.0
        other_users: dict[str, float] = {}

        ps_out = subprocess.run(
            ["ps", "-eo", "user:32=,pcpu=,pmem="],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        for line in ps_out.splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            user, pcpu_s, pmem_s = parts
            try:
                pcpu = float(pcpu_s)
                pmem = float(pmem_s)
            except ValueError:
                continue
            if user == self.self_user:
                self_cpu += pcpu
                self_mem += pmem
            elif user != "root" and not user.startswith("systemd"):
                other_cpu += pcpu
                other_mem += pmem
                if pcpu >= 1.0:
                    other_users[user] = other_users.get(user, 0.0) + pcpu

        gpu_util = np.nan
        gpu_mem_mb = np.nan
        gpu_other_procs = 0
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            vals = [v.strip() for v in smi.stdout.strip().splitlines()[0].split(",")]
            if len(vals) == 2:
                gpu_util = float(vals[0])
                gpu_mem_mb = float(vals[1])

        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if apps.returncode == 0 and apps.stdout.strip():
            pids = [p.strip() for p in apps.stdout.strip().splitlines() if p.strip()]
            if pids:
                pid_owners = subprocess.run(
                    ["ps", "-o", "user:32=", "-p", ",".join(pids)],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.splitlines()
                gpu_other_procs = sum(
                    1 for u in pid_owners if u.strip() and u.strip() != self.self_user
                )

        return {
            "timestamp": time.time(),
            "load_1m": load1,
            "load_5m": load5,
            "load_15m": load15,
            "self_cpu_pct": self_cpu,
            "self_mem_pct": self_mem,
            "other_cpu_pct": other_cpu,
            "other_mem_pct": other_mem,
            "active_other_users": ",".join(
                f"{u}:{c:.0f}%" for u, c in sorted(other_users.items())
            ),
            "gpu_util_pct": gpu_util,
            "gpu_mem_mb": gpu_mem_mb,
            "gpu_other_procs": gpu_other_procs,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            self.records.append(self._sample_once())
            self._stop.wait(self.interval_s)

    def __enter__(self) -> SystemMonitor:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 2.0)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)


def select_cell_types_and_pairs(
    cite: pd.DataFrame,
    cell_types: pd.Series,
    n_cell_types: int = N_CELL_TYPES,
    n_pairs_per_cell_type: int = N_PAIRS_PER_CELL_TYPE,
    min_avg_count: float = MIN_AVG_COUNT,
    off_targ_ratio_threshold: float | None = OFF_TARG_RATIO_THRESHOLD,
    seed: int = SEED,
) -> dict[str, list[tuple[str, str]]]:
    """Randomly sample target cell types and target-enriched receptor pairs."""
    rng = np.random.default_rng(seed)
    mean_expr = cite.mean(axis=0)
    eligible_receptors = sorted(mean_expr[mean_expr >= min_avg_count].index.tolist())

    all_cts = sorted(cell_types.unique().tolist())
    chosen_cts = sorted(
        rng.choice(
            all_cts, size=min(n_cell_types, len(all_cts)), replace=False
        ).tolist()
    )

    ct_pairs: dict[str, list[tuple[str, str]]] = {}
    sub = cite[eligible_receptors]
    for ct in chosen_cts:
        is_targ = (cell_types == ct).to_numpy()
        if off_targ_ratio_threshold is not None:
            mean_targ = sub.iloc[is_targ].mean(axis=0)
            mean_off = sub.iloc[~is_targ].mean(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(mean_targ > 0, mean_off / mean_targ, np.inf)
            valid_recs = [
                r
                for r, rat in zip(eligible_receptors, ratio, strict=True)
                if rat < off_targ_ratio_threshold
            ]
        else:
            valid_recs = list(eligible_receptors)

        all_pairs = list(combinations(valid_recs, 2))
        k = min(n_pairs_per_cell_type, len(all_pairs))
        chosen_idx = rng.choice(len(all_pairs), size=k, replace=False)
        ct_pairs[ct] = [all_pairs[int(i)] for i in sorted(chosen_idx)]

    return ct_pairs


@common.cache
def bootstrap_multi_pair_metrics(
    sample_sizes: tuple[int, ...] = SAMPLE_SIZES,
    n_cell_types: int = N_CELL_TYPES,
    n_pairs_per_cell_type: int = N_PAIRS_PER_CELL_TYPE,
    resamples: int = RESAMPLES,
    n_emd_workers: int = N_EMD_WORKERS,
    min_avg_count: float = MIN_AVG_COUNT,
    off_targ_ratio_threshold: float | None = OFF_TARG_RATIO_THRESHOLD,
    expr_match: str | None = EXPR_MATCH,
    expr_match_target: float = EXPR_MATCH_TARGET,
    dose: float = DOSE,
    valencies: tuple[tuple[int, ...], ...] = VALENCIES,
    init_vals: tuple[float, ...] = BOOTSTRAP_INIT,
    cell_categorization: str = CELL_CATEGORIZATION,
    seed: int = SEED,
    prototype_seed: int = PROTOTYPE_SEED,
) -> pd.DataFrame:
    """Bootstrap KL divergence, EMD, and binding-model selectivity across a
    random subset of target cell types, receptor pairs, and cell sample sizes.

    Matches Figure 2's bootstrap sampling (half target, half off-target with
    replacement, capped at available cells) and scan_runners.py's preprocessing
    (prototype signal receptor and non-zero mean expression matching).

    CPU distance metrics (`KL_EMD_2D`) are dispatched across `n_emd_workers`
    spawned CPU processes and overlapped with GPU `optimize_affs` in the main
    process.
    """
    # Lazy import so spawned CPU workers never import JAX or initialize CUDA
    from ....selectivity_funcs import optimize_affs

    cite, cell_types = importCITE(cell_categorization)
    ct_pairs = select_cell_types_and_pairs(
        cite,
        cell_types,
        n_cell_types=n_cell_types,
        n_pairs_per_cell_type=n_pairs_per_cell_type,
        min_avg_count=min_avg_count,
        off_targ_ratio_threshold=off_targ_ratio_threshold,
        seed=seed,
    )

    used_receptors = sorted(
        {r for pairs in ct_pairs.values() for pair in pairs for r in pair}
    )
    proto = sample_prototype_signal_receptor(len(cite), rand_state=prototype_seed)
    raw_matrix = np.column_stack([proto, cite[used_receptors].to_numpy(dtype=float)])
    matched_matrix = match_receptor_abundances(
        raw_matrix, expr_match, expr_match_target
    )
    rec_to_col = {r: idx + 1 for idx, r in enumerate(used_receptors)}

    val_arr = np.array(valencies, dtype=float)
    init_arr = np.array(init_vals, dtype=float)
    rng = np.random.default_rng(seed + 1)

    compiled_shapes: set[tuple[int, int]] = set()
    rows: list[dict] = []

    total_combos = sum(len(p) for p in ct_pairs.values()) * len(sample_sizes)
    combo_idx = 0
    wall_start = time.perf_counter()

    spawn_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_emd_workers,
        mp_context=spawn_ctx,
        initializer=_init_emd_worker,
    ) as pool:
        for ct, pairs in ct_pairs.items():
            is_targ = (cell_types == ct).to_numpy()
            targ_indices = np.flatnonzero(is_targ)
            off_indices = np.flatnonzero(~is_targ)
            n_avail_targ = len(targ_indices)
            n_avail_off = len(off_indices)

            for sample_size in sample_sizes:
                block_start = time.perf_counter()
                n_targ = min(sample_size // 2, n_avail_targ)
                n_off = min(sample_size - sample_size // 2, n_avail_off)
                shape_key = (n_targ, n_off)

                # Draw one set of bootstrap index resamples per (cell_type, sample_size)
                # so rank stability within each resample is directly measurable.
                boot_idx = np.stack(
                    [
                        np.concatenate(
                            [
                                rng.choice(targ_indices, size=n_targ, replace=True),
                                rng.choice(off_indices, size=n_off, replace=True),
                            ]
                        )
                        for _ in range(resamples)
                    ],
                    axis=0,
                )  # shape: (resamples, n_targ + n_off)

                # Submit all pairs' CPU KL/EMD work first so it overlaps with GPU work.
                # Distance metrics use strictly balanced target/off-target sizes
                # (n_off_dist == n_targ, matching scan_KL_EMD's balance=True / issue #88).
                emd_futures = []
                for rec1, rec2 in pairs:
                    c1, c2 = rec_to_col[rec1], rec_to_col[rec2]
                    samples_2d = matched_matrix[boot_idx[:, : 2 * n_targ]][
                        :, :, [c1, c2]
                    ]
                    emd_futures.append(
                        pool.submit(_kl_emd_pair_worker, samples_2d, n_targ)
                    )

                # Run GPU selectivity optimizations in main process while CPU pool works
                gpu_results: list[
                    list[tuple[float, float, float, float, float, float, bool, bool]]
                ] = []
                sig_samples = matched_matrix[boot_idx, 0]
                for rec1, rec2 in pairs:
                    c1, c2 = rec_to_col[rec1], rec_to_col[rec2]
                    rec1_samples = matched_matrix[boot_idx, c1]
                    rec2_samples = matched_matrix[boot_idx, c2]
                    pair_gpu = []
                    for r_idx in range(resamples):
                        sample_recs = np.column_stack(
                            [
                                sig_samples[r_idx],
                                rec1_samples[r_idx],
                                rec2_samples[r_idx],
                            ]
                        )
                        is_compile = shape_key not in compiled_shapes
                        t0 = time.perf_counter()
                        try:
                            opt_selec, opt_affs, opt_kx = optimize_affs(
                                targRecs=sample_recs[:n_targ],
                                offTargRecs=sample_recs[n_targ:],
                                dose=dose,
                                valencies=val_arr,
                                init_vals=init_arr,
                            )
                            selec_val = float(1.0 / opt_selec)
                            aff1, aff2, aff3 = (float(a) for a in opt_affs)
                            kx_val = float(opt_kx)
                            model_ok = bool(np.isfinite(selec_val))
                        except Exception:
                            selec_val = np.nan
                            aff1 = aff2 = aff3 = kx_val = np.nan
                            model_ok = False
                        model_time = time.perf_counter() - t0
                        if is_compile:
                            compiled_shapes.add(shape_key)
                        pair_gpu.append(
                            (
                                selec_val,
                                aff1,
                                aff2,
                                aff3,
                                kx_val,
                                model_time,
                                is_compile,
                                model_ok,
                            )
                        )
                    gpu_results.append(pair_gpu)

                # Collect overlapped CPU KL/EMD results
                for (rec1, rec2), fut, pair_gpu in zip(
                    pairs, emd_futures, gpu_results, strict=True
                ):
                    combo_idx += 1
                    pair_label = f"{rec1} + {rec2}"
                    pair_dist = fut.result()
                    for r_idx, (dist_res, mod_res) in enumerate(
                        zip(pair_dist, pair_gpu, strict=True)
                    ):
                        kl_val, emd_val, dist_time, dist_ok, n_warn = dist_res
                        (
                            selec_val,
                            aff1,
                            aff2,
                            aff3,
                            kx_val,
                            model_time,
                            is_compile,
                            model_ok,
                        ) = mod_res
                        rows.append(
                            {
                                "cell_type": ct,
                                "n_avail_targ": n_avail_targ,
                                "pair": pair_label,
                                "rec1": rec1,
                                "rec2": rec2,
                                "sample_size": sample_size,
                                "n_targ": n_targ,
                                "n_off": n_off,
                                "resample": r_idx,
                                "KL_div": kl_val,
                                "EMD": emd_val,
                                "selectivity": selec_val,
                                "aff1": aff1,
                                "aff2": aff2,
                                "aff3": aff3,
                                "kx_star": kx_val,
                                "distance_metric_time": dist_time,
                                "model_time": model_time,
                                "is_jit_compile": is_compile,
                                "dist_ok": dist_ok,
                                "model_ok": model_ok,
                                "emd_max_iter_warnings": n_warn,
                            }
                        )

                block_elapsed = time.perf_counter() - block_start
                elapsed = time.perf_counter() - wall_start
                pct = 100.0 * combo_idx / total_combos
                eta_min = (
                    (elapsed / combo_idx) * (total_combos - combo_idx) / 60.0
                    if combo_idx
                    else 0.0
                )
                print(
                    f"[{ct:18s} | n={sample_size:4d} (n_t={n_targ:4d}, n_o={n_off:4d})] "
                    f"{combo_idx:5d}/{total_combos} ({pct:5.1f}%) | "
                    f"block={block_elapsed:5.1f}s | elapsed={elapsed / 60:5.1f}m | "
                    f"ETA={eta_min:5.1f}m",
                    flush=True,
                )

    return pd.DataFrame(rows)


def summarize_stability(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-(cell_type, pair, sample_size) stability stats and per-resample rank
    correlations against the largest sample size."""
    n_max = int(df["sample_size"].max())
    pair_rows = []
    for (ct, pair, n), sub in df.groupby(["cell_type", "pair", "sample_size"]):
        row: dict = {
            "cell_type": ct,
            "pair": pair,
            "sample_size": int(n),
            "n_targ": int(sub["n_targ"].iloc[0]),
            "n_avail_targ": int(sub["n_avail_targ"].iloc[0]),
        }
        for col, _, _ in METRICS:
            vals = sub[col].dropna()
            med = float(vals.median()) if len(vals) else np.nan
            mean = float(vals.mean()) if len(vals) else np.nan
            std = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            iqr = (
                float(vals.quantile(0.75) - vals.quantile(0.25))
                if len(vals) > 1
                else np.nan
            )
            row[f"{col}_median"] = med
            row[f"{col}_cv"] = std / mean if mean and np.isfinite(mean) else np.nan
            row[f"{col}_rel_iqr"] = iqr / med if med and np.isfinite(med) else np.nan
        pair_rows.append(row)

    pair_stats = pd.DataFrame(pair_rows)

    # Relative bias vs largest sample size's bootstrap median
    ref = pair_stats[pair_stats["sample_size"] == n_max][
        ["cell_type", "pair", *(f"{c}_median" for c, _, _ in METRICS)]
    ].rename(columns={f"{c}_median": f"{c}_ref" for c, _, _ in METRICS})
    pair_stats = pair_stats.merge(ref, on=["cell_type", "pair"], how="left")
    for col, _, _ in METRICS:
        pair_stats[f"{col}_rel_bias"] = (
            pair_stats[f"{col}_median"] / pair_stats[f"{col}_ref"]
        )

    # Rank stability: Spearman correlation of each resample's pair ordering
    # against the n_max reference median ordering within each cell type
    ref_medians = ref.set_index(["cell_type", "pair"])
    rank_rows = []
    for (ct, n, r_idx), sub in df.groupby(["cell_type", "sample_size", "resample"]):
        ct_ref = ref_medians.loc[ct]
        merged = sub.set_index("pair").join(ct_ref, how="inner")
        row = {"cell_type": ct, "sample_size": int(n), "resample": int(r_idx)}
        for col, _, _ in METRICS:
            valid = merged[[col, f"{col}_ref"]].dropna()
            if len(valid) >= 3 and valid[col].nunique() > 1:
                rho = float(spearmanr(valid[col], valid[f"{col}_ref"]).statistic)
            else:
                rho = np.nan
            row[f"{col}_spearman"] = rho
        rank_rows.append(row)

    return pair_stats, pd.DataFrame(rank_rows)


def print_feasibility_summary(
    df: pd.DataFrame,
    pair_stats: pd.DataFrame,
    rank_df: pd.DataFrame,
    sys_df: pd.DataFrame | None = None,
    wall_s: float | None = None,
) -> None:
    """Print runtime, stability, system usage, and 6-hour Aretha projections."""
    print("\n=== SELECTED TARGET CELL TYPES ===")
    ct_info = (
        df.groupby("cell_type")
        .agg(
            n_avail_targ=("n_avail_targ", "first"),
            n_pairs=("pair", "nunique"),
            n_evals=("resample", "size"),
        )
        .reset_index()
    )
    print(ct_info.to_string(index=False))
    print(
        f"Total: {len(ct_info)} cell types, {int(ct_info['n_pairs'].sum())} "
        f"(cell_type, pair) combos, {len(df):,} total evaluations."
    )

    print("\n=== STABILITY SUMMARY (MEDIAN ACROSS ALL CELL TYPE x PAIR COMBOS) ===")
    stab_cols = {}
    for col, label, _ in METRICS:
        stab_cols[f"{label} CV"] = pair_stats.groupby("sample_size")[
            f"{col}_cv"
        ].median()
        stab_cols[f"{label} RelIQR"] = pair_stats.groupby("sample_size")[
            f"{col}_rel_iqr"
        ].median()
        stab_cols[f"{label} Bias(n/nmax)"] = pair_stats.groupby("sample_size")[
            f"{col}_rel_bias"
        ].median()
        stab_cols[f"{label} Spearman"] = rank_df.groupby("sample_size")[
            f"{col}_spearman"
        ].median()
    print(pd.DataFrame(stab_cols).round(4).to_string())

    print("\n=== RUNTIME SUMMARY (STEADY-STATE, EXCLUDING JIT COMPILE) ===")
    steady = df[~df["is_jit_compile"]]
    compiles = df[df["is_jit_compile"]]
    rt = (
        steady.groupby("sample_size")
        .agg(
            n_evals=("model_time", "size"),
            dist_mean_s=("distance_metric_time", "mean"),
            dist_p95_s=("distance_metric_time", lambda s: s.quantile(0.95)),
            model_mean_s=("model_time", "mean"),
            model_p95_s=("model_time", lambda s: s.quantile(0.95)),
        )
        .assign(total_seq_s=lambda d: d["dist_mean_s"] + d["model_mean_s"])
    )
    print(rt.round(4).to_string())
    print(
        f"JIT compilations: {len(compiles)} unique (n_targ, n_off) shapes, "
        f"mean {compiles['model_time'].mean():.2f} s each "
        f"(total {compiles['model_time'].sum():.1f} s)."
    )
    print(
        f"Failures: dist={(~df['dist_ok']).sum()}/{len(df)}, "
        f"model={(~df['model_ok']).sum()}/{len(df)}"
    )
    if "emd_max_iter_warnings" in df.columns:
        n_warn_evals = int((df["emd_max_iter_warnings"] > 0).sum())
        print(
            f"POT numItermax warnings: {n_warn_evals}/{len(df)} evaluations "
            f"({100.0 * n_warn_evals / len(df):.1f}%)"
        )
    if wall_s is not None:
        print(f"Observed wall time: {wall_s:.1f} s ({wall_s / 3600:.2f} h)")

    if sys_df is not None and len(sys_df) > 0:
        print("\n=== ARETHA SYSTEM & OTHER-USER USAGE DURING RUN ===")
        print(
            f"Samples: {len(sys_df)} | "
            f"Load 1m: mean={sys_df['load_1m'].mean():.2f}, max={sys_df['load_1m'].max():.2f} | "
            f"Self CPU%: mean={sys_df['self_cpu_pct'].mean():.1f}%, max={sys_df['self_cpu_pct'].max():.1f}% | "
            f"Other users CPU%: mean={sys_df['other_cpu_pct'].mean():.1f}%, max={sys_df['other_cpu_pct'].max():.1f}% | "
            f"Other users MEM%: max={sys_df['other_mem_pct'].max():.1f}% | "
            f"GPU util: mean={sys_df['gpu_util_pct'].mean():.1f}%, max={sys_df['gpu_util_pct'].max():.1f}% | "
            f"Other-user GPU procs max={int(sys_df['gpu_other_procs'].max())}"
        )
        active = sorted(
            {u for s in sys_df["active_other_users"] if s for u in s.split(",")}
        )
        print(f"Active other users (>=1% CPU): {active[:20] or 'None'}")


def plot_relative_variability(pair_stats: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, 2.2), layout="constrained"
    )
    for ax, (col, label, color) in zip(axes, METRICS, strict=True):
        sns.boxplot(
            pair_stats,
            x="sample_size",
            y=f"{col}_cv",
            color=color,
            ax=ax,
            fliersize=style.MARKER_SIZE_LINE_BACKGROUND,
        )
        ax.set_title(label)
        ax.set_xlabel("Sample Size")
        ax.set_ylabel("Bootstrap CV (std / mean)")
        ax.set_yscale("log")
    return fig


def plot_relative_bias(pair_stats: pd.DataFrame) -> plt.Figure:
    n_max = int(pair_stats["sample_size"].max())
    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, 2.2), layout="constrained"
    )
    for ax, (col, label, color) in zip(axes, METRICS, strict=True):
        sns.boxplot(
            pair_stats,
            x="sample_size",
            y=f"{col}_rel_bias",
            color=color,
            ax=ax,
            fliersize=style.MARKER_SIZE_LINE_BACKGROUND,
        )
        ax.axhline(
            1.0,
            color=style.COLORS["reference_line"],
            ls="--",
            lw=style.LINE_WIDTH,
        )
        ax.set_title(label)
        ax.set_xlabel("Sample Size")
        ax.set_ylabel(f"Median(n) / Median({n_max})")
        style.set_tick_count(ax, n_x=None)
    return fig


def plot_rank_stability(rank_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.5, 2.2), layout="constrained")
    for col, label, color in METRICS:
        grp = rank_df.groupby("sample_size")[f"{col}_spearman"]
        xs = grp.median().index.to_numpy()
        med = grp.median().to_numpy()
        q25 = grp.quantile(0.25).to_numpy()
        q75 = grp.quantile(0.75).to_numpy()
        ax.plot(xs, med, marker="o", color=color, label=label)
        ax.fill_between(xs, q25, q75, color=color, alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlabel("Sample Size")
    ax.set_ylabel("Spearman r vs max-n ranking")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    return fig


def plot_cell_type_breakdown(pair_stats: pd.DataFrame) -> plt.Figure:
    cts = sorted(pair_stats["cell_type"].unique())
    height = 3.2 if len(cts) > 8 else 2.4
    fig, axes = plt.subplots(
        1, 3, figsize=(style.FIGURE_WIDTH_DOUBLE, height), layout="constrained"
    )
    for ax, (col, label, _) in zip(axes, METRICS, strict=True):
        for ct in cts:
            sub = (
                pair_stats[pair_stats["cell_type"] == ct]
                .groupby("sample_size")[f"{col}_cv"]
                .median()
            )
            n_avail = int(
                pair_stats.loc[pair_stats["cell_type"] == ct, "n_avail_targ"].iloc[0]
            )
            ax.plot(
                sub.index,
                sub.values,
                marker="o",
                color=style.CELL_TYPE_COLORS.get(ct, "black"),
                label=f"{ct} (N={n_avail})",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("Sample Size")
        ax.set_ylabel("Median Bootstrap CV")
    axes[-1].legend(
        title="Target Cell Type",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    return fig


def plot_runtime_scaling(df: pd.DataFrame) -> plt.Figure:
    steady = df[~df["is_jit_compile"]]
    avg = steady.groupby("sample_size")[["distance_metric_time", "model_time"]].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.2), layout="constrained")
    ax.plot(
        avg.index,
        avg["distance_metric_time"],
        marker="o",
        color=style.COLORS["off_target"],
        label="KL + EMD (1 CPU worker)",
    )
    ax.plot(
        avg.index,
        avg["model_time"],
        marker="s",
        color=style.COLORS["target"],
        label="Selectivity opt. (GPU, steady-state)",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample Size")
    ax.set_ylabel("Mean Time per Eval (s)")
    ax.legend(title="Computation")
    return fig


def makeFigure():
    t0 = time.perf_counter()
    with SystemMonitor(interval_s=10.0) as monitor:
        df = bootstrap_multi_pair_metrics()
    wall_s = time.perf_counter() - t0
    sys_df = monitor.to_dataframe()
    pair_stats, rank_df = summarize_stability(df)
    print_feasibility_summary(df, pair_stats, rank_df, sys_df, wall_s=wall_s)

    return {
        "relative_variability": plot_relative_variability(pair_stats),
        "relative_bias": plot_relative_bias(pair_stats),
        "rank_stability": plot_rank_stability(rank_df),
        "cell_type_breakdown": plot_cell_type_breakdown(pair_stats),
        "runtime_scaling": plot_runtime_scaling(df),
    }


def _cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-cell-types", type=int, default=N_CELL_TYPES)
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS_PER_CELL_TYPE)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--n-emd-workers", type=int, default=N_EMD_WORKERS)
    parser.add_argument(
        "--sample-sizes",
        type=int,
        nargs="+",
        default=list(SAMPLE_SIZES),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=common.OUTPUT_DIR
        / "exploratory/bootstrap_analyses/multi_pair_stability_analysis",
    )
    args = parser.parse_args()

    style.apply_style()
    t0 = time.perf_counter()
    with SystemMonitor(interval_s=10.0) as monitor:
        df = bootstrap_multi_pair_metrics.__wrapped__(
            sample_sizes=tuple(args.sample_sizes),
            n_cell_types=args.n_cell_types,
            n_pairs_per_cell_type=args.n_pairs,
            resamples=args.resamples,
            n_emd_workers=args.n_emd_workers,
            seed=args.seed,
        )
    wall_s = time.perf_counter() - t0
    sys_df = monitor.to_dataframe()
    pair_stats, rank_df = summarize_stability(df)
    print_feasibility_summary(df, pair_stats, rank_df, sys_df, wall_s=wall_s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "bootstrap_results.csv", index=False)
    pair_stats.to_csv(args.out_dir / "pair_stability_summary.csv", index=False)
    if len(sys_df):
        sys_df.to_csv(args.out_dir / "system_monitor_log.csv", index=False)

    figs = {
        "relative_variability": plot_relative_variability(pair_stats),
        "relative_bias": plot_relative_bias(pair_stats),
        "rank_stability": plot_rank_stability(rank_df),
        "cell_type_breakdown": plot_cell_type_breakdown(pair_stats),
        "runtime_scaling": plot_runtime_scaling(df),
    }
    for name, fig in figs.items():
        fig.savefig(args.out_dir / f"{name}.png")
        plt.close(fig)
    print(f"\nSaved figures and CSV logs to {args.out_dir}")


if __name__ == "__main__":
    _cli()
