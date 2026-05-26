"""Cluster bootstrap for OPE confidence intervals.

We resample at the account level — not the row level — because the 3-7
decisions per account share unobserved account characteristics. Treating
them as independent would understate variance and yield CIs that are too
narrow.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _group_indices(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Returns (unique_groups, [row_indices_for_each_group])."""
    unique, inverse = np.unique(groups, return_inverse=True)
    bins: list[list[int]] = [[] for _ in unique]
    for row, g_idx in enumerate(inverse):
        bins[g_idx].append(row)
    return unique, [np.array(b, dtype=np.int64) for b in bins]


def cluster_bootstrap_mean(
    per_row: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap mean of `per_row` resampling clusters.

    Returns (point_estimate, ci_low, ci_high) at confidence 1-alpha.
    """
    unique, group_rows = _group_indices(groups)
    G = len(unique)
    rng = np.random.default_rng(seed)

    estimates = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, G, size=G)
        idx = np.concatenate([group_rows[g] for g in chosen])
        estimates[b] = per_row[idx].mean()

    lo, hi = np.percentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(per_row.mean()), float(lo), float(hi)


def cluster_bootstrap_ratio(
    numerator_per_row: np.ndarray,
    denominator_per_row: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap a ratio-of-means estimator (e.g. SNIPS = sum(w*r) / sum(w))."""
    unique, group_rows = _group_indices(groups)
    G = len(unique)
    rng = np.random.default_rng(seed)

    estimates = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, G, size=G)
        idx = np.concatenate([group_rows[g] for g in chosen])
        num = numerator_per_row[idx].sum()
        den = denominator_per_row[idx].sum()
        estimates[b] = num / den if den > 0 else np.nan

    point = float(numerator_per_row.sum() / denominator_per_row.sum())
    lo, hi = np.nanpercentile(estimates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)
