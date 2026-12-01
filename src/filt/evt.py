"""Extreme value theory for price spikes and hazard tails."""

from __future__ import annotations

import numpy as np


def peaks_over_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    """Exceedances above ``threshold`` (the POT sample)."""
    x = np.asarray(x, dtype=float)
    return x[x > threshold] - threshold


def hill_estimator(x: np.ndarray, k: int) -> float:
    """Hill tail index using the top ``k`` order statistics.

    Returns the shape parameter ``alpha``; heavier tails give smaller values.
    """
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    if k < 2 or k >= len(x):
        raise ValueError("k must satisfy 2 <= k < len(x)")
    top = x[:k]
    if np.any(top <= 0):
        raise ValueError("Hill estimator requires positive observations")
    return float(1.0 / np.mean(np.log(top[:-1]) - np.log(top[-1])))


def gpd_moment_fit(exceedances: np.ndarray) -> tuple[float, float]:
    """Method-of-moments fit of the generalized Pareto distribution.

    Returns ``(shape_xi, scale_beta)``. Cheap and stable; MLE lands in v0.2.
    """
    e = np.asarray(exceedances, dtype=float)
    if e.size < 2:
        raise ValueError("need at least two exceedances")
    mean, var = e.mean(), e.var(ddof=1)
    if var <= 0:
        raise ValueError("degenerate exceedances")
    xi = 0.5 * (1.0 - mean * mean / var)
    beta = 0.5 * mean * (mean * mean / var + 1.0)
    return float(xi), float(beta)
