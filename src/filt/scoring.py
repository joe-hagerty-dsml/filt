"""Proper scoring rules.

Point error metrics reward the wrong behavior for dispatch and trading
decisions. Everything downstream in this suite is scored probabilistically.
"""

from __future__ import annotations

import numpy as np


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss at level ``q`` in (0, 1)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def crps_ensemble(y_true: np.ndarray, ensemble: np.ndarray) -> float:
    """CRPS for an equally-weighted ensemble, by the energy-form estimator.

    ``ensemble`` is shaped ``(n_scenarios, n_periods)``; ``y_true`` has length
    ``n_periods``. For a single-member ensemble this reduces to MAE.
    """
    y_true = np.asarray(y_true, dtype=float)
    ens = np.asarray(ensemble, dtype=float)
    if ens.ndim != 2:
        raise ValueError("ensemble must be 2-D (n_scenarios, n_periods)")
    m = ens.shape[0]
    term1 = np.abs(ens - y_true[None, :]).mean(axis=0)
    term2 = np.abs(ens[:, None, :] - ens[None, :, :]).sum(axis=(0, 1)) / (2 * m * m)
    return float(np.mean(term1 - term2))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage of a prediction interval - calibration check."""
    y_true = np.asarray(y_true, dtype=float)
    return float(np.mean((y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))))
