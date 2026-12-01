"""Proper scoring rules.

Point error metrics reward the wrong behavior for dispatch and trading
decisions, so everything downstream in this suite is scored probabilistically.

``crps_ensemble`` is the hot path: its pairwise term is O(S^2 * T) in the
ensemble size, which dominates evaluation once ensembles get large. It is
written against the backend operator table so the same code runs threaded on
CPU or on a GPU - see :mod:`filt.backend`.
"""

from __future__ import annotations

import numpy as np

from filt import backend as bk


def pinball_loss(y_true, y_pred, q: float) -> float:
    """Quantile (pinball) loss at level ``q`` in (0, 1)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    xp = bk.current()
    yt, yp = xp.asarray(y_true), xp.asarray(y_pred)
    diff = yt - yp
    loss = xp.maximum(q * diff, (q - 1.0) * diff)
    return float(bk.to_numpy(xp.mean(loss)))


def crps_ensemble(y_true, ensemble, chunk: int | None = None, method: str = "sorted") -> float:
    """CRPS for an equally-weighted ensemble.

    ``ensemble`` is shaped ``(n_scenarios, n_periods)``; ``y_true`` has length
    ``n_periods``. For a single-member ensemble this reduces to MAE.

    Parameters
    ----------
    method:
        ``"sorted"`` (default) evaluates the spread term by the order-statistic
        identity

        .. math:: \\sum_{i,j} |x_i - x_j| = 2 \\sum_i (2i - m - 1) x_{(i)}

        which costs ``O(S log S)`` per period instead of the ``O(S^2)`` of the
        pairwise form - the difference between seconds and minutes once
        ensembles pass a few hundred members. ``"pairwise"`` keeps the naive
        double sum; it exists so the fast path has something to be checked
        against, and the two agree to float64 tolerance in the tests.
    chunk:
        ``"pairwise"`` only. Splits the comparison into blocks of this many
        scenarios, bounding peak memory at ``chunk * S * T`` rather than
        ``S^2 * T``.
    """
    xp = bk.current()
    yt = xp.asarray(y_true)
    ens = xp.asarray(ensemble)
    shape = tuple(ens.shape)
    if len(shape) != 2:
        raise ValueError("ensemble must be 2-D (n_scenarios, n_periods)")
    m = int(shape[0])

    term1 = xp.mean(xp.abs(ens - yt[None, :]), axis=0)

    if method == "sorted":
        ordered = xp.sort(ens, axis=0)
        weights = xp.asarray((2.0 * np.arange(1, m + 1) - m - 1.0).reshape(m, 1))
        pair = 2.0 * xp.sum(weights * ordered, axis=0)
    elif method == "pairwise":
        if chunk is None or chunk >= m:
            pair = xp.sum(xp.abs(ens[:, None, :] - ens[None, :, :]), axis=(0, 1))
        else:
            total = None
            for start in range(0, m, chunk):
                block = ens[start : start + chunk]
                part = xp.sum(xp.abs(block[:, None, :] - ens[None, :, :]), axis=(0, 1))
                total = part if total is None else total + part
            pair = total
    else:
        raise ValueError(f"method must be 'sorted' or 'pairwise', got {method!r}")

    term2 = pair / (2 * m * m)
    return float(bk.to_numpy(xp.mean(term1 - term2)))


def coverage(y_true, lower, upper) -> float:
    """Empirical coverage of a prediction interval - calibration check."""
    yt = np.asarray(bk.to_numpy(bk.current().asarray(y_true)), dtype=float)
    lo = np.asarray(bk.to_numpy(bk.current().asarray(lower)), dtype=float)
    hi = np.asarray(bk.to_numpy(bk.current().asarray(upper)), dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))
