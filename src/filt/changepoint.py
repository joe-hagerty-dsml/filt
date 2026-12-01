"""Online changepoint detection."""

from __future__ import annotations

import numpy as np


def cusum(
    x: np.ndarray,
    threshold: float,
    drift: float = 0.0,
    target: float | None = None,
    sd: float | None = None,
    burn_in: int | None = None,
) -> list[int]:
    """Two-sided CUSUM. Returns indices where the statistic trips.

    ``target`` and ``sd`` are the in-control mean and scale. Estimating them
    from the *whole* sample is a classic error: a series that shifts upward
    halfway through then looks as though it starts below its own mean, and the
    detector fires at period zero. When they are not supplied they are taken
    from a burn-in window (default: the first 10% of the series).

    ``threshold`` is in standardized units; ``drift`` is the slack that keeps
    the statistic from accumulating under the null.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return []
    if burn_in is None:
        burn_in = max(20, int(0.1 * x.size))
    burn_in = min(burn_in, x.size)

    mu = float(np.mean(x[:burn_in])) if target is None else float(target)
    if sd is None:
        s = float(np.std(x[:burn_in], ddof=1)) if burn_in > 1 else 0.0
        s = s or float(np.std(x, ddof=1)) or 1.0
    else:
        s = float(sd)
    if s <= 0:
        raise ValueError("sd must be positive")

    z = (x - mu) / s
    pos = neg = 0.0
    hits: list[int] = []
    for i, zi in enumerate(z):
        pos = max(0.0, pos + zi - drift)
        neg = min(0.0, neg + zi + drift)
        if pos > threshold or neg < -threshold:
            hits.append(i)
            pos = neg = 0.0
    return hits
