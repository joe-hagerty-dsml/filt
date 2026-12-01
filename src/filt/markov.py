"""Regime-switching models.

v0.2 target: two-state Gaussian HMM fitted by EM, exposing filtered and
smoothed regime probabilities for ``nodal``'s scarcity-regime work.
"""

from __future__ import annotations

import numpy as np


def simulate_two_state(
    n: int,
    mu: tuple[float, float],
    sigma: tuple[float, float],
    p_stay: tuple[float, float],
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a two-state Gaussian regime process.

    Used to generate ground truth for the estimator's tests before the
    estimator exists - the parameters recovered must match these.
    """
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = rng.random() < p_stay[states[t - 1]]
        states[t] = states[t - 1] if stay else 1 - states[t - 1]
    obs = rng.normal(np.array(mu)[states], np.array(sigma)[states])
    return obs, states


def fit_two_state(x: np.ndarray) -> dict[str, float]:  # pragma: no cover - v0.2
    raise NotImplementedError("EM fitting lands in v0.2; see docs/ROADMAP.md")
