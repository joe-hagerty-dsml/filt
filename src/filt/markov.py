"""Regime-switching models.

Electricity prices, load and generation all behave as though the
data-generating process switches between states: an adequate regime where
prices revert to marginal cost, and a scarce one where they do not. A single
linear model fits neither well, and the residuals of a fitted single-regime
model are the clearest evidence that two are needed - they come out
heteroskedastic and heavy-tailed because they are a mixture.

This module implements the two-state Gaussian hidden Markov model: the forward
filter, the forward-backward smoother, Baum-Welch estimation, and Viterbi
decoding. All four derive from the same quantities, so they share one
implementation and are tested against each other.

The filtered probabilities are the ones a forecaster wants - they condition
only on the past, so they can be produced in real time. The smoothed
probabilities condition on the whole sample and are for analysis after the
fact; using them in a backtest is a leak.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["MarkovSwitching", "simulate_two_state", "fit_two_state"]

_LOG_2PI = float(np.log(2.0 * np.pi))


def _gaussian_logpdf(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Log density of each observation under each state. Shape ``(T, K)``."""
    z = (x[:, None] - mu[None, :]) / sigma[None, :]
    return -0.5 * (_LOG_2PI + 2.0 * np.log(sigma)[None, :] + z**2)


@dataclass
class MarkovSwitching:
    """A ``K``-state Gaussian hidden Markov model.

    Parameters
    ----------
    mu, sigma:
        State means and standard deviations, length ``K``.
    transition:
        ``(K, K)`` row-stochastic matrix; ``transition[i, j]`` is the
        probability of moving from state ``i`` to state ``j``.
    initial:
        Initial state distribution. Defaults to the stationary distribution,
        which is the honest prior when the series does not begin at a known
        regime.
    """

    mu: np.ndarray
    sigma: np.ndarray
    transition: np.ndarray
    initial: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=float).ravel()
        self.sigma = np.asarray(self.sigma, dtype=float).ravel()
        self.transition = np.atleast_2d(np.asarray(self.transition, dtype=float))

        k = self.mu.size
        if self.sigma.size != k:
            raise ValueError("mu and sigma must have the same length")
        if np.any(self.sigma <= 0):
            raise ValueError("every state needs a positive standard deviation")
        if self.transition.shape != (k, k):
            raise ValueError(f"transition must be ({k}, {k}), got {self.transition.shape}")
        if np.any(self.transition < 0):
            raise ValueError("transition probabilities cannot be negative")
        if not np.allclose(self.transition.sum(axis=1), 1.0):
            raise ValueError("transition rows must sum to 1")

        if self.initial is None:
            self.initial = self.stationary()
        else:
            self.initial = np.asarray(self.initial, dtype=float).ravel()
            if self.initial.size != k:
                raise ValueError("initial distribution must have one entry per state")
            if not np.isclose(self.initial.sum(), 1.0):
                raise ValueError("initial distribution must sum to 1")

    @property
    def n_states(self) -> int:
        return int(self.mu.size)

    def stationary(self) -> np.ndarray:
        """The long-run state distribution.

        The left eigenvector of the transition matrix for eigenvalue 1. For an
        irreducible chain it is unique.
        """
        values, vectors = np.linalg.eig(self.transition.T)
        idx = int(np.argmin(np.abs(values - 1.0)))
        vec = np.abs(np.real(vectors[:, idx]))
        if vec.sum() == 0:  # pragma: no cover - degenerate chain
            return np.full(self.n_states, 1.0 / self.n_states)
        return vec / vec.sum()

    def expected_duration(self) -> np.ndarray:
        """Mean periods spent in each state per visit, ``1 / (1 - p_ii)``.

        Usually a more interpretable summary than the transition probability:
        a self-transition of 0.98 is "about fifty periods", which a reader can
        check against the series by eye.
        """
        stay = np.diag(self.transition)
        with np.errstate(divide="ignore"):
            return np.where(stay < 1.0, 1.0 / (1.0 - stay), np.inf)

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def filter(self, y: np.ndarray) -> dict[str, np.ndarray | float]:
        """Hamilton filter: state probabilities conditioned on the past only.

        Returns ``filtered`` and one-step-ahead ``predicted`` probabilities,
        both ``(T, K)``, plus the exact log-likelihood. Densities are rescaled
        each step, which is what keeps the recursion from underflowing - the
        unscaled joint probability of a long series falls below the smallest
        representable float within a few hundred observations.
        """
        y = np.asarray(y, dtype=float).ravel()
        if y.size == 0:
            raise ValueError("need at least one observation")
        T, k = y.size, self.n_states

        logdens = _gaussian_logpdf(y, self.mu, self.sigma)
        offset = logdens.max(axis=1)
        dens = np.exp(logdens - offset[:, None])

        filtered = np.empty((T, k))
        predicted = np.empty((T, k))
        loglik = 0.0

        prior = np.asarray(self.initial, dtype=float)
        for t in range(T):
            predicted[t] = prior
            weighted = prior * dens[t]
            total = weighted.sum()
            if total <= 0:  # pragma: no cover - numerically unreachable
                raise FloatingPointError(f"filter collapsed at period {t}")
            filtered[t] = weighted / total
            loglik += float(np.log(total) + offset[t])
            prior = filtered[t] @ self.transition

        return {"filtered": filtered, "predicted": predicted, "loglik": loglik}

    def smooth(self, y: np.ndarray) -> dict[str, np.ndarray | float]:
        """Forward-backward: state probabilities given the whole sample.

        Also returns the pairwise probabilities ``xi`` that Baum-Welch needs.

        **Do not use these in a backtest.** They condition on the future by
        construction - that is what smoothing means, and it is also exactly
        what leakage means.
        """
        y = np.asarray(y, dtype=float).ravel()
        fwd = self.filter(y)
        filtered = np.asarray(fwd["filtered"])
        predicted = np.asarray(fwd["predicted"])
        T, k = filtered.shape

        smoothed = np.empty_like(filtered)
        smoothed[-1] = filtered[-1]
        xi = np.zeros((max(T - 1, 0), k, k))

        for t in range(T - 2, -1, -1):
            denom = np.where(predicted[t + 1] > 0, predicted[t + 1], 1.0)
            ratio = smoothed[t + 1] / denom
            joint = filtered[t][:, None] * self.transition * ratio[None, :]
            total = joint.sum()
            if total > 0:
                xi[t] = joint / total
            smoothed[t] = joint.sum(axis=1)
            s = smoothed[t].sum()
            if s > 0:
                smoothed[t] /= s

        return {"smoothed": smoothed, "xi": xi, "loglik": fwd["loglik"]}

    def viterbi(self, y: np.ndarray) -> np.ndarray:
        """Most likely path, which is not the sequence of most likely states.

        Taking the argmax of the smoothed probabilities period by period can
        produce a path the chain cannot take - a single period in a state whose
        self-transition probability is one, for instance. Viterbi maximizes the
        joint probability of the whole sequence instead.
        """
        y = np.asarray(y, dtype=float).ravel()
        T, k = y.size, self.n_states
        logdens = _gaussian_logpdf(y, self.mu, self.sigma)
        with np.errstate(divide="ignore"):
            logA = np.log(self.transition)
            delta = np.log(np.asarray(self.initial, dtype=float)) + logdens[0]

        psi = np.zeros((T, k), dtype=int)
        for t in range(1, T):
            scores = delta[:, None] + logA
            psi[t] = np.argmax(scores, axis=0)
            delta = scores.max(axis=0) + logdens[t]

        path = np.empty(T, dtype=int)
        path[-1] = int(np.argmax(delta))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def forecast(self, y: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
        """Predictive mean and standard deviation, ``horizon`` steps ahead.

        The state distribution is propagated through the chain and the
        observation distribution is the resulting Gaussian mixture. The
        predictive variance therefore carries two sources: the within-state
        variance, and the between-state variance from not knowing the regime.
        The second term is why a regime model widens its intervals exactly
        when a single-regime model would not.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        prob = np.asarray(self.filter(y)["filtered"])[-1]
        means = np.empty(horizon)
        sds = np.empty(horizon)
        for h in range(horizon):
            prob = prob @ self.transition
            mean = float(prob @ self.mu)
            second = float(prob @ (self.sigma**2 + self.mu**2))
            means[h] = mean
            sds[h] = float(np.sqrt(max(second - mean**2, 0.0)))
        return {"mean": means, "sd": sds}


def simulate_two_state(
    n: int,
    mu: tuple[float, float],
    sigma: tuple[float, float],
    p_stay: tuple[float, float],
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a two-state Gaussian regime process.

    Returns ``(observations, states)``. This is the ground truth the estimator
    is validated against: the test requires recovery of these parameters, not
    agreement with another implementation.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not all(0.0 < p < 1.0 for p in p_stay):
        raise ValueError("self-transition probabilities must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=int)
    for t in range(1, n):
        stay = rng.random() < p_stay[states[t - 1]]
        states[t] = states[t - 1] if stay else 1 - states[t - 1]
    obs = rng.normal(np.array(mu)[states], np.array(sigma)[states])
    return obs, states


def fit_two_state(
    y: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-6,
    seed: int | None = 0,
    min_sigma: float = 1e-8,
) -> dict[str, object]:
    """Fit a two-state Gaussian HMM by Baum-Welch (EM).

    Each iteration computes smoothed state and pairwise probabilities under the
    current parameters (E step), then sets the parameters to their weighted
    maximum-likelihood values (M step). The log-likelihood is non-decreasing by
    construction - that is the property the stopping rule relies on, and
    ``test_em_likelihood_is_monotone`` asserts it rather than assuming it.

    Initialization splits the sample at its median. That is crude, but it
    breaks the symmetry that otherwise leaves EM stuck with two identical
    states, which is the most common way this fit fails silently.

    Label switching is resolved by ordering states by mean, so "state 0" means
    the same thing across runs and a fitted model can be compared with another.

    Returns the fitted model, the log-likelihood path, and whether the
    tolerance was actually met - a fit that merely exhausted its iterations
    should not be reported as converged.
    """
    y = np.asarray(y, dtype=float).ravel()
    if y.size < 10:
        raise ValueError("fitting a two-state model needs at least ten observations")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    rng = np.random.default_rng(seed)
    median = float(np.median(y))
    low, high = y[y <= median], y[y > median]
    # A series with more than half its mass tied at the median - a price
    # pinned at a cap or floor, a zero-filled curtailment record - leaves the
    # upper split empty. The mean of an empty slice is nan, and nan survives
    # every downstream guard, because `nan <= 0` is False and so a nan sigma
    # passes MarkovSwitching's positivity check: the fit then returns a model
    # made entirely of nan with converged=True. Split on the midpoint of the
    # range instead when that happens, and fail outright if the series is
    # genuinely constant and has no two states to find.
    if low.size == 0 or high.size == 0:
        cut = 0.5 * (float(y.min()) + float(y.max()))
        low, high = y[y <= cut], y[y > cut]
    if low.size == 0 or high.size == 0:
        raise ValueError(
            "the series is constant, so there are no two states to identify; a "
            "two-state fit needs at least two distinct values"
        )
    jitter = 1.0 + 0.01 * rng.standard_normal(2)
    mu = np.array([low.mean(), high.mean()]) * jitter
    spread = float(np.std(y)) or 1.0
    sigma = np.maximum(np.array([low.std() or spread, high.std() or spread]), min_sigma)
    transition = np.array([[0.9, 0.1], [0.1, 0.9]])

    model = MarkovSwitching(mu, sigma, transition)
    history: list[float] = []
    converged = False

    for _ in range(max_iter):
        out = model.smooth(y)
        gamma = np.asarray(out["smoothed"])
        xi = np.asarray(out["xi"])
        history.append(float(out["loglik"]))

        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

        weights = gamma.sum(axis=0)
        mu = (gamma * y[:, None]).sum(axis=0) / weights
        resid2 = (y[:, None] - mu[None, :]) ** 2
        sigma = np.sqrt(np.maximum((gamma * resid2).sum(axis=0) / weights, min_sigma**2))

        if xi.size:
            trans = xi.sum(axis=0)
            trans = trans / trans.sum(axis=1, keepdims=True)
        else:  # pragma: no cover - single observation
            trans = model.transition

        model = MarkovSwitching(mu, sigma, trans, initial=gamma[0])

    order = np.argsort(model.mu)
    model = MarkovSwitching(
        model.mu[order],
        model.sigma[order],
        model.transition[np.ix_(order, order)],
        initial=np.asarray(model.initial)[order],
    )

    return {
        "model": model,
        "loglik": history[-1] if history else float("nan"),
        "history": np.array(history),
        "converged": converged,
        "n_iter": len(history),
    }
