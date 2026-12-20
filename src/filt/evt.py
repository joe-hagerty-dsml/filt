"""Extreme value theory for price spikes and hazard tails."""

from __future__ import annotations

import warnings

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


def gpd_nll(params: tuple[float, float], exceedances: np.ndarray) -> float:
    """Negative log-likelihood of the generalized Pareto distribution.

    For shape ``xi`` and scale ``beta``, the density is

        f(y) = (1/beta) (1 + xi*y/beta) ** (-1/xi - 1),     xi != 0
        f(y) = (1/beta) exp(-y/beta),                        xi == 0

    Returns ``inf`` outside the support rather than ``nan``, so an optimizer
    walks back instead of stalling on an undefined value.
    """
    xi, beta = float(params[0]), float(params[1])
    y = np.asarray(exceedances, dtype=float)
    if beta <= 0:
        return np.inf
    if abs(xi) < 1e-8:
        return float(len(y) * np.log(beta) + y.sum() / beta)
    z = 1.0 + xi * y / beta
    if np.any(z <= 0):
        # xi < 0 bounds the distribution at -beta/xi; data beyond that point
        # has zero likelihood, which is a hard constraint, not a bad fit.
        return np.inf
    return float(len(y) * np.log(beta) + (1.0 + 1.0 / xi) * np.log(z).sum())


def _profiled_mle(y: np.ndarray, max_iter: int) -> dict[str, float]:
    """Maximize the GPD likelihood with ``beta`` profiled out of the search.

    The fallback for samples where the two-dimensional simplex terminates on
    an infeasible vertex. One dimension is enough because the likelihood is
    unimodal in ``beta`` at fixed ``xi``, and the reason it succeeds where the
    simplex does not is the support constraint:

        1 + xi*y/beta > 0 for every y  <=>  beta > -xi * max(y)   when xi < 0

    A negative shape bounds the distribution at ``-beta/xi``, so a simplex that
    shrinks ``beta`` while ``xi`` is negative walks into a region where the
    largest exceedances have zero likelihood, gets ``inf`` for every trial
    point, and stops. Bounding the inner search below by ``-xi * max(y)``
    makes every evaluated point feasible by construction.
    """
    from scipy.optimize import minimize_scalar

    y_max = float(y.max())
    y_mean = float(y.mean())

    def inner(xi: float) -> tuple[float, float]:
        lo = 1e-8 if xi >= 0.0 else max(1e-8, -xi * y_max * (1.0 + 1e-9))
        hi = max(lo * (1.0 + 1e-6), 10.0 * max(y_mean, 1e-6), lo + 1.0)
        res = minimize_scalar(lambda b: gpd_nll((xi, b), y), bounds=(lo, hi), method="bounded")
        return float(res.fun), float(res.x)

    best = (np.inf, np.nan, np.nan)

    def scan(lo: float, hi: float, steps: int) -> None:
        nonlocal best
        for i in range(steps + 1):
            xi = lo + (hi - lo) * i / steps
            nll, beta = inner(xi)
            if nll < best[0]:
                best = (nll, xi, beta)

    scan(-1.0, 2.0, 240)
    if not np.isfinite(best[0]):
        return {"xi": np.nan, "beta": np.nan, "loglik": -np.inf, "converged": False}
    scan(best[1] - 0.05, best[1] + 0.05, 160)
    scan(best[1] - 0.002, best[1] + 0.002, 160)
    return {
        "xi": float(best[1]),
        "beta": float(best[2]),
        "loglik": float(-best[0]),
        "converged": True,
    }


def gpd_mle(
    exceedances: np.ndarray,
    *,
    x0: tuple[float, float] | None = None,
    max_iter: int = 500,
) -> dict[str, float]:
    """Maximum-likelihood fit of the generalized Pareto distribution.

    More efficient than the moment estimator and, unlike it, valid for
    ``xi >= 0.5`` where the variance does not exist - which is exactly the
    regime electricity price spikes live in, so the restriction is not
    academic.

    Starting values come from the moment estimator when it is applicable,
    because MLE for the GPD has a flat ridge near ``xi = 0`` and a poor start
    can converge to the wrong arm of it.

    Returns the estimates, the maximized log-likelihood, and whether the
    optimizer converged.
    """
    from scipy.optimize import minimize

    y = np.asarray(exceedances, dtype=float)
    if y.size < 5:
        raise ValueError("maximum likelihood needs at least five exceedances")
    if np.any(y < 0):
        raise ValueError("exceedances must be non-negative; subtract the threshold first")

    if x0 is None:
        try:
            xi0, beta0 = gpd_moment_fit(y)
            if not np.isfinite([xi0, beta0]).all() or beta0 <= 0 or xi0 >= 0.5:
                raise ValueError
        except ValueError:
            xi0, beta0 = 0.1, float(y.mean())
        x0 = (float(np.clip(xi0, -0.4, 0.4)), float(max(beta0, 1e-6)))

    result = minimize(
        gpd_nll,
        x0=np.asarray(x0, dtype=float),
        args=(y,),
        method="Nelder-Mead",
        options={"maxiter": max_iter, "xatol": 1e-8, "fatol": 1e-10},
    )
    xi, beta = float(result.x[0]), float(result.x[1])
    loglik = float(-result.fun)
    converged = bool(result.success)

    # A non-finite likelihood means the simplex finished outside the support
    # rather than at a maximum, and the point it returns is not a fit - on
    # CAISO price exceedances above the 99th percentile it came back with
    # xi = -0.31 and beta = 101, which bounds the distribution at 327 while
    # two of the 176 exceedances are larger than that. Retry with beta
    # profiled out, which honors the constraint by construction.
    if not np.isfinite(loglik):
        fallback = _profiled_mle(y, max_iter)
        if np.isfinite(fallback["loglik"]):
            fallback["n_exceedances"] = int(y.size)
            return fallback
        converged = False

    return {
        "xi": xi,
        "beta": beta,
        "loglik": loglik,
        "converged": converged,
        "n_exceedances": int(y.size),
    }


def gpd_profile_interval(
    exceedances: np.ndarray,
    *,
    level: float = 0.95,
    grid: int = 120,
    span: float = 0.6,
) -> tuple[float, float]:
    """Profile-likelihood interval for the shape parameter ``xi``.

    A Wald interval assumes the log-likelihood is quadratic near its maximum.
    For the GPD shape parameter it is markedly asymmetric - the upper tail of
    the interval is longer than the lower - so a symmetric interval understates
    how heavy the tail might be, which is the direction that matters.

    The profile interval inverts the likelihood-ratio test instead: it is the
    set of ``xi`` whose maximized log-likelihood, with ``beta`` re-optimized,
    falls within ``chi2(1)`` of the global maximum.

    ``span`` is a *starting* half-width. The interval is read off a grid, so
    one that reaches the grid edge would otherwise be returned truncated to
    that edge - a narrower interval, arrived at silently, in exactly the
    direction that understates how heavy the tail might be. The grid is
    doubled until both endpoints are interior, and a warning is raised if
    even a 64-fold span cannot contain them.
    """
    from scipy.optimize import minimize_scalar
    from scipy.stats import chi2

    y = np.asarray(exceedances, dtype=float)
    fit = gpd_mle(y)
    best = fit["loglik"]

    # Refuse rather than invert a likelihood ratio against a maximum that does
    # not exist. With `best` non-finite the cut is -inf, every point on the
    # grid clears it, the interval becomes the whole search span, and the
    # grid-doubling below then warns that the span is too small - a warning
    # whose stated reason ("barely identified") is not the reason. On CAISO
    # exceedances this produced [-77.1, +76.5] and looked like a measurement.
    if not np.isfinite(best):
        raise ValueError(
            "the maximum-likelihood fit did not converge, so there is no maximum "
            "to invert a likelihood ratio against. Check gpd_mle(exceedances) "
            "directly; a non-finite log-likelihood usually means the optimizer "
            "finished outside the support, which a lower threshold or more "
            "exceedances may fix."
        )
    cut = best - 0.5 * float(chi2.ppf(level, df=1))
    if span <= 0:
        raise ValueError("span must be positive")

    def profile_over(half_width: float) -> tuple[np.ndarray, np.ndarray]:
        xis = np.linspace(fit["xi"] - half_width, fit["xi"] + half_width, grid)
        profile = np.full(grid, -np.inf)
        for i, xi in enumerate(xis):
            # The objective returns inf outside the support, which is
            # deliberate - it is how a negative shape parameter is told that
            # the data lie beyond its upper endpoint. The optimizer's internal
            # arithmetic on those values is noisy but harmless, so the warning
            # is suppressed here rather than reaching the caller.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = minimize_scalar(
                    lambda b, xi=xi: gpd_nll((xi, b), y),
                    bounds=(1e-8, 10.0 * max(float(y.mean()), 1e-6)),
                    method="bounded",
                )
            if res.success:
                profile[i] = -res.fun
        return xis, profile

    half_width = float(span)
    inside = np.empty(0)
    for _ in range(7):
        xis, profile = profile_over(half_width)
        inside = xis[profile >= cut]
        if inside.size == 0:  # pragma: no cover - degenerate sample
            return (float("nan"), float("nan"))
        if inside.min() > xis[0] and inside.max() < xis[-1]:
            return (float(inside.min()), float(inside.max()))
        half_width *= 2.0

    warnings.warn(
        f"the {level:.0%} profile interval for xi is wider than the search grid "
        f"(+/-{half_width / 2:g} around xi={fit['xi']:.3f}) and is returned truncated at "
        "its edge; the shape parameter is barely identified from this sample, so the "
        "interval understates the tail rather than bounding it",
        RuntimeWarning,
        stacklevel=2,
    )
    return (float(inside.min()), float(inside.max()))


def return_level(
    xi: float,
    beta: float,
    threshold: float,
    *,
    exceedance_rate: float,
    return_period: float,
) -> float:
    """The level exceeded once per ``return_period``, in the same units as the data.

    With ``zeta`` the probability of exceeding the threshold at all and ``m``
    the return period in observations,

        x_m = u + (beta/xi) [ (m*zeta)^xi - 1 ],     xi != 0
        x_m = u + beta * log(m*zeta),                 xi == 0

    This is the quantity a design standard states, and the reason the tail fit
    exists at all: it extrapolates beyond the observed maximum, which an
    empirical quantile cannot do.
    """
    if not 0.0 < exceedance_rate <= 1.0:
        raise ValueError("exceedance_rate is a probability")
    if return_period <= 0:
        raise ValueError("return_period must be positive")
    if beta <= 0:
        raise ValueError("beta must be positive")

    m_zeta = return_period * exceedance_rate
    if m_zeta <= 1.0:
        raise ValueError(
            f"return period {return_period:g} is shorter than the mean time between "
            "exceedances; the tail model says nothing about it"
        )
    if abs(xi) < 1e-8:
        return float(threshold + beta * np.log(m_zeta))
    return float(threshold + (beta / xi) * (m_zeta**xi - 1.0))
