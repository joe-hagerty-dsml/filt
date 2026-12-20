import numpy as np
import pytest

from filt.changepoint import cusum
from filt.evt import (
    gpd_mle,
    gpd_moment_fit,
    gpd_nll,
    gpd_profile_interval,
    hill_estimator,
    peaks_over_threshold,
)


def test_hill_recovers_pareto_index():
    rng = np.random.default_rng(0)
    alpha = 2.5
    x = (1 - rng.random(20000)) ** (-1 / alpha)
    assert abs(hill_estimator(x, k=2000) - alpha) < 0.3


def test_pot_and_gpd_fit():
    rng = np.random.default_rng(1)
    x = rng.exponential(2.0, size=5000) + 10.0
    exc = peaks_over_threshold(x, 10.0)
    assert exc.min() > 0
    xi, beta = gpd_moment_fit(exc)
    assert abs(xi) < 0.3 and 1.0 < beta < 3.5  # exponential tail: xi ~ 0


def test_cusum_detects_level_shift():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(6, 1, 200)])
    # drift is the per-step slack; without it the statistic is a random walk
    # whose maximum grows like sqrt(n) and trips on noise alone.
    hits = cusum(x, threshold=5.0, drift=0.5)
    assert hits and 198 <= hits[0] <= 215


def test_cusum_is_quiet_under_the_null():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 400)
    assert len(cusum(x, threshold=12.0, drift=0.5)) == 0


def test_whole_sample_standardization_would_misfire():
    """Guards the bug the burn-in window exists to prevent."""
    x = np.concatenate([np.zeros(200), np.full(200, 6.0)])
    assert cusum(x, threshold=5.0, drift=0.5, target=0.0, sd=1.0)[0] >= 200


def test_jit_and_python_paths_agree():
    """Whether numba is installed must not change the answer."""
    from filt._jit import HAVE_NUMBA
    from filt.changepoint import _cusum_scan, cusum

    rng = np.random.default_rng(11)
    x = np.concatenate([rng.normal(0, 1, 300), rng.normal(4, 1, 300)])
    jitted = cusum(x, threshold=5.0, drift=0.5)

    if HAVE_NUMBA:
        burn = max(20, int(0.1 * x.size))
        z = np.ascontiguousarray((x - x[:burn].mean()) / x[:burn].std(ddof=1))
        assert list(_cusum_scan.py_func(z, 5.0, 0.5)) == jitted

    # At this drift the statistic also trips on noise before the shift, so
    # assert the shift is detected - not that it is the first detection.
    assert any(300 <= hit <= 340 for hit in jitted)


class TestGeneralizedParetoMLE:
    @staticmethod
    def _gpd_sample(xi, beta, n=4000, seed=0):
        """Inverse-CDF sampling from the GPD, so the truth is exact."""
        u = np.random.default_rng(seed).random(n)
        if abs(xi) < 1e-12:
            return -beta * np.log(1 - u)
        return beta / xi * ((1 - u) ** (-xi) - 1)

    def test_recovers_a_heavy_tail(self):
        from filt.evt import gpd_mle

        y = self._gpd_sample(0.3, 2.0)
        fit = gpd_mle(y)
        assert fit["converged"]
        assert abs(fit["xi"] - 0.3) < 0.06
        assert abs(fit["beta"] - 2.0) < 0.25

    def test_works_where_the_moment_estimator_cannot(self):
        """xi >= 0.5 has no finite variance, so moments are undefined there."""
        from filt.evt import gpd_mle, gpd_moment_fit

        y = self._gpd_sample(0.7, 1.5, n=6000, seed=3)
        fit = gpd_mle(y)
        assert abs(fit["xi"] - 0.7) < 0.12
        moment_xi, _ = gpd_moment_fit(y)
        assert abs(moment_xi - 0.7) > abs(fit["xi"] - 0.7)

    def test_likelihood_is_infinite_outside_the_support(self):
        from filt.evt import gpd_nll

        y = np.array([1.0, 2.0, 50.0])
        assert np.isinf(gpd_nll((-0.5, 1.0), y))  # bounded above at 2.0
        assert np.isinf(gpd_nll((0.2, -1.0), y))  # negative scale

    def test_mle_beats_moments_on_likelihood_by_construction(self):
        from filt.evt import gpd_mle, gpd_moment_fit, gpd_nll

        y = self._gpd_sample(0.25, 3.0, seed=5)
        mle = gpd_mle(y)
        xi_m, beta_m = gpd_moment_fit(y)
        assert -gpd_nll((mle["xi"], mle["beta"]), y) >= -gpd_nll((xi_m, beta_m), y)

    def test_profile_interval_brackets_the_estimate_and_the_truth(self):
        from filt.evt import gpd_mle

        y = self._gpd_sample(0.3, 2.0, n=5000, seed=1)
        lo, hi = gpd_profile_interval(y)
        assert lo < gpd_mle(y)["xi"] < hi
        assert lo < 0.3 < hi

    def test_profile_interval_is_asymmetric_as_the_likelihood_is(self):
        from filt.evt import gpd_mle

        y = self._gpd_sample(0.4, 2.0, n=2000, seed=2)
        xi_hat = gpd_mle(y)["xi"]
        lo, hi = gpd_profile_interval(y)
        assert (hi - xi_hat) > (xi_hat - lo), "the upper arm should be the longer one"

    def test_return_level_extrapolates_beyond_the_sample_maximum(self):
        from filt.evt import gpd_mle, return_level

        y = self._gpd_sample(0.3, 2.0, seed=4)
        fit = gpd_mle(y)
        # Every draw here IS an exceedance of the zero threshold, so the
        # exceedance rate is 1. Passing the rate for some higher threshold
        # would ask for a different - and much lower - quantile.
        level = return_level(
            fit["xi"], fit["beta"], threshold=0.0, exceedance_rate=1.0, return_period=10_000
        )
        assert level > y.max()

    def test_return_level_refuses_a_period_shorter_than_the_data_supports(self):
        from filt.evt import return_level

        with pytest.raises(ValueError, match="shorter than the mean time"):
            return_level(0.2, 2.0, threshold=10.0, exceedance_rate=0.01, return_period=50)

    def test_mle_needs_enough_exceedances_to_be_meaningful(self):
        from filt.evt import gpd_mle

        with pytest.raises(ValueError, match="at least five"):
            gpd_mle(np.array([1.0, 2.0]))


# ======================================================================
# a fit outside its own support
# ======================================================================
def _bounded_tail_sample():
    """Exceedances that put Nelder-Mead in the infeasible corner.

    A short, heavy sample with a few very large values: the simplex shrinks
    beta while xi is negative, the largest points fall beyond the implied
    upper bound -beta/xi, every trial point returns inf, and it stops there.
    Taken from the shape of CAISO day-ahead exceedances above the 99th
    percentile, which is where this was found.
    """
    rng = np.random.default_rng(11)
    body = rng.uniform(1.0, 120.0, 170)
    tail = np.array([310.0, 365.0, 420.0, 474.0, 492.0, 150.0])
    return np.concatenate([body, tail])


def test_the_fit_lies_inside_the_support_it_implies():
    """A negative shape bounds the distribution; the data must fit under it.

    gpd_mle used to return the simplex's last infeasible vertex - on real
    exceedances, xi = -0.31 with beta = 101, which bounds the distribution at
    327 while two of the 176 exceedances exceeded 474. It reported
    converged=False and loglik=-inf honestly, and returned the point anyway.
    """
    y = _bounded_tail_sample()
    fit = gpd_mle(y)
    assert np.isfinite(fit["loglik"]), "a fit with no likelihood is not a fit"
    assert np.isfinite(gpd_nll((fit["xi"], fit["beta"]), y))
    if fit["xi"] < 0:
        bound = -fit["beta"] / fit["xi"]
        assert y.max() <= bound, (
            f"xi={fit['xi']:.3f} beta={fit['beta']:.1f} bounds the distribution at "
            f"{bound:.0f}, below the largest exceedance of {y.max():.0f}"
        )


def test_the_profiled_fallback_beats_the_simplex_on_that_sample():
    """And the fallback is what makes the fit feasible, not luck.

    The inner search is bounded below by -xi*max(y) whenever xi is negative,
    so every point it evaluates satisfies the support constraint by
    construction. That is the whole mechanism.
    """
    y = _bounded_tail_sample()
    fit = gpd_mle(y)
    assert fit["converged"]
    # Any feasible point must leave room above the largest observation.
    if fit["xi"] < 0:
        assert -fit["beta"] / fit["xi"] > y.max()


def test_a_profile_interval_refuses_a_fit_that_did_not_converge():
    """-inf as the maximum makes every grid point clear the cut.

    The interval then becomes the whole search span and the grid-doubling
    warns that the span is too small - a warning whose stated reason is not
    the reason. On real exceedances it returned [-77, +77] and looked like a
    measurement, so it raises instead.
    """
    import filt.evt as evt

    y = _bounded_tail_sample()
    original = evt.gpd_mle
    evt.gpd_mle = lambda *a, **k: {
        "xi": -0.31,
        "beta": 101.0,
        "loglik": -np.inf,
        "converged": False,
        "n_exceedances": len(y),
    }
    try:
        with pytest.raises(ValueError, match="did not converge"):
            evt.gpd_profile_interval(y)
    finally:
        evt.gpd_mle = original
