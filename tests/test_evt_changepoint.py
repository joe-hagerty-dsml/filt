import numpy as np

from filt.changepoint import cusum
from filt.evt import gpd_moment_fit, hill_estimator, peaks_over_threshold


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
