import numpy as np

from filt import KalmanFilter


def test_recovers_constant_signal():
    """A random walk observed with noise should track a constant level."""
    rng = np.random.default_rng(0)
    truth = 7.0
    y = truth + rng.normal(0, 0.5, size=400)
    kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[1e-5]], R=[[0.25]])
    out = kf.filter(y, x0=[0.0], P0=[[1.0]])
    assert abs(out["x"][-1, 0] - truth) < 0.15


def test_innovations_are_zero_mean():
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(0, 1.0, size=500))
    kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[1.0]], R=[[0.5]])
    out = kf.filter(y, x0=[y[0]], P0=[[1.0]])
    innov = out["innovations"][50:, 0]
    assert abs(innov.mean()) < 0.3 * innov.std()


def test_loglik_is_finite_and_prefers_truth():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1.0, size=300)
    good = KalmanFilter([[1.0]], [[1.0]], [[1e-6]], [[1.0]]).filter(y)["loglik"]
    bad = KalmanFilter([[1.0]], [[1.0]], [[1e-6]], [[25.0]]).filter(y)["loglik"]
    assert np.isfinite(good) and good > bad
