"""Regressions for defects that passed the rest of the suite."""

import warnings

import numpy as np
import pytest

from filt import ScenarioSet
from filt.evt import gpd_profile_interval
from filt.kalman import KalmanFilter
from filt.markov import fit_two_state


# ======================================================================
# EM initialization
# ======================================================================
def test_a_tied_median_does_not_produce_a_model_made_of_nan():
    """More than half the mass at the median leaves the upper split empty.

    The mean of an empty slice is nan, and nan passes every downstream guard:
    ``MarkovSwitching`` checks ``sigma <= 0``, and ``nan <= 0`` is False. The
    fit returned a model whose every parameter was nan, with
    ``converged=True`` beside it. A price pinned at a cap or floor, or a
    zero-filled curtailment record, is exactly this shape.
    """
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(60), rng.normal(50.0, 5.0, 40)]
    out = fit_two_state(y)
    model = out["model"]
    assert np.isfinite(model.mu).all()
    assert np.isfinite(model.sigma).all()
    assert (model.sigma > 0).all()
    assert np.isfinite(out["loglik"])
    # The two states should still be the two things in the data.
    assert model.mu[0] < 10.0 < model.mu[1]


def test_a_constant_series_is_rejected_rather_than_fitted():
    with pytest.raises(ValueError, match="constant"):
        fit_two_state(np.full(50, 7.0))


def test_a_mostly_constant_series_still_fits():
    """Degenerate but not constant: 90% at one value, 10% elsewhere."""
    y = np.r_[np.full(90, 3.0), np.full(10, 9.0)]
    out = fit_two_state(y)
    assert np.isfinite(out["model"].mu).all()


# ======================================================================
# tail intervals
# ======================================================================
def test_profile_interval_does_not_silently_truncate_to_its_grid():
    """A grid-edge answer is a narrower interval arrived at silently.

    The span was fixed at +/-0.6 around the MLE, so an interval wider than
    that came back clipped to the edge - understating how heavy the tail
    might be, which is the direction the docstring says matters.
    """
    rng = np.random.default_rng(1)
    exceedances = rng.pareto(1.5, 40) + 0.01
    wide = gpd_profile_interval(exceedances, span=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        narrow = gpd_profile_interval(exceedances, span=0.02)
    # A tiny starting span must expand to the same answer, not report itself.
    assert narrow[0] == pytest.approx(wide[0], abs=0.05)
    assert narrow[1] == pytest.approx(wide[1], abs=0.05)
    assert wide[1] - wide[0] > 0.04


def test_profile_interval_warns_when_it_cannot_contain_the_interval():
    """Six draws from a heavy tail barely identify the shape at all.

    Seven doublings of a 1e-3 span reach 0.064, which is nowhere near enough
    here - so the result is still a grid-edge answer, and the point is that
    it now says so instead of being returned as an interval.
    """
    rng = np.random.default_rng(0)
    with pytest.warns(RuntimeWarning, match="wider than the search grid"):
        lo, hi = gpd_profile_interval(rng.pareto(1.1, 6) + 0.01, span=1e-3)
    assert hi > lo


def test_profile_interval_returns_nan_on_a_sample_it_cannot_profile():
    """Better than an interval that came from nowhere."""
    rng = np.random.default_rng(2)
    lo, hi = gpd_profile_interval(rng.pareto(1.1, 6) + 0.01, span=0.05)
    assert np.isnan(lo) and np.isnan(hi)


def test_profile_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(3)
    exceedances = rng.pareto(2.0, 60) + 0.01
    from filt.evt import gpd_mle

    lo, hi = gpd_profile_interval(exceedances)
    assert lo <= gpd_mle(exceedances)["xi"] <= hi


def test_profile_interval_rejects_a_non_positive_span():
    with pytest.raises(ValueError, match="span must be positive"):
        gpd_profile_interval(np.random.default_rng(4).pareto(2.0, 30) + 0.01, span=0.0)


# ======================================================================
# shape validation
# ======================================================================
def test_kalman_rejects_an_observation_covariance_of_the_wrong_shape():
    """H's row count sets the observation dimension, and R has to match it.

    Unchecked, a mismatched R propagated into the innovation covariance and
    produced a filter that ran to completion and returned nonsense.
    """
    F = np.eye(2)
    H = np.array([[1.0, 0.0], [0.0, 1.0]])
    Q = np.eye(2) * 0.1
    with pytest.raises(ValueError, match=r"R must be \(2, 2\)"):
        KalmanFilter(F=F, H=H, Q=Q, R=np.array([[1.0]]))
    assert KalmanFilter(F=F, H=H, Q=Q, R=np.eye(2)).R.shape == (2, 2)


def test_scenario_set_coerces_sequences_rather_than_failing_on_ndim():
    """A list of lists is the obvious thing to pass.

    Without coercion the shape checks tripped over ``.ndim`` and raised
    ``AttributeError`` instead of saying what was wrong.
    """
    scenarios = ScenarioSet([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0, 1, 2], "MW")
    assert scenarios.values.shape == (2, 3)
    assert scenarios.n_scenarios == 2 and scenarios.n_periods == 3
    with pytest.raises(ValueError, match="2-D"):
        ScenarioSet([1.0, 2.0, 3.0], [0, 1, 2], "MW")
