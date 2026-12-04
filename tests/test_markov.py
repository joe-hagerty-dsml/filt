"""Regime switching, validated by parameter recovery from simulated truth."""

import numpy as np
import pytest

from filt.markov import MarkovSwitching, fit_two_state, simulate_two_state

TRUE_MU = (10.0, 40.0)
TRUE_SIGMA = (2.0, 6.0)
TRUE_STAY = (0.97, 0.93)


def sample(n=4000, seed=0):
    return simulate_two_state(n, TRUE_MU, TRUE_SIGMA, TRUE_STAY, seed=seed)


def test_model_validates_its_inputs():
    with pytest.raises(ValueError, match="same length"):
        MarkovSwitching([0.0, 1.0], [1.0], [[0.9, 0.1], [0.1, 0.9]])
    with pytest.raises(ValueError, match="positive standard deviation"):
        MarkovSwitching([0.0, 1.0], [1.0, 0.0], [[0.9, 0.1], [0.1, 0.9]])
    with pytest.raises(ValueError, match="rows must sum to 1"):
        MarkovSwitching([0.0, 1.0], [1.0, 1.0], [[0.9, 0.2], [0.1, 0.9]])


def test_stationary_distribution_is_invariant():
    m = MarkovSwitching([0.0, 1.0], [1.0, 1.0], [[0.97, 0.03], [0.07, 0.93]])
    pi = m.stationary()
    np.testing.assert_allclose(pi @ m.transition, pi, atol=1e-12)
    assert np.isclose(pi.sum(), 1.0)


def test_expected_duration_matches_the_transition():
    m = MarkovSwitching([0.0, 1.0], [1.0, 1.0], [[0.98, 0.02], [0.10, 0.90]])
    np.testing.assert_allclose(m.expected_duration(), [50.0, 10.0])


def test_filter_probabilities_are_a_distribution():
    y, _ = sample(500)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    out = m.filter(y)
    probs = np.asarray(out["filtered"])
    assert probs.shape == (500, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.isfinite(out["loglik"])


def test_filter_does_not_underflow_on_a_long_series():
    """The unscaled recursion dies well before this length."""
    y, _ = sample(20_000)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    loglik = m.filter(y)["loglik"]
    assert np.isfinite(loglik) and loglik < 0


def test_filter_identifies_the_true_state_most_of_the_time():
    y, states = sample(3000)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    guess = np.asarray(m.filter(y)["filtered"]).argmax(axis=1)
    assert (guess == states).mean() > 0.9


def test_smoothing_beats_filtering_as_it_must():
    """Conditioning on more data cannot do worse - that is why it leaks."""
    y, states = sample(3000)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    filtered = np.asarray(m.filter(y)["filtered"]).argmax(axis=1)
    smoothed = np.asarray(m.smooth(y)["smoothed"]).argmax(axis=1)
    assert (smoothed == states).mean() >= (filtered == states).mean()


def test_pairwise_probabilities_are_consistent_with_the_marginals():
    y, _ = sample(400)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    out = m.smooth(y)
    gamma, xi = np.asarray(out["smoothed"]), np.asarray(out["xi"])
    np.testing.assert_allclose(xi.sum(axis=(1, 2)), 1.0, atol=1e-10)
    np.testing.assert_allclose(xi[5].sum(axis=1), gamma[5], atol=1e-10)


def test_em_recovers_the_simulated_parameters():
    y, _ = sample(6000)
    fit = fit_two_state(y)
    model = fit["model"]
    assert fit["converged"], "EM should converge on a well-separated two-state series"
    np.testing.assert_allclose(model.mu, TRUE_MU, rtol=0.05)
    np.testing.assert_allclose(model.sigma, TRUE_SIGMA, rtol=0.15)
    np.testing.assert_allclose(np.diag(model.transition), TRUE_STAY, atol=0.03)


def test_em_likelihood_is_monotone():
    """Non-decreasing by construction; if it is not, the M step is wrong."""
    y, _ = sample(2000)
    history = fit_two_state(y, max_iter=40, tol=0.0)["history"]
    assert len(history) > 5
    assert np.all(np.diff(history) > -1e-8)


def test_states_are_ordered_so_runs_are_comparable():
    y, _ = sample(3000)
    a = fit_two_state(y, seed=0)["model"]
    b = fit_two_state(y, seed=7)["model"]
    assert a.mu[0] < a.mu[1] and b.mu[0] < b.mu[1]
    np.testing.assert_allclose(a.mu, b.mu, rtol=0.05)


def test_viterbi_path_is_admissible_and_accurate():
    y, states = sample(2000)
    m = MarkovSwitching(TRUE_MU, TRUE_SIGMA, [[0.97, 0.03], [0.07, 0.93]])
    path = m.viterbi(y)
    assert path.shape == states.shape
    assert (path == states).mean() > 0.9


def test_forecast_variance_exceeds_the_within_state_variance():
    """Regime uncertainty is a second source of spread, and must show up."""
    y, _ = sample(2000)
    model = fit_two_state(y)["model"]
    out = model.forecast(y, horizon=20)
    assert out["sd"].shape == (20,)
    assert out["sd"][-1] > model.sigma.min()
    assert np.all(np.diff(out["sd"]) >= -1e-9), "uncertainty should not shrink with horizon"


def test_fit_refuses_a_series_too_short_to_identify_two_states():
    with pytest.raises(ValueError, match="at least ten"):
        fit_two_state(np.arange(5.0))
