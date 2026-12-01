import numpy as np

from filt.scoring import coverage, crps_ensemble, pinball_loss


def test_pinball_is_asymmetric():
    y = np.array([10.0])
    over = pinball_loss(y, np.array([12.0]), q=0.9)
    under = pinball_loss(y, np.array([8.0]), q=0.9)
    assert under > over  # a high quantile should be punished for under-shooting


def test_crps_single_member_equals_mae():
    y = np.array([1.0, 2.0, 3.0])
    ens = np.array([[1.5, 1.5, 1.5]])
    assert abs(crps_ensemble(y, ens) - np.mean(np.abs(y - 1.5))) < 1e-12


def test_crps_rewards_sharp_calibrated_ensemble():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, size=200)
    sharp = rng.normal(0, 1, size=(100, 200))
    diffuse = rng.normal(0, 5, size=(100, 200))
    assert crps_ensemble(y, sharp) < crps_ensemble(y, diffuse)


def test_coverage():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    assert coverage(y, np.zeros(4), np.full(4, 5.0)) == 0.75


def test_sorted_and_pairwise_agree():
    """The O(S log S) identity must reproduce the O(S^2) double sum exactly."""
    rng = np.random.default_rng(5)
    y = rng.normal(0, 1, 40)
    ens = rng.normal(0, 1, (73, 40))
    fast = crps_ensemble(y, ens, method="sorted")
    slow = crps_ensemble(y, ens, method="pairwise")
    assert abs(fast - slow) < 1e-12


def test_rejects_unknown_method():
    import pytest

    with pytest.raises(ValueError, match="method must be"):
        crps_ensemble(np.zeros(4), np.zeros((3, 4)), method="magic")


def test_single_member_still_equals_mae_under_sorted():
    y = np.array([1.0, 2.0, 3.0])
    assert abs(crps_ensemble(y, np.array([[1.5, 1.5, 1.5]])) - np.mean(np.abs(y - 1.5))) < 1e-12
