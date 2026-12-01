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
