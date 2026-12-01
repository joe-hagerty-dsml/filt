import numpy as np
import pytest

from filt import ScenarioSet


def test_shape_validation():
    with pytest.raises(ValueError):
        ScenarioSet(np.zeros(5), np.arange(5), "USD/MWh")
    with pytest.raises(ValueError):
        ScenarioSet(np.zeros((3, 5)), np.arange(4), "USD/MWh")
    with pytest.raises(ValueError):
        ScenarioSet(np.zeros((3, 5)), np.arange(5), "")


def test_summaries():
    s = ScenarioSet(np.array([[1.0, 2.0], [3.0, 4.0]]), np.arange(2), "MW")
    assert s.n_scenarios == 2 and s.n_periods == 2
    np.testing.assert_allclose(s.mean(), [2.0, 3.0])
    np.testing.assert_allclose(s.quantile(0.5), [2.0, 3.0])


def test_from_path_roundtrip():
    s = ScenarioSet.from_path(np.array([5.0, 6.0]), np.arange(2), "MW", model="naive")
    assert s.n_scenarios == 1
    assert s.meta["model"] == "naive"
    np.testing.assert_allclose(s.deterministic(), [5.0, 6.0])
