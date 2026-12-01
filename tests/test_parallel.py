import pytest

from filt.parallel import default_workers, map_solves


def _square(x):
    return x * x


def test_empty_input():
    assert map_solves(_square, []) == []


def test_serial_and_parallel_agree():
    items = list(range(12))
    assert map_solves(_square, items, n_jobs=1) == [x * x for x in items]
    assert map_solves(_square, items, n_jobs=3) == [x * x for x in items]


def test_single_item_stays_in_process():
    assert map_solves(_square, [7], n_jobs=8) == [49]


def test_worker_count_from_environment(monkeypatch):
    monkeypatch.setenv("FILT_NUM_WORKERS", "3")
    assert default_workers() == 3
    monkeypatch.setenv("FILT_NUM_WORKERS", "0")
    assert default_workers() == 1
    monkeypatch.delenv("FILT_NUM_WORKERS")
    assert default_workers() >= 1


def test_falls_back_to_serial_when_the_pool_cannot_start(monkeypatch):
    """An unusable pool must degrade to serial, not take the run down."""
    import filt.parallel as par

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("no workers here")

    monkeypatch.setattr(par, "ProcessPoolExecutor", Boom)
    with pytest.warns(RuntimeWarning, match="falling back to serial"):
        assert par.map_solves(_square, [1, 2, 3], n_jobs=3) == [1, 4, 9]
