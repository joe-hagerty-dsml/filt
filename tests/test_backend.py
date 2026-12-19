"""Every backend must agree with NumPy, to float64 tolerance.

The fast path is never trusted blindly: these tests parametrize over whatever
backends are installed, so a GPU or XLA result that drifts from the reference
fails the build rather than silently producing different numbers.
"""

import numpy as np
import pytest

from filt import backend as bk
from filt.kalman import KalmanFilter
from filt.scoring import coverage, crps_ensemble, pinball_loss

BACKENDS = bk.available_backends()

# An empty parametrize list collects nothing and reports nothing. Every test
# below that compares a backend against numpy is parametrized over this, and
# with only numpy installed - which is what `pip install -e ".[dev]"` gives,
# and what CI ran for the whole of 0.1 to 0.3 - they collected zero cases and
# passed in silence. The suite looked like it covered five backends and
# covered one.
#
# A placeholder with an explicit skip mark makes the absence land in the
# summary as "skipped: no accelerated backend", which is a sentence someone
# reads, rather than as nothing at all.
_OTHER_NAMES = [b for b in BACKENDS if b != "numpy"]
OTHERS = _OTHER_NAMES or [
    pytest.param(
        "none",
        marks=pytest.mark.skip(
            reason="no accelerated backend installed; "
            "pip install -e '.[torch]' to run the agreement tests"
        ),
    )
]


def test_the_agreement_tests_are_not_silently_empty():
    """The absence of an accelerated backend has to be visible.

    Not a failure - a laptop with numpy alone is a supported configuration and
    this suite must pass there. What it must not do is pass while reporting
    that it checked backend agreement, so the condition is asserted as a fact
    about the collection and the skip markers carry it into the summary.
    """
    assert "numpy" in BACKENDS
    if not _OTHER_NAMES:
        assert len(OTHERS) == 1, "the placeholder must keep the skip visible"
    else:
        assert all(isinstance(o, str) for o in OTHERS)


def test_numpy_is_always_available():
    assert "numpy" in BACKENDS
    assert bk.current().name == "numpy"


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        bk.get_backend("quantum")


def test_use_backend_restores_previous():
    before = bk.current().name
    with bk.use_backend("numpy"):
        pass
    assert bk.current().name == before


def test_numpy_backend_rejects_device():
    with pytest.raises(ValueError):
        bk.get_backend("numpy", device="cuda")


def test_to_numpy_is_idempotent_on_ndarray():
    a = np.arange(4.0)
    assert bk.to_numpy(a) is a


@pytest.mark.parametrize("name", OTHERS)
def test_scoring_matches_numpy(name):
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 64)
    ens = rng.normal(0, 1, (48, 64))
    ref_crps = crps_ensemble(y, ens)
    ref_pin = pinball_loss(y, np.quantile(ens, 0.9, axis=0), 0.9)
    with bk.use_backend(name):
        assert abs(crps_ensemble(y, ens) - ref_crps) < 1e-10
        assert abs(pinball_loss(y, np.quantile(ens, 0.9, axis=0), 0.9) - ref_pin) < 1e-10


@pytest.mark.parametrize("name", OTHERS)
def test_kalman_matches_numpy(name):
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(0, 1.0, 120))
    kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[0.1]], R=[[0.5]])
    ref = kf.filter(y, x0=[0.0], P0=[[1.0]])
    with bk.use_backend(name):
        got = kf.filter(y, x0=[0.0], P0=[[1.0]])
    np.testing.assert_allclose(got["x"], ref["x"], rtol=1e-9, atol=1e-9)
    assert abs(got["loglik"] - ref["loglik"]) < 1e-6


@pytest.mark.parametrize("name", BACKENDS)
def test_chunked_crps_matches_unchunked(name):
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, 32)
    ens = rng.normal(0, 1, (40, 32))
    with bk.use_backend(name):
        assert abs(crps_ensemble(y, ens, chunk=7) - crps_ensemble(y, ens)) < 1e-10


@pytest.mark.parametrize("name", BACKENDS)
def test_coverage_backend_agnostic(name):
    y = np.array([1.0, 2.0, 3.0, 10.0])
    with bk.use_backend(name):
        assert coverage(y, np.zeros(4), np.full(4, 5.0)) == 0.75


def test_gpu_flag_reflects_device():
    assert bk.get_backend("numpy").is_gpu is False


def test_precision_must_be_valid():
    with pytest.raises(ValueError, match="precision must be"):
        bk.get_backend("numpy", precision="float16")


@pytest.mark.parametrize("name", BACKENDS)
def test_float32_is_opt_in_and_reported(name):
    assert bk.get_backend(name).is_fp32 is False
    b32 = bk.get_backend(name, precision="float32")
    assert b32.is_fp32 is True
    assert bk.to_numpy(b32.asarray([1.0, 2.0])).dtype == np.float32


@pytest.mark.parametrize("name", BACKENDS)
def test_float32_still_approximates_the_reference(name):
    """Single precision trades accuracy for speed - but not correctness."""
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, 48)
    ens = rng.normal(0, 1, (64, 48))
    ref = crps_ensemble(y, ens)
    with bk.use_backend(name, precision="float32"):
        assert abs(crps_ensemble(y, ens) - ref) < 1e-5


@pytest.mark.parametrize("name", OTHERS)
def test_to_numpy_handles_foreign_arrays_after_a_context_switch(name):
    """A GPU array outliving its context must still convert cleanly."""
    with bk.use_backend(name) as be:
        arr = be.asarray([1.0, 2.0, 3.0])
    # context is numpy again, but the array is not
    np.testing.assert_allclose(bk.to_numpy(arr), [1.0, 2.0, 3.0])
