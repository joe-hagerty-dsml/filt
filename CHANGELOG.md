# Changelog

All notable changes to `filt` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0]

### Added
- Pluggable array backends (`numpy`, `torch`, `jax`, `cupy`, `dask`) behind one
  operator table, with correctness pinned against NumPy for every backend.
- Explicit `precision` control (`float64` default, `float32` opt-in).
- `filt.parallel`: process pool for task-level work, with per-worker thread
  budgets to prevent BLAS oversubscription.
- Optional `numba` JIT for irreducibly sequential kernels.
- `benchmarks/bench_backends.py` with device-synchronised timings.

### Changed
- `crps_ensemble` defaults to the order-statistic identity, reducing the
  spread term from O(S^2) to O(S log S). The pairwise form remains available
  as `method="pairwise"` and is what the fast path is validated against.
- `cusum` estimates in-control parameters from a burn-in window rather than
  the whole sample.
- `to_numpy` converts foreign arrays after a backend context switch.

## [0.1.0]

### Added
- `ScenarioSet` interchange contract.
- Linear Gaussian Kalman filter with log-likelihood.
- Pinball loss, CRPS, interval coverage.
- Peaks-over-threshold, Hill estimator, GPD moment fit.
- CUSUM changepoint detection.

