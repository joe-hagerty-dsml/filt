# Changelog

All notable changes to `filt` are recorded here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0]

### Added
- **`filt.markov`** - Gaussian Markov switching: `MarkovSwitching` with
  `filter`, `smooth`, `viterbi`, `forecast`, `stationary` and
  `expected_duration`; `fit_two_state` by Baum-Welch; `simulate_two_state`
  for validating the estimator against ground truth rather than against
  another implementation.
  - The filtered probability conditions only on the past, so it is safe
    inside a backtest; the smoothed one is not, and the two are kept
    distinct in the API for that reason.
  - EM is initialized by splitting at the median, which breaks the symmetry
    that otherwise leaves the fit with two identical states - the most common
    way it fails without raising.
  - States are ordered by mean, so label switching cannot make two runs
    incomparable, and `converged` is reported separately from the result so
    a fit that merely exhausted its iterations is not mistaken for one that
    converged.
- **`gpd_mle`** - maximum-likelihood GPD fit, with the negative
  log-likelihood returning infinity outside the support rather than a finite
  value the optimizer would happily walk toward.
- **`gpd_profile_interval`** - profile-likelihood interval on the shape
  parameter, by inverting the likelihood-ratio test. A Wald interval assumes
  a quadratic log-likelihood; for the GPD shape it is asymmetric with a
  longer upper arm, so a symmetric interval understates how heavy the tail
  might be - the direction that matters for a reserve or capital number.
- **`return_level`** - the 1-in-N value from a fitted GPD, raising rather
  than extrapolating when the requested return period is shorter than the
  mean time between exceedances.

### Documentation
- User guide sections for `filt.markov` and the EVT additions, with figures
  for the filtered-against-smoothed distinction and for the asymmetry of the
  shape parameter's profile interval.

## [0.2.0]

### Added
- Pluggable array backends (`numpy`, `torch`, `jax`, `cupy`, `dask`) behind one
  operator table, with correctness pinned against NumPy for every backend.
- Explicit `precision` control (`float64` default, `float32` opt-in).
- `filt.parallel`: process pool for task-level work, with per-worker thread
  budgets to prevent BLAS oversubscription.
- Optional `numba` JIT for irreducibly sequential kernels.
- `benchmarks/bench_backends.py` with device-synchronized timings.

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

