# Roadmap

## v0.1 (scaffold)
- [x] `ScenarioSet` contract
- [x] Linear Kalman filter with log-likelihood
- [x] Pinball / CRPS / coverage
- [x] POT, Hill, GPD moment fit
- [x] CUSUM

## v0.2
- [x] Pluggable array backends (numpy, torch, jax, cupy, dask)
- [x] `filt.parallel` with per-worker thread budgets
- [x] CRPS on the order-statistic identity, O(S log S)

## v0.3 (current)
- [x] Two-state Gaussian HMM via EM, with filtered *and* smoothed
      probabilities kept distinct in the API
- [x] GPD maximum likelihood with profile-likelihood confidence intervals
- [x] Return levels, refusing to extrapolate below the mean exceedance time

## v0.4
- [ ] EKF / UKF
- [ ] Particle filter with systematic resampling
- [ ] Spatio-temporal GP kernels (separable + Matern)
- [ ] Hierarchical Panel VARX with Bayesian shrinkage
- [ ] Differentiable filtering on the JAX backend
- [ ] PyPI release

## Deliberately not planned

- **A smoothed regime probability presented as a signal.** `smooth` exists and
  is correct, and it conditions on the whole sample. Anything that feeds a
  backtest gets `filter`.
- **A Wald interval helper for the GPD shape.** It is easy to compute, it is
  what people expect, and it is wrong in the one direction that costs money.
