# filt

**Filtering, tail risk and proper scoring — the numerical core of the suite.**

[![ci](https://github.com/joe-hagerty-dsml/filt/actions/workflows/ci.yml/badge.svg)](https://github.com/joe-hagerty-dsml/filt/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![code style](https://img.shields.io/badge/style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

`filt` exists so that [`nodal`](https://github.com/joe-hagerty-dsml/nodal),
[`firm`](https://github.com/joe-hagerty-dsml/firm) and [`arb`](https://github.com/joe-hagerty-dsml/arb)
share one implementation of the things that are easy to get subtly wrong:
state-space recursions, extreme-value tails, changepoint statistics, and the
scoring rules used to rank forecasts.

The core depends on NumPy and nothing else. Every accelerator — threaded CPU,
CUDA, XLA, Dask, numba — is an optional extra, and every one is checked
against the NumPy reference in the test suite.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/filt.git          # core
pip install "filt[hpc] @ git+https://github.com/joe-hagerty-dsml/filt.git"   # + accelerators
```

## Quickstart

```python
import numpy as np
from filt import ScenarioSet, crps_ensemble

rng = np.random.default_rng(0)
truth = rng.normal(40, 12, 24)                   # what happened
ensemble = truth + rng.normal(0, 5, (200, 24))   # 200 plausible futures

forecast = ScenarioSet(ensemble, index=np.arange(24), unit="USD/MWh")
print(f"CRPS: {crps_ensemble(truth, forecast.values):.3f} USD/MWh")
```

## Why it exists

Three decisions shape the library:

**Proper scoring, not point error.** Minimizing MAE drives a forecast to the
conditional median and says nothing about spread — which is the information a
dispatch or bidding decision actually consumes. CRPS and pinball loss are the
ranking metrics here; point error is reported but never ranked on.

**Validation against ground truth, not against itself.** Numerical code is
easy to make plausibly wrong. Where a closed form exists the tests assert
against it; where one does not, they simulate from known parameters and
require recovery. Agreement with a previous version of the same code is not
validation.

**Algorithm before hardware.** The CRPS spread term is a double sum over
ensemble members, but for a sorted ensemble it collapses to a weighted sum of
order statistics:

| CRPS, S scenarios × T periods | pairwise | sorted | |
|---|---|---|---|
| 512 × 744 | 445 ms | 6.9 ms | **65×** |
| 4096 × 168 | 7066 ms | 10.3 ms | **688×** |

A GPU adds 19× on top of the slow formulation and ~3× on the fast one, because
at 10 ms there is nothing left to parallelize. Both forms ship, and the
pairwise one is what the default is verified against. Full measurements in
[docs/backends.md](docs/backends.md).

## Two places the easy answer is the wrong one

**Filtered, not smoothed.** `filt.markov` fits a Gaussian regime-switching
model and returns both. They are not interchangeable: `filter` conditions
only on the past, so it can be produced in real time and used inside a
backtest; `smooth` conditions on the whole sample, which makes it a better
description of what happened and unusable as a signal. Substituting the
smoothed series into a backtest leaks the future and quietly inflates every
score downstream.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/markov-regimes-dark.svg">
  <img alt="Three stacked panels: a simulated two-regime series with the true high-regime spans shaded, the filtered probability of the high regime showing ragged edges and brief false alarms, and the smoothed probability, which is visibly cleaner." src="docs/figures/markov-regimes-light.svg">
</picture>

The smoothed panel is cleaner, which is exactly why it is tempting.

**Profile, not Wald.** The GPD shape parameter decides how heavy a tail is,
and it is estimated from the handful of observations above the threshold. A
Wald interval assumes the log-likelihood is quadratic near its maximum; for
this parameter it is skewed, because a finite sample rules out a *heavier*
tail less sharply than a lighter one. `gpd_profile_interval` inverts the
likelihood-ratio test instead.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/profile-likelihood-dark.svg">
  <img alt="Profile log-likelihood against the GPD shape parameter, with a horizontal cut at the chi-squared threshold. The profile interval extends further above the maximum-likelihood estimate than below it, and a symmetric Wald interval overlaid for comparison sits below it at both ends." src="docs/figures/profile-likelihood-light.svg">
</picture>

On the 180 exceedances plotted, the profile interval's upper arm is 1.37
times its lower, and the Wald interval sits below it at both ends. A
symmetric interval understates how heavy the tail might be — the one
direction that costs money when the number feeds a reserve or a capital
requirement.

## Documentation

| Document | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first result, five-minute tour |
| [User guide](docs/user-guide.md) | Every public API, with failure modes |
| [Mathematical reference](docs/theory.md) | Full derivations, with figures regenerated from [`docs/figures/make_figures.py`](docs/figures/make_figures.py) |
| [Backends and performance](docs/backends.md) | CPU, GPU and cluster execution, measured |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries and design rationale |
| [Acceptance tests](docs/uat.md) | Scenarios traced to automated tests |
| [Development lifecycle](docs/sdlc.md) | Branching, verification, release policy |
| [Roadmap](docs/ROADMAP.md) | What is planned and in what order |
| [Contributing](CONTRIBUTING.md) | Development setup and the three gates |
| [Changelog](CHANGELOG.md) | Version history |

Runnable: [`01_tour.ipynb`](examples/notebooks/01_tour.ipynb)

## The suite

Four libraries that compose, plus two that feed them:

```
        filt ──────────────┬──────────────┐
   (numerics, backends)    │              │
                        nodal           firm
                   (price scenarios) (generation scenarios)
                           └──────┬───────┘
                                  ▼
                                 arb
                        (storage dispatch)

        hzrd ─────────────▶ rsk
   (hazard indices)    (asset & portfolio risk)
```

| Repository | Role |
|---|---|
| [`filt`](https://github.com/joe-hagerty-dsml/filt) | state-space filtering, scoring rules, tail estimation, array backends |
| [`nodal`](https://github.com/joe-hagerty-dsml/nodal) | multi-ISO price forecasting and benchmark harness |
| [`firm`](https://github.com/joe-hagerty-dsml/firm) | coherent probabilistic renewable generation forecasting |
| [`arb`](https://github.com/joe-hagerty-dsml/arb) | degradation-aware battery dispatch and capture-rate backtests |
| [`hzrd`](https://github.com/joe-hagerty-dsml/hzrd) | physics-first spatio-temporal hazard modeling |
| [`rsk`](https://github.com/joe-hagerty-dsml/rsk) | actuarial risk, capital and allocation for energy assets |

## License

MIT — see [LICENSE](LICENSE).
