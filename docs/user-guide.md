# User guide

Every public API in `filt`, with a worked example and the failure modes worth
knowing. Mathematical detail lives in [theory.md](theory.md); this document is
about using the library correctly.

---

## 1. `ScenarioSet` — the interchange contract

An equally-weighted ensemble over a shared time index, carrying its unit.

```python
from filt import ScenarioSet
import numpy as np

s = ScenarioSet(
    values=np.random.default_rng(0).normal(40, 10, (500, 24)),  # (scenarios, periods)
    index=np.arange(24),
    unit="USD/MWh",
    meta={"model": "regime_switching", "iso": "ERCOT", "vintage": "2026-01-01"},
)

s.n_scenarios      # 500
s.mean()           # (24,) ensemble mean
s.quantile([0.1, 0.9])   # (2, 24)
s.deterministic()  # single path, for point-forecast workflows
```

**Validated at construction**, because a malformed ensemble is cheap to catch
here and expensive to debug three libraries downstream:

| Condition | Result |
|---|---|
| `values` not 2-D | `ValueError` |
| `index` length ≠ `n_periods` | `ValueError` |
| `unit` empty | `ValueError` |

**Why the unit is mandatory.** The expensive mistake in energy modelling is
passing MW where USD/MWh is expected: dimensionally wrong, numerically
plausible, invisible downstream. Consumers check it (`arb` refuses a
non-price `ScenarioSet`), which only works if it is always populated.

Wrap a single deterministic path with `ScenarioSet.from_path(...)`.

---

## 2. `KalmanFilter` — linear Gaussian filtering

```python
from filt import KalmanFilter

# local level model: random-walk state, noisy observation
kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[0.01]], R=[[0.25]])
out = kf.filter(y, x0=[0.0], P0=[[1.0]])

out["x"]            # (T, n) filtered means
out["P"]            # (T, n, n) filtered covariances
out["innovations"]  # (T, m) one-step prediction errors
out["loglik"]       # scalar Gaussian log-likelihood
```

**Fitting parameters.** `loglik` is the exact likelihood, so $Q$ and $R$ can
be fitted by any optimiser:

```python
from scipy.optimize import minimize

def nll(theta):
    q, r = np.exp(theta)                      # positivity by parameterisation
    return -KalmanFilter([[1.0]], [[1.0]], [[q]], [[r]]).filter(y)["loglik"]

q_hat, r_hat = np.exp(minimize(nll, x0=[np.log(0.01), np.log(0.25)]).x)
```

**Diagnostics.** Under a correct model the innovations are zero-mean and
serially uncorrelated. Non-zero mean means a missing trend or level; residual
autocorrelation means the state dimension is too small.

**Failure modes.** `F` must be square; `Q` must match the state dimension;
`H` must have one column per state. All three raise at construction. A
singular $S_t$ raises from the inverse — usually a sign that `R` is zero in a
dimension with no observation noise.

---

## 3. `filt.scoring` — proper scoring rules

```python
from filt.scoring import crps_ensemble, pinball_loss, coverage

crps_ensemble(truth, ensemble)                      # (n_scenarios, n_periods)
pinball_loss(truth, np.quantile(ensemble, 0.9, axis=0), q=0.9)
coverage(truth, lower=np.quantile(ensemble, 0.05, axis=0),
                upper=np.quantile(ensemble, 0.95, axis=0))
```

### Choosing a method

```python
crps_ensemble(truth, ensemble)                     # sorted, O(S log S) — default
crps_ensemble(truth, ensemble, method="pairwise")  # O(S^2) reference
crps_ensemble(truth, ensemble, method="pairwise", chunk=64)  # bounded memory
```

The default is 65–688× faster and agrees with the reference to $10^{-12}$.
Use `pairwise` only to verify, or when you want the chunked memory profile.

### Interpreting the numbers

- **CRPS** is in forecast units, reduces to MAE for a single member, and
  rewards sharpness as well as accuracy. This is the number to rank on.
- **Pinball at 10/90** exposes tail behaviour that a mean-centred score hides.
  Dispatch and bidding live in the tails.
- **Coverage** is a calibration check, not a score — a very wide interval has
  perfect coverage and no value. Always read it next to CRPS.

---

## 4. `filt.evt` — tail estimation

```python
from filt.evt import peaks_over_threshold, hill_estimator, gpd_moment_fit

u = np.quantile(prices, 0.98)
exceed = peaks_over_threshold(prices, threshold=u)
xi, beta = gpd_moment_fit(exceed)       # shape, scale
alpha = hill_estimator(prices, k=500)   # tail index, xi = 1/alpha
```

**Choosing the threshold** is the hard part, and no estimator can do it for
you. The standard approach is a mean-residual-life plot: $\hat\xi$ should be
roughly stable above a good $u$. Too low contaminates the tail with the body;
too high leaves too few exceedances.

**Choosing `k`** for Hill is the same trade in another guise. Plot
$\hat\alpha$ against $k$ and read off the stable region.

The moment estimator requires finite variance ($\xi < 1/2$) and is less
efficient than maximum likelihood, which lands in v0.2.

---

## 5. `filt.changepoint` — CUSUM

```python
from filt.changepoint import cusum

hits = cusum(series, threshold=5.0, drift=0.5)        # burn-in estimated
hits = cusum(series, threshold=5.0, drift=0.5,
             target=0.0, sd=1.0)                      # known in-control state
```

**Always pass `drift`.** With `drift=0` the statistic is a reflected random
walk whose maximum grows like $\sqrt{T}$, so it will eventually cross any
threshold on noise alone. The convention is half the shift you want to catch.

**In-control parameters come from a burn-in window** (10% of the series by
default), not the whole sample. Standardising against the full sample makes a
series that shifts upward look as though it *started* low, and the detector
fires at $t\approx0$.

This kernel is JIT-compiled when numba is installed (62× at $10^6$ samples)
and interpreted otherwise, with both paths tested to agree.

---

## 6. `filt.backend` — where the computation runs

```python
from filt import backend as bk

bk.available_backends()                      # what this machine supports
bk.set_backend("torch", device="cuda")       # process-wide
with bk.use_backend("cupy"):                 # scoped
    ...
bk.set_backend("cupy", precision="float32")  # explicit precision trade
```

Covered in depth in [backends.md](backends.md). Two rules:

1. **Results come back as NumPy.** You never have to manage device transfers.
2. **Precision is never traded silently.** `float64` is the default, and
   `float32` must be asked for by name.

---

## 7. `filt.parallel` — independent tasks across cores

```python
from filt.parallel import map_solves

results = map_solves(expensive_function, items, n_jobs=8)
```

For work the array backends cannot help with: many independent, single-threaded
tasks that hold the GIL — solver calls, evaluation folds, per-site fits.

**`threads_per_worker` defaults to 1, and should usually stay there.** Each
worker otherwise starts a BLAS pool sized to the whole machine. Measured on 16
cores with 12 BLAS-heavy tasks:

| configuration | time | vs serial |
|---|---|---|
| serial | 0.73 s | 1.00× |
| 12 workers × 16 threads | 1.05 s | **0.70× — slower than serial** |
| 12 workers × 1 thread | 0.56 s | 1.32× |

`fn` and its arguments must be picklable, so pass module-level functions
rather than closures or lambdas. If a pool cannot start — a REPL, a
restricted sandbox, a frozen binary — execution falls back to serial with a
warning rather than failing.

---

## Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| CRPS looks impossibly good | Ensemble contains the realisation | Check your split for leakage |
| `cusum` fires immediately | In-control mean taken from the whole sample | Use the burn-in default, or pass `target`/`sd` |
| `cusum` fires constantly | `drift=0` | Set `drift ≈ δ/2` |
| GPU slower than CPU | float64 on a consumer card | `precision="float32"`, or stay on CPU |
| Parallel slower than serial | BLAS oversubscription | Leave `threads_per_worker=1` |
| `TypeError` on a backend array | Array outlived its context | `bk.to_numpy(x)` handles it |
