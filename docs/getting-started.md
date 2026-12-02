# Getting started

Five minutes from install to a scored probabilistic forecast.

## Install

```bash
pip install git+https://github.com/joe-hagerty-dsml/filt.git
```

For development, or to run the test suite:

```bash
git clone https://github.com/joe-hagerty-dsml/filt.git
cd filt
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

`filt` requires Python 3.11+ and NumPy. Nothing else is mandatory — every
accelerator is an optional extra:

| Extra | Install | Adds |
|---|---|---|
| `torch` | `pip install "filt[torch]"` | Threaded CPU, CUDA, ROCm, MPS |
| `cuda` | `pip install "filt[cuda]"` | NVIDIA GPU via CuPy |
| `jax` | `pip install "filt[jax]"` | XLA on CPU/GPU/TPU |
| `dask` | `pip install "filt[dask]"` | Chunked, out-of-core, cluster |
| `numba` | `pip install "filt[numba]"` | JIT for sequential kernels |
| `hpc` | `pip install "filt[hpc]"` | torch + dask + numba + thread control |

## Your first result

```python
import numpy as np
from filt import ScenarioSet, crps_ensemble

rng = np.random.default_rng(0)

truth = rng.normal(40, 12, 24)                      # what actually happened
ensemble = truth + rng.normal(0, 5, (200, 24))      # 200 plausible futures

forecast = ScenarioSet(ensemble, index=np.arange(24), unit="USD/MWh")
print(f"CRPS: {crps_ensemble(truth, forecast.values):.3f} USD/MWh")
```

CRPS is in the units of the forecast. Lower is better, zero is a perfect
deterministic forecast, and — importantly — it rewards a *sharp* distribution,
not just an accurate centre. A forecast that hedges by widening its spread
scores worse, which is the behaviour you want when the number feeds a dispatch
or bidding decision.

## A five-minute tour

### Filter a noisy signal

```python
from filt import KalmanFilter

y = 7.0 + rng.normal(0, 0.5, 400)                   # constant, observed noisily
kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[1e-5]], R=[[0.25]])
out = kf.filter(y, x0=[0.0], P0=[[1.0]])

print(out["x"][-1, 0])      # ≈ 7.0 — the filtered level
print(out["loglik"])        # exact Gaussian log-likelihood
```

### Measure a tail

```python
from filt.evt import hill_estimator, peaks_over_threshold

prices = rng.pareto(2.5, 20_000) * 50 + 20
exceedances = peaks_over_threshold(prices, threshold=np.quantile(prices, 0.99))
print(f"tail index: {hill_estimator(prices, k=2000):.2f}")
```

### Detect a regime change

```python
from filt.changepoint import cusum

series = np.concatenate([rng.normal(0, 1, 300), rng.normal(6, 1, 300)])
print(cusum(series, threshold=5.0, drift=0.5)[:3])   # first detections
```

### Move the work to a GPU

```python
from filt import backend as bk

print(bk.available_backends())        # what this machine can use

with bk.use_backend("cupy"):          # or "torch", "jax", "dask"
    score = crps_ensemble(truth, ensemble)
```

Results are returned as NumPy regardless of where the computation ran, and
every backend is tested against the NumPy reference — see
[backends.md](backends.md).

## Run the examples

```bash
python examples/quickstart.py          # the tour above, end to end
jupyter lab examples/notebooks/        # annotated notebooks
python benchmarks/bench_backends.py    # timings on your hardware
```

## Where to go next

| If you want to… | Read |
|---|---|
| Use the full API | [User guide](user-guide.md) |
| Check the mathematics | [Mathematical reference](theory.md) |
| Run on a GPU or cluster | [Backends and performance](backends.md) |
| Understand the design | [Architecture](ARCHITECTURE.md) |
| Verify behaviour yourself | [User acceptance tests](uat.md) |

## Getting help

Open an issue with a minimal reproduction and a seed. For numerical
disagreements, include the inputs and the result you expected — that is
usually enough to settle it in one exchange.
