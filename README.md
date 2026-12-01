# filt

**Filtering, tail risk, and proper scoring - the numerical core the rest of the suite imports.**

`filt` exists so that `nodal`, `firm`, and `arb` share one implementation of the
things that are easy to get subtly wrong: state-space recursions, extreme-value
tails, changepoint statistics, and the scoring rules used to rank forecasts.

It depends on numpy and nothing else.

## Status

**v0.1 scaffold.** Kalman filtering, scoring rules, EVT, and CUSUM are implemented and tested against analytic or simulated ground truth. Regime switching, EKF/UKF, and GP kernels are scheduled - see the roadmap.

## Install

```bash
git clone https://github.com/joe-hagerty-dsml/filt.git
cd filt
pip install -e ".[dev]"
```

## Quickstart

```python
import numpy as np
from filt import KalmanFilter, ScenarioSet, crps_ensemble

kf = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[1e-5]], R=[[0.25]])
out = kf.filter(np.random.normal(7.0, 0.5, 500))
level = out["x"][-1, 0]

ens = ScenarioSet(np.random.normal(level, 1.0, (100, 24)), np.arange(24), "MW")
score = crps_ensemble(np.random.normal(level, 1.0, 24), ens.values)
```

## Parallel and GPU backends

Kernels run through a small operator table instead of calling NumPy directly,
so the same code executes on threaded CPU, CUDA, XLA, or a Dask cluster:

```python
from filt import backend as bk

bk.set_backend("torch", device="cuda")   # process-wide
with bk.use_backend("numpy"):            # or scoped
    ...
```

Available backends: `numpy` (always), `torch`, `jax`, `cupy`, `dask`. Install
with `pip install "filt[torch]"`, `[jax]`, `[cuda]`, `[dask]`, or `[hpc]`.
Backends import lazily, so `import filt` never pulls in torch.

**Every backend is checked against NumPy** in `tests/test_backend.py` - the
fast path is never trusted blindly.

### Measured, not asserted

16-core CPU + OpenBLAS, NVIDIA RTX 2070 (Turing), `benchmarks/bench_backends.py`.
GPU timings synchronise the device before and after - without that you measure
kernel *launch* time and publish a speedup that does not exist.

**Bandwidth-bound work (CRPS pairwise, 512 scenarios x 744 periods)**

| backend | time | vs numpy |
|---|---|---|
| numpy | 446 ms | 1.0x |
| torch (16-thread CPU) | 449 ms | 1.0x |
| **cupy (RTX 2070)** | **23 ms** | **19.2x** |

**Dense matmul 4096², by precision**

| backend | precision | time | vs numpy fp64 | TFLOP/s |
|---|---|---|---|---|
| numpy | float64 | 675 ms | 1.0x | 0.20 |
| torch | float64 | 320 ms | 2.1x | 0.43 |
| cupy | float64 | 518 ms | 1.3x | 0.27 |
| numpy | float32 | 165 ms | 4.1x | 0.84 |
| torch | float32 | 155 ms | 4.4x | 0.89 |
| **cupy** | **float32** | **16.5 ms** | **40.8x** | **8.31** |

The float64 row is the one worth understanding. A consumer GPU runs double
precision at 1/32 of its single-precision rate - the measured 0.27 TFLOP/s
matches the 2070's ~0.23 TFLOP/s FP64 spec almost exactly - so a $500 card
loses to a 16-core CPU at fp64 BLAS-3 and wins by 40x at fp32. On a datacenter
card (A100 at 9.7 TFLOP/s FP64) that inversion disappears.

Precision is therefore explicit and opt-in, never silent:

```python
bk.set_backend("cupy", precision="float32")   # 40x, ~7 significant digits
```

The default stays float64, because revenue and state-of-charge arithmetic
should not quietly lose precision to make a benchmark look good. Tests check
that float32 still tracks the float64 reference.

### The bigger win was algorithmic

A backend swap could not fix CRPS being `O(S^2)`. The spread term has an
order-statistic identity costing `O(S log S)`:

| CRPS, S scenarios x T periods | pairwise | sorted (default) | speedup |
|---|---|---|---|
| 512 x 744 | 445 ms | 6.9 ms | **65x** |
| 2048 x 168 | 1706 ms | 3.7 ms | **466x** |
| 4096 x 168 | 7066 ms | 10.3 ms | **688x** |

Both forms are implemented and agree to float64 tolerance; `method="pairwise"`
exists so the fast path has something to be verified against. Pick the
algorithm first, then the hardware.

## Design

Numerical code is validated against closed-form solutions where one exists, and against recovery from simulated ground truth where it does not - never against another library's output. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). Next: two-state Gaussian HMM, EKF/UKF, GPD maximum likelihood.

## Suite

Part of a four-repo stack: [`filt`](https://github.com/joe-hagerty-dsml/filt) (methods core) ->
[`nodal`](https://github.com/joe-hagerty-dsml/nodal) (price forecasting) /
[`firm`](https://github.com/joe-hagerty-dsml/firm) (generation forecasting) ->
[`arb`](https://github.com/joe-hagerty-dsml/arb) (storage dispatch).

## License

MIT - see [LICENSE](LICENSE).
