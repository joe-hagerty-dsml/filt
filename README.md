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

16-core CPU, OpenBLAS, `torch` 2.8 CPU build (`benchmarks/bench_backends.py`):

| workload | numpy | torch | speedup |
|---|---|---|---|
| dense matmul 2048² | 104 ms | 44 ms | **2.4x** |
| dense matmul 4096² | 664 ms | 334 ms | **2.0x** |
| CRPS 512x744, pairwise | 445 ms | 437 ms | 1.0x |

The honest reading: a backend swap pays off on compute-bound BLAS-3 work and
does nothing for memory-bandwidth-bound elementwise kernels. Which is why the
bigger win was algorithmic - the CRPS spread term has an order-statistic
identity costing `O(S log S)` instead of `O(S^2)`:

| CRPS, S scenarios x T periods | pairwise | sorted (default) | speedup |
|---|---|---|---|
| 512 x 744 | 445 ms | 6.9 ms | **65x** |
| 2048 x 168 | 1706 ms | 3.7 ms | **466x** |
| 4096 x 168 | 7066 ms | 10.3 ms | **688x** |

Both forms are implemented and agree to float64 tolerance; `method="pairwise"`
exists so the fast path has something to be verified against.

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
