# Backends and performance

`filt` kernels dispatch through a small operator table rather than calling
NumPy directly, so the same code runs on a laptop, a GPU, or a cluster. This
document covers how to choose one, what each is good for, and what the
measurements actually say.

## Selecting a backend

```python
from filt import backend as bk

bk.available_backends()                       # ['numpy', 'torch', 'cupy', 'dask']
bk.set_backend("torch", device="cuda")        # process-wide
with bk.use_backend("cupy"):                  # scoped, restores on exit
    ...
```

Backends import lazily — `import filt` never pulls in torch — and anything
absent is simply not listed.

| Backend | Install | Best at | Weak at |
|---|---|---|---|
| `numpy` | always | correctness reference, small arrays | large BLAS-3 |
| `torch` | `filt[torch]` | threaded CPU BLAS, CUDA/ROCm/MPS | per-call overhead on tiny arrays |
| `cupy` | `filt[cuda]` | bandwidth-bound elementwise on NVIDIA | float64 on consumer cards |
| `jax` | `filt[jax]` | XLA fusion of elementwise chains | first-call compile cost |
| `dask` | `filt[dask]` | arrays larger than RAM, clusters | small dense factorisations |

## Correctness first

Every backend is checked against NumPy on every kernel:

```bash
pytest tests/test_backend.py -q
```

The suite parametrises over whatever is installed, so adding a GPU to the
machine extends coverage automatically. A backend that drifts from the
reference fails the build. **The fast path is never trusted blindly.**

## Precision

```python
bk.set_backend("cupy", precision="float32")   # explicit, never implicit
bk.current().is_fp32                           # True
```

`float64` is the default. Single precision is worth up to 40× on consumer
GPUs and costs roughly nine significant digits.

**Use fp32 for** forecast ensembles, scoring, exploratory sweeps.
**Do not use fp32 for** revenue ledgers, or state-of-charge balances
accumulated over thousands of periods, where rounding compounds.

## Measurements

Hardware: 16-core CPU with OpenBLAS, NVIDIA RTX 2070 (Turing), torch 2.8 CPU
build, CuPy 14.2. Reproduce with `python benchmarks/bench_backends.py`.

GPU timings synchronise the device before and after each measurement. Without
that you measure how fast Python can *queue* kernels, which is not a number
worth publishing.

### Bandwidth-bound: CRPS pairwise, 512 × 744

| backend | time | vs numpy |
|---|---|---|
| numpy | 446 ms | 1.0× |
| torch (16-thread CPU) | 449 ms | 1.0× |
| **cupy** | **23 ms** | **19.2×** |

Elementwise work over large arrays is memory-bound. More CPU threads do not
help, because the bottleneck is system memory bandwidth (~50 GB/s). The GPU
wins because its bandwidth is an order of magnitude higher.

### Compute-bound: dense matmul 4096², by precision

| backend | precision | time | vs numpy fp64 | TFLOP/s |
|---|---|---|---|---|
| numpy | float64 | 675 ms | 1.0× | 0.20 |
| torch | float64 | 320 ms | 2.1× | 0.43 |
| cupy | float64 | 518 ms | 1.3× | 0.27 |
| numpy | float32 | 165 ms | 4.1× | 0.84 |
| torch | float32 | 155 ms | 4.4× | 0.89 |
| **cupy** | **float32** | **16.5 ms** | **40.8×** | **8.31** |

The float64 row is the one to understand. A consumer GPU runs double
precision at 1/32 of its single-precision rate — the measured 0.27 TFLOP/s
matches the 2070's ~0.23 TFLOP/s specification — so **a $500 card loses to a
16-core CPU at fp64 BLAS-3 and wins by 40× at fp32**. On a datacenter card
(A100: 9.7 TFLOP/s fp64) that inversion disappears. Benchmark your own
hardware before assuming a GPU helps.

### Sequential kernels: CUSUM

| samples | pure Python | numba | speedup |
|---|---|---|---|
| 1,000,000 | 578 ms | 9.3 ms | 62× |
| 5,000,000 | 2839 ms | 46 ms | 62× |

A CUSUM statistic depends on its own previous value, so there is no vectorised
form and no array backend can help. numba compiles the loop; without it the
interpreted path runs and produces identical results.

## The result that matters most

A backend swap could not fix CRPS being $O(S^2)$. Replacing the pairwise
spread term with its order-statistic identity did:

| CRPS, S × T | pairwise | sorted | speedup |
|---|---|---|---|
| 512 × 744 | 445 ms | 6.9 ms | 65× |
| 2048 × 168 | 1706 ms | 3.7 ms | 466× |
| 4096 × 168 | 7066 ms | 10.3 ms | **688×** |

688× from mathematics against 19× from hardware, and the two compose.
**Choose the algorithm first, then the hardware.**

## Task-level parallelism

Separate axis, separate tool — see `filt.parallel` in the
[user guide](user-guide.md#7-filtparallel--independent-tasks-across-cores).
Array backends parallelise *within* one operation; `map_solves` parallelises
*across* independent tasks. Mind the thread budget: 12 workers × 16 BLAS
threads on 16 cores measured **slower than serial**.

## Adding a backend

Register a builder returning a `Backend` with the operator table filled in:

```python
from filt.backend import Backend, _register, _numpy_like_ops

@_register("mylib")
def _build(device, precision="float64"):
    import mylib
    return Backend("mylib", mylib, device, _numpy_like_ops(mylib, precision), precision)
```

If the library is NumPy-compatible, `_numpy_like_ops` covers it; otherwise
supply the handful of operators that differ. The cross-backend test suite picks
it up automatically, which is the point — a new backend must earn its place by
reproducing the reference.
