"""Pluggable array backends.

Every numeric kernel in this suite runs through a small operator table rather
than calling ``numpy`` directly, so the same code executes on:

===========  ====================================================
``numpy``    reference implementation, always available
``torch``    multi-threaded CPU or CUDA/ROCm GPU
``jax``      XLA-compiled CPU/GPU/TPU
``cupy``     CUDA
``dask``     chunked, out-of-core, multi-process or cluster
===========  ====================================================

The point is not to abstract for its own sake: the expensive kernels here are
dense linear algebra and O(S^2) ensemble comparisons, which are exactly the
workloads where a threaded or GPU backend beats NumPy by an order of
magnitude. Correctness is checked against NumPy for every backend installed
(see ``tests/test_backend.py``), so the fast path is never trusted blindly.

Usage::

    from filt import backend as bk

    bk.set_backend("torch", device="cuda")      # process-wide
    with bk.use_backend("numpy"):               # or scoped
        ...

Backends are resolved lazily, so importing ``filt`` never imports torch.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "Backend",
    "available_backends",
    "current",
    "get_backend",
    "set_backend",
    "use_backend",
    "to_numpy",
    "asarray",
]


@dataclass(frozen=True)
class Backend:
    """An array namespace plus the handful of ops the kernels need.

    Attributes
    ----------
    name:
        Backend identifier (``"numpy"``, ``"torch"``, ...).
    xp:
        The underlying module.
    device:
        Device string where the backend supports one (``"cuda"``, ``"cpu"``).
    ops:
        Operator table. Kernels call these rather than module attributes so
        that torch's ``dim=`` / numpy's ``axis=`` split stays in one place.
    """

    name: str
    xp: Any
    device: str | None = None
    ops: dict[str, Callable[..., Any]] = field(default_factory=dict, repr=False)
    precision: str = "float64"

    def __getattr__(self, item: str) -> Callable[..., Any]:
        try:
            return self.ops[item]
        except KeyError as exc:  # pragma: no cover - programming error
            raise AttributeError(f"backend {self.name!r} has no operator {item!r}") from exc

    @property
    def is_fp32(self) -> bool:
        """True when this backend computes in single precision.

        Consumer GPUs cripple float64 (Turing and Ada run it at 1/32 and 1/64
        of float32 rate), so single precision can be worth 30x on dense linear
        algebra. It is opt-in because revenue and state-of-charge arithmetic
        should not silently lose seven digits.
        """
        return self.precision == "float32"

    @property
    def is_gpu(self) -> bool:
        return bool(self.device and self.device.startswith(("cuda", "gpu", "rocm")))


def _numpy_like_ops(xp: Any, precision: str = "float64") -> dict[str, Callable[..., Any]]:
    """Operator table for numpy and its API-compatible relatives."""
    default_dtype = xp.float32 if precision == "float32" else xp.float64

    def slogdet(a):
        sign, logabsdet = xp.linalg.slogdet(a)
        return sign, logabsdet

    return {
        "asarray": lambda x, dtype=None: xp.asarray(x, dtype=dtype or default_dtype),
        "zeros": lambda shape, dtype=None: xp.zeros(shape, dtype=dtype or default_dtype),
        "ones": lambda shape, dtype=None: xp.ones(shape, dtype=dtype or default_dtype),
        "eye": lambda n: xp.eye(n, dtype=default_dtype),
        "tril": lambda a: xp.tril(a),
        "abs": xp.abs,
        "sqrt": xp.sqrt,
        "log": xp.log,
        "exp": xp.exp,
        "maximum": xp.maximum,
        "minimum": xp.minimum,
        "where": xp.where,
        "sum": lambda a, axis=None: xp.sum(a, axis=axis),
        "mean": lambda a, axis=None: xp.mean(a, axis=axis),
        "std": lambda a, axis=None, ddof=0: xp.std(a, axis=axis, ddof=ddof),
        "sort": lambda a, axis=-1: xp.sort(a, axis=axis),
        "quantile": lambda a, q, axis=None: xp.quantile(a, q, axis=axis),
        "cumsum": lambda a, axis=-1: xp.cumsum(a, axis=axis),
        "diff": lambda a: xp.diff(a),
        "concat": lambda arrs, axis=0: xp.concatenate(arrs, axis=axis),
        "stack": lambda arrs, axis=0: xp.stack(arrs, axis=axis),
        "matmul": lambda a, b: a @ b,
        "inv": lambda a: xp.linalg.inv(a),
        "solve": lambda a, b: xp.linalg.solve(a, b),
        "pinv": lambda a: xp.linalg.pinv(a),
        "slogdet": slogdet,
        "to_numpy": lambda a: np.asarray(a),
        "sync": lambda: None,
    }


def _torch_ops(
    torch: Any, device: str | None, precision: str = "float64"
) -> dict[str, Callable[..., Any]]:
    """Operator table for torch, which spells reductions differently."""
    dev = torch.device(device or "cpu")
    default_dtype = torch.float32 if precision == "float32" else torch.float64

    def _as(x, dtype=None):
        if isinstance(x, torch.Tensor):
            return x.to(device=dev, dtype=dtype or default_dtype)
        return torch.as_tensor(np.asarray(x), dtype=dtype or default_dtype, device=dev)

    def _reduce(fn):
        def inner(a, axis=None):
            a = _as(a)
            return fn(a) if axis is None else fn(a, dim=axis)

        return inner

    def _std(a, axis=None, ddof=0):
        a = _as(a)
        correction = int(ddof)
        if axis is None:
            return torch.std(a, correction=correction)
        return torch.std(a, dim=axis, correction=correction)

    def _quantile(a, q, axis=None):
        a = _as(a)
        qt = torch.as_tensor(np.asarray(q, dtype=np.float64), dtype=a.dtype, device=dev)
        return torch.quantile(a, qt) if axis is None else torch.quantile(a, qt, dim=axis)

    def _slogdet(a):
        out = torch.linalg.slogdet(_as(a))
        return out.sign, out.logabsdet

    return {
        "asarray": _as,
        "zeros": lambda shape, dtype=None: torch.zeros(
            shape, dtype=dtype or default_dtype, device=dev
        ),
        "ones": lambda shape, dtype=None: torch.ones(
            shape, dtype=dtype or default_dtype, device=dev
        ),
        "eye": lambda n: torch.eye(n, dtype=default_dtype, device=dev),
        "tril": lambda a: torch.tril(_as(a)),
        "abs": lambda a: torch.abs(_as(a)),
        "sqrt": lambda a: torch.sqrt(_as(a)),
        "log": lambda a: torch.log(_as(a)),
        "exp": lambda a: torch.exp(_as(a)),
        "maximum": lambda a, b: torch.maximum(_as(a), _as(b)),
        "minimum": lambda a, b: torch.minimum(_as(a), _as(b)),
        "where": lambda c, a, b: torch.where(c, _as(a), _as(b)),
        "sum": _reduce(torch.sum),
        "mean": _reduce(torch.mean),
        "std": _std,
        "sort": lambda a, axis=-1: torch.sort(_as(a), dim=axis).values,
        "quantile": _quantile,
        "cumsum": lambda a, axis=-1: torch.cumsum(_as(a), dim=axis),
        "diff": lambda a: torch.diff(_as(a)),
        "concat": lambda arrs, axis=0: torch.cat([_as(a) for a in arrs], dim=axis),
        "stack": lambda arrs, axis=0: torch.stack([_as(a) for a in arrs], dim=axis),
        "matmul": lambda a, b: _as(a) @ _as(b),
        "inv": lambda a: torch.linalg.inv(_as(a)),
        "solve": lambda a, b: torch.linalg.solve(_as(a), _as(b)),
        "pinv": lambda a: torch.linalg.pinv(_as(a)),
        "slogdet": _slogdet,
        "to_numpy": lambda a: a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a),
        "sync": (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None),
    }


_BUILDERS: dict[str, Callable[[str | None], Backend]] = {}


def _register(name: str) -> Callable[[Callable[[str | None], Backend]], Callable[..., Backend]]:
    def deco(fn: Callable[[str | None], Backend]) -> Callable[..., Backend]:
        _BUILDERS[name] = fn
        return fn

    return deco


@_register("numpy")
def _build_numpy(device: str | None, precision: str = "float64") -> Backend:
    if device not in (None, "cpu"):
        raise ValueError("the numpy backend is CPU-only")
    return Backend("numpy", np, "cpu", _numpy_like_ops(np, precision), precision)


@_register("torch")
def _build_torch(device: str | None, precision: str = "float64") -> Backend:
    torch = importlib.import_module("torch")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch reports no CUDA device")
    threads = os.environ.get("FILT_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    return Backend("torch", torch, dev, _torch_ops(torch, dev, precision), precision)


@_register("jax")
def _build_jax(device: str | None, precision: str = "float64") -> Backend:
    jnp = importlib.import_module("jax.numpy")
    ops = _numpy_like_ops(jnp, precision)
    ops["std"] = lambda a, axis=None, ddof=0: jnp.std(a, axis=axis, ddof=ddof)
    ops["to_numpy"] = lambda a: np.asarray(a)
    return Backend("jax", jnp, device, ops, precision)


@_register("cupy")
def _build_cupy(device: str | None, precision: str = "float64") -> Backend:
    cp = importlib.import_module("cupy")
    ops = _numpy_like_ops(cp, precision)
    ops["to_numpy"] = lambda a: cp.asnumpy(a)
    # CuPy queues work asynchronously: without an explicit sync, a benchmark
    # measures kernel *launch* time and reports a speedup that is not real.
    ops["sync"] = lambda: cp.cuda.runtime.deviceSynchronize()
    return Backend("cupy", cp, device or "cuda", ops, precision)


@_register("dask")
def _build_dask(device: str | None, precision: str = "float64") -> Backend:
    da = importlib.import_module("dask.array")
    ops = _numpy_like_ops(da, precision)

    def _sort(a, axis=-1):
        # dask has no general sort: rechunk so the sorted axis lives in one
        # block, then sort each block with numpy.
        arr = da.asarray(a)
        return arr.rechunk({axis: -1}).map_blocks(np.sort, axis=axis, dtype=arr.dtype)

    def _to_numpy(a):
        return np.asarray(a.compute() if hasattr(a, "compute") else a)

    def _dense(fn):
        # Dense factorizations on a chunked array are not what dask is for;
        # these shapes are small (state dimension, hierarchy width), so they
        # are computed eagerly in numpy rather than faked lazily.
        def inner(*args):
            return fn(*[_to_numpy(x) for x in args])

        return inner

    ops["sort"] = _sort
    ops["quantile"] = lambda a, q, axis=None: da.percentile(
        da.asarray(a).ravel(), 100 * np.asarray(q)
    )
    ops["inv"] = _dense(np.linalg.inv)
    ops["pinv"] = _dense(np.linalg.pinv)
    ops["solve"] = _dense(np.linalg.solve)
    ops["slogdet"] = _dense(np.linalg.slogdet)
    ops["to_numpy"] = _to_numpy
    return Backend("dask", da, device or "cpu", ops, precision)


_NUMPY = _build_numpy(None)
_current: Backend = _NUMPY


def available_backends() -> list[str]:
    """Backends whose import succeeds in this environment."""
    out = []
    for name in _BUILDERS:
        try:
            _BUILDERS[name](None, "float64")
        except Exception:  # noqa: BLE001 - probing availability
            continue
        out.append(name)
    return out


def get_backend(name: str, device: str | None = None, precision: str = "float64") -> Backend:
    """Build a backend by name without making it current."""
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    try:
        builder = _BUILDERS[name]
    except KeyError as exc:
        raise ValueError(f"unknown backend {name!r}; expected one of {sorted(_BUILDERS)}") from exc
    return builder(device, precision)


def set_backend(
    name: str | Backend, device: str | None = None, precision: str = "float64"
) -> Backend:
    """Set the process-wide backend and return it."""
    global _current
    _current = name if isinstance(name, Backend) else get_backend(name, device, precision)
    return _current


def current() -> Backend:
    """The backend kernels will use right now."""
    return _current


@contextlib.contextmanager
def use_backend(
    name: str | Backend, device: str | None = None, precision: str = "float64"
) -> Iterator[Backend]:
    """Temporarily switch backends."""
    global _current
    previous = _current
    try:
        yield set_backend(name, device, precision)
    finally:
        _current = previous


def asarray(x: Any, backend: Backend | None = None) -> Any:
    """Move data onto the active backend."""
    return (backend or _current).asarray(x)


def to_numpy(x: Any, backend: Backend | None = None) -> np.ndarray:
    """Bring any array back to NumPy - always safe to call.

    Falls back through the foreign-array protocols rather than assuming the
    value came from the *current* backend: a CuPy array handed to a NumPy
    context raises ``TypeError`` on implicit conversion, and callers holding a
    GPU array after a context switch should not have to care.
    """
    if isinstance(x, np.ndarray):
        return x
    bk = backend or _current
    try:
        return np.asarray(bk.to_numpy(x))
    except TypeError:
        for attempt in (
            lambda v: v.get(),  # cupy
            lambda v: v.detach().cpu().numpy(),  # torch
            lambda v: np.asarray(v.compute()),  # dask
            lambda v: np.asarray(memoryview(v)),  # buffer protocol
        ):
            try:
                return np.asarray(attempt(x))
            except (AttributeError, TypeError, ValueError):
                continue
        raise
