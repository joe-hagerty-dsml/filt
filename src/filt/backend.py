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

    def __getattr__(self, item: str) -> Callable[..., Any]:
        try:
            return self.ops[item]
        except KeyError as exc:  # pragma: no cover - programming error
            raise AttributeError(f"backend {self.name!r} has no operator {item!r}") from exc

    @property
    def is_gpu(self) -> bool:
        return bool(self.device and self.device.startswith(("cuda", "gpu", "rocm")))


def _numpy_like_ops(xp: Any) -> dict[str, Callable[..., Any]]:
    """Operator table for numpy and its API-compatible relatives."""

    def slogdet(a):
        sign, logabsdet = xp.linalg.slogdet(a)
        return sign, logabsdet

    return {
        "asarray": lambda x, dtype=None: xp.asarray(x, dtype=dtype or xp.float64),
        "zeros": lambda shape, dtype=None: xp.zeros(shape, dtype=dtype or xp.float64),
        "ones": lambda shape, dtype=None: xp.ones(shape, dtype=dtype or xp.float64),
        "eye": lambda n: xp.eye(n, dtype=xp.float64),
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
    }


def _torch_ops(torch: Any, device: str | None) -> dict[str, Callable[..., Any]]:
    """Operator table for torch, which spells reductions differently."""
    dev = torch.device(device or "cpu")

    def _as(x, dtype=None):
        if isinstance(x, torch.Tensor):
            return x.to(device=dev, dtype=dtype or torch.float64)
        return torch.as_tensor(np.asarray(x), dtype=dtype or torch.float64, device=dev)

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
            shape, dtype=dtype or torch.float64, device=dev
        ),
        "ones": lambda shape, dtype=None: torch.ones(
            shape, dtype=dtype or torch.float64, device=dev
        ),
        "eye": lambda n: torch.eye(n, dtype=torch.float64, device=dev),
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
    }


_BUILDERS: dict[str, Callable[[str | None], Backend]] = {}


def _register(name: str) -> Callable[[Callable[[str | None], Backend]], Callable[..., Backend]]:
    def deco(fn: Callable[[str | None], Backend]) -> Callable[..., Backend]:
        _BUILDERS[name] = fn
        return fn

    return deco


@_register("numpy")
def _build_numpy(device: str | None) -> Backend:
    if device not in (None, "cpu"):
        raise ValueError("the numpy backend is CPU-only")
    return Backend("numpy", np, "cpu", _numpy_like_ops(np))


@_register("torch")
def _build_torch(device: str | None) -> Backend:
    torch = importlib.import_module("torch")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch reports no CUDA device")
    threads = os.environ.get("FILT_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    return Backend("torch", torch, dev, _torch_ops(torch, dev))


@_register("jax")
def _build_jax(device: str | None) -> Backend:
    jnp = importlib.import_module("jax.numpy")
    ops = _numpy_like_ops(jnp)
    ops["std"] = lambda a, axis=None, ddof=0: jnp.std(a, axis=axis, ddof=ddof)
    ops["to_numpy"] = lambda a: np.asarray(a)
    return Backend("jax", jnp, device, ops)


@_register("cupy")
def _build_cupy(device: str | None) -> Backend:
    cp = importlib.import_module("cupy")
    ops = _numpy_like_ops(cp)
    ops["to_numpy"] = lambda a: cp.asnumpy(a)
    return Backend("cupy", cp, device or "cuda", ops)


@_register("dask")
def _build_dask(device: str | None) -> Backend:
    da = importlib.import_module("dask.array")
    ops = _numpy_like_ops(da)
    ops["quantile"] = lambda a, q, axis=None: da.percentile(a.ravel(), 100 * np.asarray(q))
    ops["to_numpy"] = lambda a: np.asarray(a.compute() if hasattr(a, "compute") else a)
    return Backend("dask", da, device or "cpu", ops)


_NUMPY = _build_numpy(None)
_current: Backend = _NUMPY


def available_backends() -> list[str]:
    """Backends whose import succeeds in this environment."""
    out = []
    for name in _BUILDERS:
        try:
            _BUILDERS[name](None)
        except Exception:  # noqa: BLE001 - probing availability
            continue
        out.append(name)
    return out


def get_backend(name: str, device: str | None = None) -> Backend:
    """Build a backend by name without making it current."""
    try:
        builder = _BUILDERS[name]
    except KeyError as exc:
        raise ValueError(f"unknown backend {name!r}; expected one of {sorted(_BUILDERS)}") from exc
    return builder(device)


def set_backend(name: str | Backend, device: str | None = None) -> Backend:
    """Set the process-wide backend and return it."""
    global _current
    _current = name if isinstance(name, Backend) else get_backend(name, device)
    return _current


def current() -> Backend:
    """The backend kernels will use right now."""
    return _current


@contextlib.contextmanager
def use_backend(name: str | Backend, device: str | None = None) -> Iterator[Backend]:
    """Temporarily switch backends."""
    global _current
    previous = _current
    try:
        yield set_backend(name, device)
    finally:
        _current = previous


def asarray(x: Any, backend: Backend | None = None) -> Any:
    """Move data onto the active backend."""
    return (backend or _current).asarray(x)


def to_numpy(x: Any, backend: Backend | None = None) -> np.ndarray:
    """Bring a backend array back to NumPy - always safe to call."""
    bk = backend or _current
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(bk.to_numpy(x))
