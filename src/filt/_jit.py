"""Optional numba JIT.

Some kernels here are genuinely sequential - a CUSUM statistic depends on its
own previous value, so there is no vectorised form and no backend can help.
A Python loop over a million samples is the one place where NumPy's model
breaks down entirely.

numba compiles those loops to native code when installed. When it is not, the
pure-Python implementations still run and produce identical results; the
tests check both paths agree.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

try:  # pragma: no cover - import-time branch
    from numba import njit as _njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def _njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return wrap(args[0]) if args and callable(args[0]) else wrap


def maybe_jit(**kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Compile with numba if available, otherwise return the function as-is."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not HAVE_NUMBA:
            return fn
        return _njit(cache=True, fastmath=False, **kwargs)(fn)

    return deco
