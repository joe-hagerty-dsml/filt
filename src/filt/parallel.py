"""Process-level parallelism for work the array backends cannot help with.

:mod:`filt.backend` covers data parallelism inside one array operation. This
module covers the other axis: many independent *tasks* - LP solves in ``arb``,
evaluation folds in ``nodal``, sites in ``firm`` - which are embarrassingly
parallel but each single-threaded and often holding the GIL.

Processes rather than threads, because the workloads that land here (HiGHS,
scipy solvers) do not release the GIL usefully. A serial fallback is built in:
a worker pool that cannot start is a reason to run slower, not to fail.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from multiprocessing import get_context
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def default_workers() -> int:
    """Honour ``FILT_NUM_WORKERS``, else leave two cores for the machine."""
    env = os.environ.get("FILT_NUM_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 2) - 2)


def _limit_worker_threads(n: int) -> None:
    """Pool initializer: stop each worker spawning a full thread pool.

    Without this, ``w`` worker processes each start a BLAS/OpenMP pool sized
    to the whole machine - 14 workers x 16 threads is 224 threads fighting
    over 16 cores, and the parallel run comes out *slower* than serial. This
    is the single most common way process-level parallelism backfires on
    numerical code.
    """
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:  # env vars are read at import time, so also clamp live pools
        import threadpoolctl

        threadpoolctl.threadpool_limits(n)
    except ImportError:
        pass


def map_solves(
    fn: Callable[[T], R],
    items: Sequence[T] | Iterable[T],
    n_jobs: int | None = None,
    chunksize: int = 1,
    threads_per_worker: int = 1,
) -> list[R]:
    """Apply ``fn`` to each item, in parallel when it is worth it.

    ``n_jobs=1`` runs serially in-process. ``n_jobs=None`` uses
    :func:`default_workers`. ``fn`` and the items must be picklable, which is
    why solve helpers in this package are module-level functions rather than
    closures.

    ``threads_per_worker`` caps the BLAS/OpenMP threads each worker may start.
    The default of 1 is deliberate: the alternative is every worker opening a
    machine-sized thread pool and the run going slower than serial. Raise it
    only when the tasks are few and each is itself BLAS-heavy.
    """
    items = list(items)
    if not items:
        return []
    workers = default_workers() if n_jobs is None else max(1, int(n_jobs))
    if workers == 1 or len(items) == 1:
        return [fn(x) for x in items]
    # Not the Linux default "fork": NumPy/OpenBLAS have already started worker
    # threads by this point, and forking a multi-threaded process can deadlock
    # the child inside the BLAS lock. "forkserver" is both thread-safe and,
    # unlike "spawn", does not re-import __main__ - which is what breaks pools
    # started from a REPL, a notebook cell, or a piped script.
    ctx = get_context("forkserver" if sys.platform != "win32" else "spawn")
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(items)),
            mp_context=ctx,
            initializer=_limit_worker_threads,
            initargs=(max(1, int(threads_per_worker)),),
        ) as pool:
            return list(pool.map(fn, items, chunksize=chunksize))
    except (BrokenExecutor, RuntimeError, ImportError, AttributeError) as exc:
        # A pool can fail to start for reasons that have nothing to do with the
        # work: an un-importable __main__, a sandbox with no /dev/shm, a frozen
        # binary. Falling back is strictly better than failing the run.
        warnings.warn(
            f"parallel pool unavailable ({type(exc).__name__}: {exc}); "
            "falling back to serial execution",
            RuntimeWarning,
            stacklevel=2,
        )
        return [fn(x) for x in items]
