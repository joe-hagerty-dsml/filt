"""Measure the backends on this machine. No claims, just timings.

python benchmarks/bench_backends.py
"""

from __future__ import annotations

import time

import numpy as np

from filt import backend as bk
from filt.scoring import crps_ensemble


def timed(fn, repeats: int = 3) -> float:
    fn()  # warm up: JIT, kernel load, allocator
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def bench_crps(n_scen: int, n_periods: int) -> dict[str, float]:
    rng = np.random.default_rng(0)
    y = rng.normal(40, 12, n_periods)
    ens = rng.normal(40, 12, (n_scen, n_periods))
    out = {}
    for name in bk.available_backends():
        try:
            with bk.use_backend(name):
                chunk = 64 if n_scen > 256 else None
                out[name] = timed(lambda c=chunk: crps_ensemble(y, ens, chunk=c))
        except Exception as exc:  # noqa: BLE001 - a backend may lack an op
            out[name] = float("nan")
            print(f"  {name}: {type(exc).__name__}: {exc}")
    return out


def bench_matmul(n: int) -> dict[str, float]:
    rng = np.random.default_rng(1)
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    out = {}
    for name in bk.available_backends():
        with bk.use_backend(name) as be:
            xa, xb = be.asarray(a), be.asarray(b)
            out[name] = timed(lambda p=xa, q=xb: bk.to_numpy(be.matmul(p, q))[0, 0])
    return out


def report(title: str, results: dict[str, float]) -> None:
    base = results.get("numpy", float("nan"))
    print(f"\n{title}")
    for name, secs in results.items():
        speedup = base / secs if secs and secs == secs else float("nan")
        bar = "x" if name == "numpy" else f"{speedup:5.2f}x vs numpy"
        print(f"  {name:<8} {secs * 1e3:9.2f} ms   {bar}")


def main() -> None:
    print(f"backends available: {bk.available_backends()}")
    report("CRPS, 512 scenarios x 744 periods (one month hourly)", bench_crps(512, 744))
    report("CRPS, 2048 scenarios x 168 periods", bench_crps(2048, 168))
    report("dense matmul 2048 x 2048", bench_matmul(2048))
    report("dense matmul 4096 x 4096", bench_matmul(4096))


if __name__ == "__main__":
    main()
