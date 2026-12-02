"""The five-minute tour from docs/getting-started.md, end to end.

python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np

from filt import KalmanFilter, ScenarioSet, crps_ensemble
from filt import backend as bk
from filt.changepoint import cusum
from filt.evt import hill_estimator, peaks_over_threshold
from filt.scoring import coverage, pinball_loss


def score_a_forecast(rng: np.random.Generator) -> None:
    print("1. Scoring a probabilistic forecast")
    truth = rng.normal(40, 12, 24)
    ensemble = truth + rng.normal(0, 5, (200, 24))
    fc = ScenarioSet(ensemble, np.arange(24), "USD/MWh", {"model": "demo"})

    print(f"   CRPS              {crps_ensemble(truth, fc.values):8.3f} USD/MWh")
    print(f"   pinball at q=0.9  {pinball_loss(truth, fc.quantile(0.9), 0.9):8.3f} USD/MWh")
    lo, hi = fc.quantile([0.05, 0.95])
    print(f"   90% coverage      {coverage(truth, lo, hi):8.1%}  (nominal 90%)")

    wide = truth + rng.normal(0, 25, (200, 24))
    print(
        f"   a vaguer ensemble {crps_ensemble(truth, wide):8.3f} USD/MWh  <- sharpness is rewarded"
    )


def filter_a_signal(rng: np.random.Generator) -> None:
    print("\n2. Filtering a noisy level")
    y = 7.0 + rng.normal(0, 0.5, 400)
    out = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[1e-5]], R=[[0.25]]).filter(y, x0=[0.0], P0=[[1.0]])
    print(f"   filtered level    {out['x'][-1, 0]:8.3f}  (truth 7.000)")
    print(f"   log-likelihood    {out['loglik']:8.1f}")


def measure_a_tail(rng: np.random.Generator) -> None:
    print("\n3. Measuring a tail")
    alpha_true = 2.5
    prices = (1 - rng.random(20_000)) ** (-1 / alpha_true)
    u = float(np.quantile(prices, 0.99))
    print(f"   threshold (p99)   {u:8.2f}")
    print(f"   exceedances       {len(peaks_over_threshold(prices, u)):8d}")
    print(f"   Hill tail index   {hill_estimator(prices, k=2000):8.2f}  (truth {alpha_true})")


def detect_a_shift(rng: np.random.Generator) -> None:
    print("\n4. Detecting a regime shift")
    series = np.concatenate([rng.normal(0, 1, 300), rng.normal(6, 1, 300)])
    hits = cusum(series, threshold=5.0, drift=0.5)
    print(f"   shift injected at 300, first detection at {hits[0]}")
    quiet = cusum(rng.normal(0, 1, 600), threshold=5.0, drift=0.5)
    print(f"   detections under the null: {len(quiet)}")


def show_backends(rng: np.random.Generator) -> None:
    print("\n5. Running the same code elsewhere")
    truth = rng.normal(40, 12, 48)
    ensemble = truth + rng.normal(0, 6, (256, 48))
    reference = crps_ensemble(truth, ensemble)
    for name in bk.available_backends():
        with bk.use_backend(name) as be:
            value = crps_ensemble(truth, ensemble)
        flag = "GPU" if be.is_gpu else "CPU"
        print(f"   {name:<6} {flag}  CRPS {value:.9f}  delta {abs(value - reference):.1e}")


def main() -> None:
    rng = np.random.default_rng(0)
    score_a_forecast(rng)
    filter_a_signal(rng)
    measure_a_tail(rng)
    detect_a_shift(rng)
    show_backends(rng)
    print("\nNext: docs/user-guide.md for the full API, docs/theory.md for the mathematics.")


if __name__ == "__main__":
    main()
