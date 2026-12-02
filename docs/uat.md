# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario below states the goal, the steps, and
the observable acceptance criterion. Every one is backed by an automated test
so the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q
```

Scenario coverage is traced to tests in the table's final column.

## Scenarios

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Score a probabilistic forecast | Build an ensemble, call `crps_ensemble` | Returns a finite CRPS; single-member ensemble equals MAE | `tests/test_scoring.py` |
| UAT-02 | Filter a noisy series | Construct `KalmanFilter`, call `.filter()` | Filtered state converges to the true level within tolerance | `tests/test_kalman.py` |
| UAT-03 | Estimate a tail index | `hill_estimator` on Pareto samples | Recovers the known index within 0.3 | `tests/test_evt_changepoint.py` |
| UAT-04 | Detect a regime shift | `cusum` with a burn-in window | Flags the injected shift; silent under the null | `tests/test_evt_changepoint.py` |
| UAT-05 | Run on a GPU | `set_backend('cupy')`, repeat any computation | Results match the NumPy reference to 1e-10 | `tests/test_backend.py` |
| UAT-06 | Trade precision for speed | `set_backend(..., precision='float32')` | Reported as fp32; still tracks the fp64 reference | `tests/test_backend.py` |
| UAT-07 | Parallelise independent tasks | `map_solves` with `n_jobs>1` | Identical results to serial; worker threads capped | `tests/test_parallel.py` |
| UAT-08 | Exchange forecasts between libraries | Build a `ScenarioSet`, pass it downstream | Shape, unit and index validated at construction | `tests/test_contracts.py` |

## Exit criteria for a release

- [ ] Every scenario above passes on a clean checkout
- [ ] Every scenario's traced test passes on Python 3.11 and 3.12
- [ ] The quickstart in `README.md` runs end to end without edits
- [ ] Example scripts and notebooks execute top to bottom
- [ ] No scenario depends on network access, credentials, or a GPU

## Defect classification

| Severity | Definition | Response |
|---|---|---|
| S1 | Produces a wrong number without error | Fix before any other work; add a regression test naming the wrong value |
| S2 | Documented workflow fails | Fix in the next patch release |
| S3 | Confusing API or documentation gap | Scheduled |
| S4 | Cosmetic | Backlog |

S1 is separated from the rest deliberately: in numerical software, the
dangerous failure is the one that returns a plausible answer.
