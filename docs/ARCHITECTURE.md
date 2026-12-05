# Architecture

`filt` is deliberately dependency-light (numpy only) because every other repo
in the suite imports it. Anything requiring pandas, solvers, or GPU frameworks
belongs downstream.

## Modules

| Module | Purpose | Consumers |
|---|---|---|
| `contracts` | `ScenarioSet` - the ensemble interchange format | all |
| `kalman` | linear Gaussian filtering + log-likelihood | `nodal`, `firm` |
| `scoring` | pinball, CRPS, coverage | `nodal`, `firm` |
| `evt` | POT, Hill, GPD tails | `nodal` (scarcity), `rsk` |
| `changepoint` | CUSUM | `nodal`, `firm` |
| `markov` | regime switching: filter, smooth, Viterbi, Baum-Welch | `nodal` |

## Validation stance

Numerical code is tested against analytic or simulated ground truth, not
against another library's output. Where a closed form exists we assert against
it; where it does not, we simulate from known parameters and require recovery.
