# Mathematical reference

Every estimator in `filt`, stated precisely enough to check. Where a closed
form exists it is given; where one does not, the test that validates the
implementation is named. References are to the primary source rather than to a
textbook restatement wherever possible.

**Notation.** Vectors are column vectors. $x_{1:T}$ denotes $x_1,\dots,x_T$.
$\mathbb{E}$ is expectation, $\mathbf{1}\{\cdot\}$ the indicator function.
Observations are $y_t\in\mathbb{R}^m$, latent states $x_t\in\mathbb{R}^n$.

---

## 1. Linear Gaussian state space

### 1.1 Model

$$
\begin{aligned}
x_t &= F x_{t-1} + w_t, & w_t &\sim \mathcal{N}(0, Q) \\
y_t &= H x_t + v_t,     & v_t &\sim \mathcal{N}(0, R)
\end{aligned}
$$

with $w_t \perp v_s$ for all $t,s$, and $x_0 \sim \mathcal{N}(\hat x_0, P_0)$.

### 1.2 The filtering recursion

Write $\hat x_{t|s} = \mathbb{E}[x_t \mid y_{1:s}]$ and
$P_{t|s} = \operatorname{Cov}(x_t \mid y_{1:s})$. One step is

$$
\begin{aligned}
\textbf{predict:}\quad
\hat x_{t|t-1} &= F\hat x_{t-1|t-1}, &
P_{t|t-1} &= F P_{t-1|t-1} F^\top + Q \\[4pt]
\textbf{innovate:}\quad
e_t &= y_t - H\hat x_{t|t-1}, &
S_t &= H P_{t|t-1} H^\top + R \\[4pt]
\textbf{update:}\quad
K_t &= P_{t|t-1}H^\top S_t^{-1}, &
\hat x_{t|t} &= \hat x_{t|t-1} + K_t e_t \\
& & P_{t|t} &= (I - K_t H)P_{t|t-1}
\end{aligned}
$$

This is the minimum-variance estimator among all estimators, linear or not,
when the noise is Gaussian; among linear estimators it is minimum-variance
regardless of the noise distribution (Kalman, 1960).

### 1.3 Log-likelihood

The prediction-error decomposition gives the exact likelihood of the data
under the model:

$$
\log p(y_{1:T}) = -\tfrac{1}{2}\sum_{t=1}^{T}
\left( m\log 2\pi + \log\det S_t + e_t^\top S_t^{-1} e_t \right)
$$

`KalmanFilter.filter` returns this as `loglik`. It is the objective to
maximise when fitting $Q$ and $R$, and the quantity to compare when choosing
between model structures.

### 1.4 What the tests check

| Property | Test |
|---|---|
| A random walk observed in noise converges to the true level | `test_recovers_constant_signal` |
| Innovations $e_t$ are zero-mean under a correct model | `test_innovations_are_zero_mean` |
| Likelihood is finite and prefers the correct $R$ | `test_loglik_is_finite_and_prefers_truth` |
| Every backend reproduces the NumPy result | `test_kalman_matches_numpy` |

**Numerical note.** The update uses the plain covariance form
$(I-K_tH)P_{t|t-1}$ rather than the Joseph form
$(I-K_tH)P(I-K_tH)^\top + KRK^\top$. The Joseph form preserves symmetry and
positive-definiteness under round-off and is the right choice for long
single-precision runs; it is scheduled for v0.3.

**References.** Kalman (1960), *A New Approach to Linear Filtering and
Prediction Problems*, J. Basic Eng. 82(1). Durbin & Koopman (2012), *Time
Series Analysis by State Space Methods*, 2nd ed., §4.

---

## 2. Proper scoring rules

A scoring rule $S(F, y)$ assigns a penalty to a predictive distribution $F$
given the realisation $y$. It is **proper** if the expected score is minimised
by the true distribution, and **strictly proper** if that minimiser is unique.
Point error metrics are not proper for distributions: minimising MAE drives a
forecast to the conditional median and says nothing about its spread, which is
precisely the information a dispatch or bidding decision consumes.

### 2.1 Pinball (quantile) loss

For quantile level $q\in(0,1)$ and prediction $\hat y_q$:

$$
L_q(y, \hat y_q) =
\begin{cases}
q\,(y - \hat y_q) & y \ge \hat y_q \\
(q-1)(y - \hat y_q) & y < \hat y_q
\end{cases}
$$

Minimised in expectation by the true $q$-quantile. The asymmetry is the point:
at $q=0.9$, under-prediction is penalised nine times as heavily as
over-prediction by the same margin.

### 2.2 Continuous ranked probability score

$$
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
\big(F(z) - \mathbf{1}\{z \ge y\}\big)^2\,dz
$$

For an $m$-member ensemble $x_1,\dots,x_m$ the energy form is

$$
\mathrm{CRPS} = \frac{1}{m}\sum_{i=1}^{m}|x_i - y|
\;-\;\frac{1}{2m^2}\sum_{i=1}^{m}\sum_{j=1}^{m}|x_i - x_j|
$$

The first term rewards accuracy; the second rewards sharpness. CRPS is in the
units of the forecast variable, reduces to MAE for a deterministic forecast,
and is strictly proper (Gneiting & Raftery, 2007).

### 2.3 The $O(S\log S)$ identity

The spread term is a double sum, but for the **sorted** ensemble
$x_{(1)}\le\cdots\le x_{(m)}$ it collapses:

$$
\sum_{i=1}^{m}\sum_{j=1}^{m} |x_i - x_j| \;=\; 2\sum_{i=1}^{m}(2i - m - 1)\,x_{(i)}
$$

*Proof.* Each unordered pair $\{i<j\}$ contributes $2(x_{(j)} - x_{(i)})$ to
the double sum. Element $x_{(i)}$ appears with a $+$ sign once for each of the
$i-1$ elements below it and with a $-$ sign once for each of the $m-i$
elements above it, so its net coefficient is
$2\big[(i-1)-(m-i)\big] = 2(2i-m-1)$. $\square$

Cost drops from $O(m^2)$ to the $O(m\log m)$ of the sort. Both forms are
implemented; `method="pairwise"` exists so the default can be checked against
it, and `test_sorted_and_pairwise_agree` asserts agreement to $10^{-12}$.

| $m \times T$ | pairwise | sorted | speedup |
|---|---|---|---|
| $512\times744$ | 445 ms | 6.9 ms | 65× |
| $4096\times168$ | 7066 ms | 10.3 ms | 688× |

### 2.4 Interval coverage

For a nominal $1-\alpha$ interval $[\ell_t, u_t]$, empirical coverage is
$\frac{1}{T}\sum_t \mathbf{1}\{\ell_t \le y_t \le u_t\}$. Coverage is a
calibration diagnostic, not a score: an infinitely wide interval has perfect
coverage. Read it alongside CRPS, never instead of it.

**References.** Gneiting & Raftery (2007), *Strictly Proper Scoring Rules,
Prediction, and Estimation*, JASA 102(477). Hersbach (2000), *Decomposition of
the Continuous Ranked Probability Score*, Weather and Forecasting 15(5).

---

## 3. Extreme value theory

Tail behaviour governs scarcity pricing and infrastructure failure, and is
exactly where a Gaussian assumption fails hardest.

### 3.1 Peaks over threshold

For a high threshold $u$, the exceedances $Y = X - u \mid X > u$ converge in
distribution to the generalised Pareto family as $u \to x_F$
(Pickands, 1975; Balkema & de Haan, 1974):

$$
G_{\xi,\beta}(y) =
\begin{cases}
1 - \left(1 + \xi y/\beta\right)^{-1/\xi}, & \xi \ne 0 \\
1 - \exp(-y/\beta), & \xi = 0
\end{cases}
$$

$\xi > 0$ is a heavy (power-law) tail, $\xi = 0$ exponential,
$\xi < 0$ bounded. Electricity price spikes and wind-gust maxima are typically
$\xi > 0$.

### 3.2 Moment estimator

With $\bar y$ and $s^2$ the sample mean and variance of the exceedances,

$$
\hat\xi = \tfrac{1}{2}\left(1 - \frac{\bar y^2}{s^2}\right), \qquad
\hat\beta = \tfrac{1}{2}\,\bar y\left(\frac{\bar y^2}{s^2} + 1\right)
$$

Cheap and stable, but it requires a finite variance ($\xi < 1/2$) and is less
efficient than maximum likelihood. MLE with profile intervals is scheduled for
v0.2; the moment estimator is what ships today, and the docstring says so.

### 3.3 Hill estimator

For $\xi > 0$ and the top $k$ order statistics $x_{(1)} \ge \cdots \ge x_{(k)}$,

$$
\hat\alpha_{\text{Hill}} = \left(\frac{1}{k}\sum_{i=1}^{k-1}
\log\frac{x_{(i)}}{x_{(k)}}\right)^{-1}, \qquad \xi = 1/\alpha
$$

The choice of $k$ is the bias–variance trade-off of tail estimation: small $k$
is unbiased but noisy, large $k$ contaminates the tail with the body. A Hill
plot over $k$ is the standard diagnostic. `test_hill_recovers_pareto_index`
checks recovery of a known $\alpha = 2.5$ to within $0.3$ at $k=2000$.

**References.** Hill (1975), Ann. Statist. 3(5). Pickands (1975), Ann.
Statist. 3(1). Coles (2001), *An Introduction to Statistical Modeling of
Extreme Values*, §4.

---

## 4. Changepoint detection

### 4.1 CUSUM

With in-control mean $\mu_0$ and scale $\sigma_0$, standardise
$z_t = (x_t - \mu_0)/\sigma_0$ and accumulate

$$
C^+_t = \max\left(0,\; C^+_{t-1} + z_t - k\right), \qquad
C^-_t = \min\left(0,\; C^-_{t-1} + z_t + k\right)
$$

signalling when $C^+_t > h$ or $C^-_t < -h$. The slack $k$ is conventionally
half the shift you want to detect, $k = \delta/2$ (Page, 1954).

### 4.2 Two failure modes the implementation guards against

**Estimating $\mu_0$ from the whole sample.** A series that shifts upward
halfway through then appears to *start* below its own mean, and the detector
fires at $t\approx 0$. `cusum` estimates in-control parameters from a burn-in
window instead; `test_whole_sample_standardization_would_misfire` pins the bad
behaviour so it cannot return.

**Omitting the slack.** With $k = 0$ the statistic is a reflected random walk
whose maximum grows like $\sqrt{T}$, so it crosses any fixed $h$ on noise
alone. The signature requires `drift` explicitly and
`test_cusum_is_quiet_under_the_null` checks silence under $H_0$.

### 4.3 Why it is JIT-compiled

$C^+_t$ depends on $C^+_{t-1}$: the recursion is irreducibly sequential, so no
array backend helps. It is compiled with numba when available — 62× at $10^6$
samples — and the interpreted path is tested to produce identical output.

**References.** Page (1954), *Continuous Inspection Schemes*, Biometrika 41.
Montgomery (2013), *Statistical Quality Control*, 7th ed., §9.

---

## 5. The scenario contract

A `ScenarioSet` is an equally-weighted ensemble $\{x^{(s)}_{1:T}\}_{s=1}^{S}$
over a shared index, carrying its physical unit. Equal weighting is a
deliberate restriction: weighted ensembles require every downstream consumer to
handle weights correctly, and a silent weighting error is invisible in the
output. Scenario reduction (in `arb`) therefore returns explicit probabilities
alongside representatives rather than reweighting in place.

The unit field exists because the expensive mistake in this domain is passing
MW where USD/MWh is expected — dimensionally wrong, numerically plausible, and
undetectable downstream. Consumers validate it at the boundary.

---

## 6. Floating point and precision

The default is `float64` throughout. Single precision is available and
explicit:

```python
bk.set_backend("cupy", precision="float32")
```

On consumer GPUs this is worth up to 40×, because Turing and Ada run double
precision at 1/32 and 1/64 of single-precision rate respectively. It costs
roughly 7 significant decimal digits instead of 16. Acceptable for a forecast
ensemble; not acceptable for a revenue ledger or a state-of-charge balance
accumulated over thousands of periods, where the error compounds. The library
will not make that trade silently.

---

## Bibliography

1. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering*, 82(1), 35–45.
2. Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
3. Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *JASA*, 102(477), 359–378.
4. Hersbach, H. (2000). Decomposition of the Continuous Ranked Probability Score for Ensemble Prediction Systems. *Weather and Forecasting*, 15(5), 559–570.
5. Pickands, J. (1975). Statistical Inference Using Extreme Order Statistics. *Annals of Statistics*, 3(1), 119–131.
6. Balkema, A. A., & de Haan, L. (1974). Residual Life Time at Great Age. *Annals of Probability*, 2(5), 792–804.
7. Hill, B. M. (1975). A Simple General Approach to Inference About the Tail of a Distribution. *Annals of Statistics*, 3(5), 1163–1174.
8. Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
9. Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
10. Montgomery, D. C. (2013). *Introduction to Statistical Quality Control* (7th ed.). Wiley.
