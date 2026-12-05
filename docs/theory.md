# Mathematical reference

This is the long version. Every estimator in `filt` is derived here from its
starting assumptions, with the intermediate steps written out, because the
intermediate steps are where the modeling decisions actually live. If you only
want to call the functions, [the user guide](user-guide.md) is the shorter
document.

Figures regenerate from [`figures/make_figures.py`](figures/make_figures.py);
none of the numbers in them are transcribed by hand.

**Notation.** Vectors are columns. $x_{1:T}$ means $x_1,\dots,x_T$.
$\mathbb{E}$ is expectation and $\mathbf{1}\{\cdot\}$ the indicator. Latent
states are $x_t\in\mathbb{R}^n$, observations $y_t\in\mathbb{R}^m$. A hat marks
an estimate, so $\hat x_{t|s}$ is the estimate of $x_t$ given data through $s$.

---

## 1. Linear Gaussian state space

### 1.1 The model

$$
\begin{aligned}
x_t &= F x_{t-1} + w_t, & w_t &\sim \mathcal{N}(0, Q) \\
y_t &= H x_t + v_t,     & v_t &\sim \mathcal{N}(0, R)
\end{aligned}
$$

with $w_t \perp v_s$ for all $t, s$, and an initial condition
$x_0 \sim \mathcal{N}(\hat x_0, P_0)$. Everything that follows is a consequence
of these four lines plus the fact that Gaussians are closed under linear maps
and conditioning.

### 1.2 The conditioning lemma

The whole filter rests on one fact about joint Gaussians. If

$$
\begin{pmatrix} a \\ b \end{pmatrix} \sim
\mathcal{N}\!\left(
\begin{pmatrix} \mu_a \\ \mu_b \end{pmatrix},
\begin{pmatrix} \Sigma_{aa} & \Sigma_{ab} \\ \Sigma_{ba} & \Sigma_{bb} \end{pmatrix}
\right)
$$

then the conditional distribution of $a$ given $b$ is again Gaussian:

$$
a \mid b \;\sim\; \mathcal{N}\!\left(
\mu_a + \Sigma_{ab}\Sigma_{bb}^{-1}(b - \mu_b),\;\;
\Sigma_{aa} - \Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}
\right)
$$

Two things are worth noticing before we use it. The conditional mean is the
prior mean plus a correction proportional to how surprising $b$ was, and the
conditional covariance does **not** depend on the value of $b$ at all — only on
the covariance structure. That second property is why the covariance recursion
below can be run offline, before any data arrives.

### 1.3 Deriving one step

Take the state as known in distribution at $t-1$:
$x_{t-1} \mid y_{1:t-1} \sim \mathcal{N}(\hat x_{t-1|t-1}, P_{t-1|t-1})$.

**Predict.** Apply the transition. A linear map of a Gaussian is Gaussian, so

$$
\hat x_{t|t-1} = \mathbb{E}[F x_{t-1} + w_t \mid y_{1:t-1}] = F\hat x_{t-1|t-1}
$$

$$
P_{t|t-1}
= \operatorname{Cov}(F x_{t-1} + w_t \mid y_{1:t-1})
= F P_{t-1|t-1} F^\top + Q
$$

the cross terms vanishing because $w_t$ is independent of everything dated
$t-1$ or earlier.

**Form the joint.** Before seeing $y_t$, the pair $(x_t, y_t)$ given $y_{1:t-1}$
is jointly Gaussian with

$$
\begin{pmatrix} x_t \\ y_t \end{pmatrix} \sim
\mathcal{N}\!\left(
\begin{pmatrix} \hat x_{t|t-1} \\ H\hat x_{t|t-1} \end{pmatrix},
\begin{pmatrix}
P_{t|t-1} & P_{t|t-1}H^\top \\
H P_{t|t-1} & H P_{t|t-1}H^\top + R
\end{pmatrix}
\right)
$$

The off-diagonal block follows from
$\operatorname{Cov}(x_t, y_t) = \operatorname{Cov}(x_t, Hx_t + v_t) = P_{t|t-1}H^\top$.

**Update.** Now apply the lemma with $a = x_t$ and $b = y_t$. Writing the
innovation and its covariance as

$$
e_t = y_t - H\hat x_{t|t-1}, \qquad S_t = H P_{t|t-1} H^\top + R
$$

and the gain as $K_t = P_{t|t-1}H^\top S_t^{-1}$, the lemma gives directly

$$
\hat x_{t|t} = \hat x_{t|t-1} + K_t e_t, \qquad
P_{t|t} = P_{t|t-1} - K_t S_t K_t^\top = (I - K_t H)P_{t|t-1}
$$

That is the entire filter. No optimization was performed — the Kalman gain is
not chosen to minimize anything here, it *is* the conditional mean under the
Gaussian assumption.

### 1.4 The same gain from a different direction

It is worth knowing that the gain also falls out of a least-squares argument
that never mentions Gaussianity. Suppose we insist on a linear update
$\hat x_{t|t} = \hat x_{t|t-1} + K e_t$ for some matrix $K$ to be chosen, and
minimize the expected squared error $\operatorname{tr} P_{t|t}(K)$. Expanding,

$$
P_{t|t}(K) = (I - KH)P_{t|t-1}(I - KH)^\top + KRK^\top
$$

Differentiating the trace with respect to $K$ and setting it to zero,

$$
\frac{\partial}{\partial K}\operatorname{tr}P_{t|t}
= -2(I - KH)P_{t|t-1}H^\top + 2KR = 0
\;\;\Longrightarrow\;\;
K = P_{t|t-1}H^\top\big(HP_{t|t-1}H^\top + R\big)^{-1}
$$

the same $K_t$. So the filter is the minimum-variance estimator among all
estimators when the noise is Gaussian, and the minimum-variance *linear*
estimator whatever the noise distribution. In practice this matters: price and
load residuals are not Gaussian, and the filter remains the best linear
estimator anyway.

The expanded form above is the **Joseph form**, and it is worth more than its
algebraic equivalence suggests: it stays symmetric and positive semi-definite
under round-off for any $K$, not just the optimal one. `filt` currently ships
the shorter form, which is adequate in float64 and scheduled to change for long
single-precision runs.

### 1.5 The likelihood

Decompose the joint density by the chain rule:

$$
p(y_{1:T}) = \prod_{t=1}^{T} p(y_t \mid y_{1:t-1})
$$

Each factor is exactly the predictive distribution the filter already computes,
$y_t \mid y_{1:t-1} \sim \mathcal{N}(H\hat x_{t|t-1}, S_t)$, so

$$
\log p(y_{1:T}) = -\frac{1}{2}\sum_{t=1}^{T}
\Big( m\log 2\pi + \log\det S_t + e_t^\top S_t^{-1} e_t \Big)
$$

This is the **prediction-error decomposition**, and it is the reason a Kalman
filter is a *statistical* tool and not merely a smoother: running the filter
yields the exact likelihood of the data under the model, with no approximation,
so $Q$, $R$, and any structural parameters can be estimated by maximizing it.

`KalmanFilter.filter` returns this as `loglik`; the
[user guide](user-guide.md#2-kalmanfilter--linear-gaussian-filtering) shows a
seven-line maximum-likelihood fit built on it.

### 1.6 What it looks like

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/kalman-dark.svg">
  <img alt="Noisy observations, the filtered state with a two-sigma band, and the true level, which steps from 7 to 9.5 at period 120. The filter tracks the step within about ten periods." src="figures/kalman-light.svg">
</picture>

A level that steps from 7 to 9.5 at period 120, observed with noise of standard
deviation 1.2. The filter was never told a step would happen. It tracks it
anyway, over roughly ten periods, and the posterior band widens briefly while
it does — which is exactly the behavior you want from an honest uncertainty
estimate.

The speed of that adjustment is set by the ratio $Q/R$, often called the
signal-to-noise ratio of the model. Large $Q$ says *the level really moves*, so
the filter chases observations; small $Q$ says *the level is nearly constant*,
so it averages over them. Choosing that ratio by hand is the usual way a
state-space model goes wrong; fitting it by maximum likelihood is the fix.

### 1.7 Tests

| Property | Test |
|---|---|
| Random walk observed in noise converges to the true level | `test_recovers_constant_signal` |
| Innovations are zero-mean under a correct model | `test_innovations_are_zero_mean` |
| Likelihood is finite and prefers the correct $R$ | `test_loglik_is_finite_and_prefers_truth` |
| Every backend reproduces the NumPy result | `test_kalman_matches_numpy` |

**References.** Kalman (1960); Durbin & Koopman (2012), §4; Anderson & Moore
(1979), §3 for the Joseph form.

---

## 2. Proper scoring rules

### 2.1 What "proper" means, and why it matters here

A scoring rule $S(F, y)$ penalizes a predictive distribution $F$ given the
realization $y$. It is **proper** if, when the truth is $G$, the expected score
$\mathbb{E}_{y\sim G}[S(F,y)]$ is minimized at $F = G$, and **strictly proper**
if that minimizer is unique.

The property is not academic. An improper rule rewards a forecaster for
reporting something other than their true belief — and the forecaster does not
have to be dishonest for this to bite, only to be optimizing the metric you
gave them. Mean absolute error, applied to a distribution, is minimized by
reporting the conditional median as a point and nothing else; it is completely
indifferent to the spread. For anyone sizing a battery position or a hedge, the
spread *is* the decision-relevant part.

### 2.2 Pinball loss

For a quantile level $q \in (0,1)$ and a prediction $\hat y_q$,

$$
L_q(y, \hat y_q) =
\begin{cases}
q\,(y - \hat y_q), & y \ge \hat y_q \\
(q-1)(y - \hat y_q), & y < \hat y_q
\end{cases}
= \max\big(q(y - \hat y_q),\; (q-1)(y - \hat y_q)\big)
$$

**Why it is minimized at the true quantile.** Differentiate the expected loss
with respect to the prediction:

$$
\frac{\partial}{\partial \hat y_q}\,\mathbb{E}\big[L_q(y, \hat y_q)\big]
= -q\,\Pr(y \ge \hat y_q) + (1-q)\Pr(y < \hat y_q)
= F(\hat y_q) - q
$$

Setting this to zero gives $F(\hat y_q) = q$, so the optimum is the
$q$-quantile. The asymmetry is the mechanism: at $q = 0.9$, falling short is
penalized nine times as heavily as overshooting by the same margin, which is
what pushes the estimate up into the tail.

### 2.3 CRPS from its definition

The continuous ranked probability score is

$$
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
\big(F(z) - \mathbf{1}\{z \ge y\}\big)^2\,dz
$$

the squared distance between the forecast CDF and the step function the
realization turned out to be.

**Reduction to MAE.** Take $F$ deterministic at $\mu$, so
$F(z) = \mathbf{1}\{z \ge \mu\}$. The integrand is 1 wherever the two steps
disagree and 0 elsewhere, and they disagree exactly on the interval between
$\mu$ and $y$. Hence $\mathrm{CRPS} = |y - \mu|$, and CRPS is a strict
generalization of absolute error to distributions. This is the sanity check in
`test_crps_single_member_equals_mae`.

**The ensemble form.** For an $m$-member ensemble the standard identity is

$$
\mathrm{CRPS} = \frac{1}{m}\sum_{i=1}^{m}|x_i - y|
\;-\;\frac{1}{2m^2}\sum_{i=1}^{m}\sum_{j=1}^{m}|x_i - x_j|
$$

which has a clean reading: the first term is accuracy, the second is a reward
for sharpness, and the trade-off between them is the score. A forecaster who
widens the ensemble improves nothing in the first term and pays in the second.

### 2.4 Sharpness, measured

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sharpness-dark.svg">
  <img alt="As ensemble spread grows from 1 to 40, CRPS rises steeply and almost linearly while the MAE of the ensemble mean stays nearly flat." src="figures/sharpness-light.svg">
</picture>

The same centerd ensemble, widened. MAE barely moves — the ensemble *mean* is
still accurate — while CRPS degrades almost linearly in the spread. Ranking
these forecasts on MAE would call them equivalent. They are not: the widest one
tells a storage operator almost nothing about whether to hold charge.

### 2.5 The $O(S\log S)$ identity

The spread term is a double sum, but on the sorted ensemble
$x_{(1)} \le \cdots \le x_{(m)}$ it collapses.

**Claim.**

$$
\sum_{i=1}^{m}\sum_{j=1}^{m} |x_i - x_j| \;=\; 2\sum_{i=1}^{m}(2i - m - 1)\,x_{(i)}
$$

**Proof.** The diagonal terms vanish, and the matrix of absolute differences is
symmetric, so the double sum is twice the sum over ordered pairs $i < j$:

$$
\sum_{i,j} |x_i - x_j| = 2\sum_{i<j}\big(x_{(j)} - x_{(i)}\big)
$$

Now count the coefficient of a fixed $x_{(i)}$. It appears with a $+$ sign once
for each $j < i$ — that is, once for each of the $i-1$ elements below it — and
with a $-$ sign once for each of the $m - i$ elements above it. So its net
coefficient inside the bracketed sum is $(i-1) - (m-i) = 2i - m - 1$, and
including the factor of two in front,

$$
\sum_{i,j}|x_i - x_j| = 2\sum_{i=1}^{m}(2i - m - 1)\,x_{(i)} \qquad\blacksquare
$$

**Sanity check at $m = 2$.** The left side is $2|x_1 - x_2|$. The right side is
$2\big[(-1)x_{(1)} + (1)x_{(2)}\big] = 2(x_{(2)} - x_{(1)})$, the same thing
since $x_{(2)} \ge x_{(1)}$. The weights $(2i - m - 1)$ are antisymmetric about
the median and sum to zero, which is the general form of this check.

The cost is now the sort, $O(m \log m)$, rather than the $O(m^2)$ of the
pairwise comparison.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/crps-complexity-dark.svg">
  <img alt="Log-log timing of CRPS against ensemble size. The pairwise form climbs quadratically to over a second at 2048 members; the sorted form stays near a few milliseconds throughout." src="figures/crps-complexity-light.svg">
</picture>

Both forms are implemented. `method="pairwise"` is retained not for
compatibility but as the thing the default is checked against —
`test_sorted_and_pairwise_agree` requires them to match to $10^{-12}$ — and
because it is the form that generalizes to weighted ensembles, which the
identity does not.

### 2.6 Coverage, and what it cannot tell you

For a nominal $1 - \alpha$ interval $[\ell_t, u_t]$, empirical coverage is

$$
\hat c = \frac{1}{T}\sum_{t=1}^{T}\mathbf{1}\{\ell_t \le y_t \le u_t\}
$$

Coverage is a calibration diagnostic and **not** a score, because it is trivially
gamed: the interval $(-\infty, \infty)$ has perfect coverage and zero value.
Read it next to CRPS, never instead of it. A forecast with 90% nominal coverage
that achieves 97% is over-dispersed; one that achieves 70% is overconfident, and
the second failure is the more dangerous of the two.

**References.** Gneiting & Raftery (2007); Hersbach (2000); Matheson & Winkler
(1976) for the original CRPS.

---

## 3. Extreme value theory

Scarcity pricing and infrastructure failure both live in the tail, and the tail
is precisely where a Gaussian assumption is not merely imprecise but
qualitatively wrong — it assigns negligible probability to events that occur.

### 3.1 Why there is a limit law at all

The relevant result is the Pickands–Balkema–de Haan theorem. If the
distribution of block maxima converges to a non-degenerate limit — which is the
case for essentially every distribution used in practice — then as the
threshold $u$ approaches the upper endpoint $x_F$, the conditional distribution
of exceedances converges in distribution:

$$
\Pr(X - u \le y \mid X > u) \;\longrightarrow\;
G_{\xi,\beta}(y) =
\begin{cases}
1 - \left(1 + \xi y/\beta\right)^{-1/\xi}, & \xi \ne 0 \\
1 - \exp(-y/\beta), & \xi = 0
\end{cases}
$$

This is the generalized Pareto family, and the convergence is the reason the
approach works at all: it means we do not have to know the parent distribution
to model its tail, only to choose a threshold high enough for the limit to have
taken effect.

The shape parameter $\xi$ sorts the world into three cases:

| $\xi$ | Tail | Behavior | Examples |
|---|---|---|---|
| $> 0$ | heavy | power law, moments above $1/\xi$ diverge | price spikes, wind gusts, flood |
| $= 0$ | light | exponential decay | many aggregate processes |
| $< 0$ | bounded | finite upper endpoint $u - \beta/\xi$ | physically capped quantities |

The middle case is the boundary, approached as a limit from either side, and
`gpd_moment_fit` returns $\hat\xi \approx 0$ for exponential data — which is
what `test_pot_and_gpd_fit` asserts.

### 3.2 The moment estimator, derived

For $\xi < 1/2$ the GPD has finite mean and variance:

$$
\mathbb{E}[Y] = \frac{\beta}{1 - \xi}, \qquad
\operatorname{Var}(Y) = \frac{\beta^2}{(1-\xi)^2(1-2\xi)}
$$

Form the ratio of the second expression to the square of the first — the
squared coefficient of variation — and the scale cancels:

$$
\frac{\operatorname{Var}(Y)}{\mathbb{E}[Y]^2} = \frac{1}{1 - 2\xi}
$$

Solving for $\xi$ and substituting back for $\beta$ gives the method-of-moments
estimator, in the form implemented:

$$
\hat\xi = \frac{1}{2}\left(1 - \frac{\bar y^{\,2}}{s^2}\right), \qquad
\hat\beta = \frac{1}{2}\,\bar y\left(\frac{\bar y^{\,2}}{s^2} + 1\right)
$$

It is cheap, has a closed form, and needs no starting values. It also inherits
the restriction $\xi < 1/2$ from the variance it uses, and it is less efficient
than maximum likelihood. Keep it as a cross-check against `gpd_mle`: the two
disagreeing by much indicates the threshold is wrong, not that one estimator
is broken.

### 3.2a Maximum likelihood, and an interval that is not symmetric

`gpd_mle` maximizes the GPD log-likelihood directly. One implementation
detail is load-bearing: the negative log-likelihood returns $+\infty$ outside
the support rather than a finite value, because a finite penalty is something
an optimizer will happily walk toward when the gradient points that way.

The shape parameter is the single number deciding how heavy the tail is, and
it is estimated from the handful of observations above the threshold, so a
point estimate without an interval says very little. `gpd_profile_interval`
inverts the likelihood-ratio test:

$$
\left\{\xi : \; \ell_p(\xi) \ge \ell(\hat\xi, \hat\beta)
   - \tfrac12 \chi^2_{1, 1-\alpha} \right\},
\qquad
\ell_p(\xi) = \max_{\beta} \ell(\xi, \beta)
$$

with $\beta$ re-optimized at every $\xi$ on the grid.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/profile-likelihood-dark.svg">
  <img alt="Profile log-likelihood against the GPD shape parameter, with a horizontal cut at the chi-squared threshold. The profile interval is visibly asymmetric, extending further above the maximum-likelihood estimate than below it, with a symmetric Wald interval overlaid for comparison." src="figures/profile-likelihood-light.svg">
</picture>

The asymmetry is not a quirk of one sample. The log-likelihood in $\xi$ is
skewed because a heavier tail is always *less* sharply ruled out by a finite
sample than a lighter one — there is simply less evidence against it. On the
180 exceedances plotted, the upper arm of the profile interval is 1.37 times
the lower, and the Wald interval sits below the profile at both ends. A
symmetric interval therefore understates how heavy the tail might be, which
is the direction that matters when the number feeds a reserve or a capital
requirement.

### 3.3 The Hill estimator, and the choice of $k$

Restrict to $\xi > 0$, where the tail is regularly varying:
$\Pr(X > x) = x^{-\alpha}L(x)$ with $L$ slowly varying and $\alpha = 1/\xi$.
Conditional on exceeding a high threshold, $\log(X/u)$ is approximately
exponential with rate $\alpha$, and the maximum-likelihood estimate of an
exponential rate is the reciprocal of the sample mean. Using the $k$-th largest
observation as the threshold:

$$
\hat\alpha_{\text{Hill}} = \left(\frac{1}{k}\sum_{i=1}^{k-1}
\log\frac{x_{(i)}}{x_{(k)}}\right)^{-1}
$$

where $x_{(1)} \ge \cdots \ge x_{(k)}$ are the upper order statistics.

Everything then depends on $k$, and no estimator can choose it for you:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hill-plot-dark.svg">
  <img alt="Hill estimate of the tail index against k, for Pareto data with true alpha 2.5. The estimate is noisy for small k, settles near the true value for k between roughly 1200 and 3000, and drifts away as k grows further." src="figures/hill-plot-light.svg">
</picture>

Small $k$ uses only the most extreme observations: unbiased, because they are
genuinely in the tail, but noisy, because there are few of them. Large $k$
reaches down into the body of the distribution, where the power-law
approximation does not hold, and the estimate becomes biased. The standard
practice is to read the stable region off a plot like this one — which is a
judgment, and should be reported as one.

**References.** Pickands (1975); Balkema & de Haan (1974); Hill (1975); Coles
(2001), §4; Embrechts, Klüppelberg & Mikosch (1997), §6 for the regular
variation argument.

---

## 4. Changepoint detection

### 4.1 CUSUM is a sequential likelihood ratio test

The slack parameter is usually presented as a tuning knob. It is not — it falls
out of the likelihood ratio, and seeing where it comes from is the easiest way
to choose it.

Test $H_0: y_t \sim \mathcal{N}(\mu_0, \sigma^2)$ against
$H_1: y_t \sim \mathcal{N}(\mu_0 + \delta\sigma, \sigma^2)$. The
log-likelihood ratio contributed by one observation is

$$
\ell_t = \log\frac{f_1(y_t)}{f_0(y_t)}
= \frac{\delta}{\sigma}\left(y_t - \mu_0\right) - \frac{\delta^2}{2}
= \delta\left(z_t - \frac{\delta}{2}\right)
$$

writing $z_t = (y_t - \mu_0)/\sigma$ for the standardized observation. Page's
sequential test accumulates these and resets at zero, so with the positive
factor $\delta$ absorbed into the threshold,

$$
C^+_t = \max\big(0,\; C^+_{t-1} + z_t - k\big), \qquad k = \frac{\delta}{2}
$$

So **the slack is half the shift you want to detect**, and it is not a
heuristic — it is the point at which the log-likelihood ratio changes sign. The
two-sided version runs a mirrored statistic $C^-_t$ for downward shifts, and
signals when either crosses.

### 4.2 Two ways to get this wrong

Both are in the implementation's signature because both are easy to do by
accident.

**Omitting the slack.** With $k = 0$ the recursion becomes a reflected random
walk. Its maximum over $T$ steps grows like $\sqrt{T}$, so for any fixed
threshold $h$ the probability of a false alarm tends to one as the series
lengthens. The detector does not become unreliable gradually; it becomes
useless asymptotically.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cusum-dark.svg">
  <img alt="Top: a series whose mean shifts by four sigma at period 300. Bottom: the CUSUM statistic with and without slack, on a symlog scale. Without slack it wanders to 34 and crosses the threshold at period 74, a false alarm. With slack it stays near zero and first crosses at period 302, two periods after the true shift." src="figures/cusum-light.svg">
</picture>

Same data, same threshold. Without slack, the statistic crosses at $t = 74$ —
226 periods before anything happened. With $k = 0.75$ it sits near zero through
the null period and crosses at $t = 302$, two periods after the real shift.

**Estimating $\mu_0$ from the whole sample.** If the in-control mean is taken
as the mean of all the data, a series that shifts *up* halfway through appears
to *start* below its own average. Every early observation then contributes a
negative $z_t$ to the downward statistic, and the detector fires near $t = 0$ —
pointing at the wrong end of the series. `cusum` therefore estimates $\mu_0$
and $\sigma_0$ from a burn-in window, 10% of the series by default, and
`test_whole_sample_standardization_would_misfire` pins the bad behavior so a
future refactor cannot reintroduce it.

### 4.3 Why this one is JIT-compiled

$C^+_t$ depends on $C^+_{t-1}$. There is no vectorized form, and no array
backend — threads, GPU or cluster — can help with a dependency chain. It is the
one place in the library where a Python loop is unavoidable, so numba compiles
it when available: 578 ms to 9.3 ms at $10^6$ samples, with the interpreted
path tested to produce identical detections.

**References.** Page (1954); Lorden (1971) for the optimality of the
reset-at-zero form; Montgomery (2013), §9.

---

## 5. The scenario contract

A `ScenarioSet` is an equally-weighted ensemble $\{x^{(s)}_{1:T}\}_{s=1}^{S}$
over a shared index, carrying its physical unit.

**Why equal weights.** Weighted ensembles push a correctness obligation onto
every downstream consumer, and a consumer that silently ignores the weights
produces a plausible wrong number rather than an error. Scenario reduction in
[`arb`](https://github.com/joe-hagerty-dsml/arb) therefore returns explicit
probabilities *alongside* representatives rather than reweighting in place — the
weights travel as data, where they can be checked.

**Why the unit is mandatory.** The expensive mistake in this domain is passing
MW where USD/MWh is expected. It is dimensionally wrong, numerically plausible,
and invisible three libraries downstream. `arb` refuses a non-price
`ScenarioSet`, which only works if the field is always populated — so
construction fails without it.

---

## 6. Floating point, precision, and when to trade it

The library computes in `float64` by default and will not reduce that silently.

On consumer GPUs the trade is large: Turing and Ada run double precision at
1/32 and 1/64 of single-precision rate, so `float32` can be worth up to 40× on
dense linear algebra. The cost is roughly nine significant decimal digits —
from about sixteen to about seven.

Where that is acceptable: forecast ensembles, scoring, exploratory sweeps.
Anywhere the output is itself uncertain at the third digit, the fourth through
sixteenth were never informative.

Where it is not: revenue ledgers, and any quantity accumulated over thousands
of periods. A state-of-charge balance stepped hourly over a year is 8,760
additions, and in single precision the rounding error random-walks to something
that shows up in the fourth significant figure of the final answer. The
mitigation is not better arithmetic, its a different dtype — which is why the
choice is explicit:

```python
bk.set_backend("cupy", precision="float32")   # asked for, never assumed
```

---

## Bibliography

1. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering*, 82(1), 35–45.
2. Anderson, B. D. O., & Moore, J. B. (1979). *Optimal Filtering*. Prentice-Hall.
3. Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
4. Matheson, J. E., & Winkler, R. L. (1976). Scoring Rules for Continuous Probability Distributions. *Management Science*, 22(10), 1087–1096.
5. Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *JASA*, 102(477), 359–378.
6. Hersbach, H. (2000). Decomposition of the Continuous Ranked Probability Score for Ensemble Prediction Systems. *Weather and Forecasting*, 15(5), 559–570.
7. Pickands, J. (1975). Statistical Inference Using Extreme Order Statistics. *Annals of Statistics*, 3(1), 119–131.
8. Balkema, A. A., & de Haan, L. (1974). Residual Life Time at Great Age. *Annals of Probability*, 2(5), 792–804.
9. Hill, B. M. (1975). A Simple General Approach to Inference About the Tail of a Distribution. *Annals of Statistics*, 3(5), 1163–1174.
10. Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). *Modelling Extremal Events for Insurance and Finance*. Springer.
11. Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
12. Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
13. Lorden, G. (1971). Procedures for Reacting to a Change in Distribution. *Annals of Mathematical Statistics*, 42(6), 1897–1908.
14. Montgomery, D. C. (2013). *Introduction to Statistical Quality Control* (7th ed.). Wiley.
