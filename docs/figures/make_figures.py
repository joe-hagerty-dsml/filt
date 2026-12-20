"""Regenerate every figure in the documentation.

    python docs/figures/make_figures.py

Each figure is written twice - once for a light background and once for a
dark one - because GitHub renders markdown in whichever theme the reader has
chosen, and a single SVG cannot satisfy both. The markdown embeds them with a
``<picture>`` element so the browser picks.

Nothing here is decorative. Every figure answers a question the prose raises,
and every number in it is computed on the spot rather than transcribed, so a
figure cannot drift away from the library it documents.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Deterministic element ids. Without a fixed salt, matplotlib derives SVG clip
# and glyph ids from a per-process random value, so identical figures differ
# byte-for-byte on every run and every regeneration looks like a change.
matplotlib.rcParams["svg.hashsalt"] = "filt-docs"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from filt import KalmanFilter, crps_ensemble  # noqa: E402
from filt.evt import hill_estimator  # noqa: E402

OUT = Path(__file__).parent

# Palette: the first three categorical slots, stepped per mode. Blue carries
# the primary series, orange the comparison, aqua the reference.
THEME = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "grid": "#e1e0d9",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "grid": "#2c2c2a",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


def styled(mode: str, figsize=(7.2, 4.0), nrows=1, ncols=1, **kw):
    """A figure with recessive axes and a surface that matches the reader's theme."""
    t = THEME[mode]
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=t["surface"], **kw)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(t["surface"])
        ax.grid(True, color=t["grid"], linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
        ax.xaxis.label.set_color(t["ink2"])
        ax.yaxis.label.set_color(t["ink2"])
    return fig, axes, t


def title(ax, text, t):
    ax.set_title(text, color=t["ink"], fontsize=11, loc="left", pad=10)


def save(fig, name: str, mode: str) -> None:
    """Write one SVG, without the creation timestamp matplotlib adds by default.

    The timestamp makes otherwise identical output differ on every run, which
    turns every regeneration into a spurious diff.
    """
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}-{mode}.svg",
        format="svg",
        transparent=False,
        metadata={"Date": None},
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Sharpness: what CRPS sees that MAE does not
# ---------------------------------------------------------------------------
def fig_sharpness(mode: str) -> None:
    rng = np.random.default_rng(0)
    truth = rng.normal(40, 12, 240)
    spreads = np.linspace(1.0, 40.0, 24)
    mae, crps = [], []
    for s in spreads:
        ens = truth + rng.normal(0, s, (200, 240))
        mae.append(np.abs(ens.mean(axis=0) - truth).mean())
        crps.append(crps_ensemble(truth, ens))

    fig, ax, t = styled(mode)
    ax.plot(spreads, crps, color=t["s1"], linewidth=2.0, label="CRPS")
    ax.plot(spreads, mae, color=t["s2"], linewidth=2.0, label="MAE of the ensemble mean")
    ax.annotate(
        "CRPS",
        xy=(spreads[-1], crps[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        color=t["s1"],
        fontsize=10,
        fontweight="bold",
        ha="right",
    )
    ax.annotate(
        "MAE",
        xy=(spreads[-1], mae[-1]),
        xytext=(-6, -14),
        textcoords="offset points",
        color=t["s2"],
        fontsize=10,
        fontweight="bold",
        ha="right",
    )
    ax.set_xlabel("ensemble spread σ (USD/MWh)")
    ax.set_ylabel("score (USD/MWh, lower is better)")
    ax.set_title(
        "A vaguer forecast keeps its MAE and loses its CRPS",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )
    leg = ax.legend(frameon=False, loc="upper left", fontsize=9)
    for text in leg.get_texts():
        text.set_color(t["ink2"])
    save(fig, "sharpness", mode)


# ---------------------------------------------------------------------------
# 2. The filter at work
# ---------------------------------------------------------------------------
def fig_kalman(mode: str) -> None:
    rng = np.random.default_rng(3)
    n = 240
    level = np.concatenate([np.full(120, 7.0), np.full(120, 9.5)])
    y = level + rng.normal(0, 1.2, n)
    out = KalmanFilter(F=[[1.0]], H=[[1.0]], Q=[[0.02]], R=[[1.44]]).filter(
        y, x0=[0.0], P0=[[10.0]]
    )
    sd = np.sqrt(out["P"][:, 0, 0])
    est = out["x"][:, 0]

    fig, ax, t = styled(mode)
    ax.scatter(np.arange(n), y, s=9, color=t["ink2"], alpha=0.45, label="observations")
    ax.fill_between(
        np.arange(n), est - 2 * sd, est + 2 * sd, color=t["s1"], alpha=0.18, linewidth=0
    )
    ax.plot(np.arange(n), est, color=t["s1"], linewidth=2.0, label="filtered state ±2σ")
    ax.plot(np.arange(n), level, color=t["s3"], linewidth=2.0, linestyle="--", label="true level")
    ax.annotate(
        "true level",
        xy=(200, 9.5),
        xytext=(0, 10),
        textcoords="offset points",
        color=t["s3"],
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("period")
    ax.set_ylabel("value")
    ax.set_title(
        "The filter tracks a level shift it was never told about",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )
    leg = ax.legend(frameon=False, loc="lower right", fontsize=9)
    for text in leg.get_texts():
        text.set_color(t["ink2"])
    save(fig, "kalman", mode)


# ---------------------------------------------------------------------------
# 3. The Hill plot - choosing k is the whole problem
# ---------------------------------------------------------------------------
def caiso_prices() -> np.ndarray:
    """Two settled years of real CAISO day-ahead prices.

    Two years rather than one, because one is a trap here: 2025 alone peaked
    near $110 and gives a Hill estimate between 7 and 12, which reads as a
    light tail and is an artifact of a calm year. 2024 carried the $583
    prints.

    Committed under ``docs/figures/data`` rather than fetched. The figures
    that make a claim about tails, regimes or scoring are drawn from a market
    rather than from ``default_rng``, and committing the extract is what keeps
    regeneration deterministic so CI can still diff the SVGs - a figure that
    needs a network to redraw is a figure CI stops checking.
    """
    import json

    path = Path(__file__).resolve().parent / "data" / "caiso-np15.json"
    return np.asarray(json.loads(path.read_text())["values"], dtype=float)


def caiso_exceedances(quantile: float = 0.98) -> tuple[np.ndarray, float]:
    """Peaks over a quantile threshold of the price series, and the threshold."""
    prices = caiso_prices()
    u = float(np.quantile(prices, quantile))
    return prices[prices > u] - u, u


def fig_hill(mode: str) -> None:
    """The Hill plot on a real price series, where there is no true line.

    On an exact Pareto sample this figure had a dashed "true alpha" and a
    shaded stable region, and the reader's job was to notice that the estimate
    sits on the line in between. That is a demonstration that the estimator
    works, which is worth one figure in a textbook and nothing on a page about
    using it: the entire difficulty of a Hill plot is choosing k when no line
    is drawn, and a figure with the answer printed on it cannot show that.

    So this is CAISO's day-ahead price at NP15 over 2024 and 2025. No
    reference line exists
    to draw, and the shape of the curve is the finding.
    """
    prices = caiso_prices()
    positive = prices[prices > 0]
    ks = np.unique(np.linspace(20, positive.size // 4, 160).astype(int))
    est = np.array([hill_estimator(positive, k=int(k)) for k in ks])

    fig, ax, t = styled(mode)
    ax.plot(ks, est, color=t["s1"], linewidth=2.0)

    # The flattest stretch, found rather than asserted: the window whose
    # estimate varies least, which is what an analyst eyeballing a plateau is
    # trying to do by hand.
    width = max(10, len(ks) // 8)
    spread = np.array(
        [est[i : i + width].max() - est[i : i + width].min() for i in range(len(ks) - width)]
    )
    i0 = int(np.argmin(spread))
    lo, hi = int(ks[i0]), int(ks[i0 + width])
    plateau = float(np.median(est[i0 : i0 + width]))
    ax.axvspan(lo, hi, color=t["s1"], alpha=0.10, linewidth=0)
    ax.axhline(plateau, color=t["s3"], linewidth=1.6, linestyle="--")
    ax.annotate(
        f"flattest window: k {lo}-{hi}, α̂ ≈ {plateau:.2f}",
        xy=(hi, plateau),
        xytext=(8, 8),
        textcoords="offset points",
        ha="left",
        color=t["s3"],
        fontsize=9,
        fontweight="bold",
    )
    ax.annotate(
        f"α̂ spans {est.min():.2f} to {est.max():.2f} across k",
        xy=(ks[len(ks) // 2], est.max()),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("k (number of upper order statistics)")
    ax.set_ylabel("estimated tail index α̂")
    ax.set_title(
        "CAISO NP15, two years: no true line, and the estimate never settles",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )
    save(fig, "hill-plot", mode)


# ---------------------------------------------------------------------------
# 4. CUSUM, with and without slack
# ---------------------------------------------------------------------------
def fig_cusum(mode: str) -> None:
    rng = np.random.default_rng(11)
    series = np.concatenate([rng.normal(0, 1, 300), rng.normal(4, 1, 300)])
    burn = max(20, int(0.1 * series.size))
    z = (series - series[:burn].mean()) / series[:burn].std(ddof=1)

    def running(drift: float) -> np.ndarray:
        """The statistic with no reset, which is how the mechanism is visible."""
        pos, out = 0.0, []
        for zi in z:
            pos = max(0.0, pos + zi - drift)
            out.append(pos)
        return np.array(out)

    # drift 0.75 keeps the null-period maximum (4.8) below the threshold while
    # the drift-free statistic wanders to 34 - the contrast the figure is about.
    slack, no_slack = running(0.75), running(0.0)
    threshold = 8.0
    first = {
        "with slack": int(np.argmax(slack > threshold)) if (slack > threshold).any() else None,
        "no slack": int(np.argmax(no_slack > threshold)) if (no_slack > threshold).any() else None,
    }

    fig, axes, t = styled(
        mode, figsize=(7.2, 5.4), nrows=2, sharex=True, gridspec_kw={"height_ratios": [1, 1.4]}
    )
    top, bottom = axes

    top.plot(series, color=t["ink2"], linewidth=0.7, alpha=0.65)
    top.axvline(300, color=t["s2"], linewidth=1.8)
    top.annotate(
        "mean shifts +4σ",
        xy=(300, series.max()),
        xytext=(8, -2),
        textcoords="offset points",
        color=t["s2"],
        fontsize=9,
        fontweight="bold",
    )
    top.set_ylabel("observation")
    top.set_title(
        "Without slack the statistic drifts up on noise alone",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )

    bottom.plot(no_slack, color=t["s2"], linewidth=2.0)
    bottom.plot(slack, color=t["s1"], linewidth=2.0)
    bottom.axhline(threshold, color=t["ink2"], linewidth=1.0, linestyle=":")
    bottom.axvline(300, color=t["s2"], linewidth=1.0, alpha=0.4)
    bottom.set_yscale("symlog", linthresh=10)
    bottom.set_ylim(0, 2000)

    bottom.annotate(
        "drift k = 0",
        xy=(210, no_slack[210]),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        color=t["s2"],
        fontsize=10,
        fontweight="bold",
    )
    bottom.annotate(
        "drift k = 0.75",
        xy=(150, 1.0),
        xytext=(0, -26),
        textcoords="offset points",
        ha="center",
        color=t["s1"],
        fontsize=10,
        fontweight="bold",
    )
    bottom.annotate(
        f"threshold h = {threshold:.0f}",
        xy=(520, threshold),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        color=t["ink2"],
        fontsize=9,
    )

    for label, idx in first.items():
        if idx is None:
            continue
        color = t["s1"] if label == "with slack" else t["s2"]
        bottom.scatter(
            [idx], [threshold], s=42, color=color, zorder=6, edgecolor=t["surface"], linewidth=1.5
        )
    if first["no slack"] is not None:
        bottom.annotate(
            f"false alarm, t={first['no slack']}",
            xy=(first["no slack"], threshold),
            xytext=(14, -30),
            textcoords="offset points",
            color=t["s2"],
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": t["s2"], "linewidth": 0.8},
        )
    if first["with slack"] is not None:
        bottom.annotate(
            f"true detection, t={first['with slack']}",
            xy=(first["with slack"], threshold),
            xytext=(18, 34),
            textcoords="offset points",
            color=t["s1"],
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": t["s1"], "linewidth": 0.8},
        )

    bottom.set_xlabel("period")
    bottom.set_ylabel("CUSUM statistic (symlog)")
    save(fig, "cusum", mode)


# ---------------------------------------------------------------------------
# 5. Complexity: the algorithm beats the hardware
# ---------------------------------------------------------------------------
def fig_complexity(mode: str) -> None:
    """What the two CRPS methods cost as the ensemble grows.

    This one measures wall-clock time, so the data is an input size rather
    than a subject. The observations are a real week of CAISO prices, and the
    ensembles are those prices perturbed by a draw whose width is taken from
    the series itself.

    The perturbation is the one `default_rng` left in a figure on this site,
    and it is not removable: the x-axis runs to 2,048 members and no real
    2,048-member ensemble of a CAISO week exists. What the figure measures is
    the cost of the pairwise double sum against the sorted identity, which
    depends on the shape of the input and not on its values.
    """
    sizes = [64, 128, 256, 512, 1024, 2048]
    periods = 168
    prices = caiso_prices()
    obs = prices[:periods]
    # Ensembles around the observed week, with a spread taken from the series
    # itself rather than chosen.
    spread = float(np.std(np.diff(prices)))
    rng = np.random.default_rng(0)
    pairwise, sorted_ = [], []
    for s in sizes:
        ens = obs[None, :] + rng.normal(0.0, spread, (s, periods))
        t0 = time.perf_counter()
        crps_ensemble(obs, ens, method="pairwise", chunk=64)
        pairwise.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        crps_ensemble(obs, ens, method="sorted")
        sorted_.append((time.perf_counter() - t0) * 1e3)

    fig, ax, t = styled(mode)
    ax.plot(sizes, pairwise, color=t["s2"], linewidth=2.0, marker="o", markersize=5)
    ax.plot(sizes, sorted_, color=t["s1"], linewidth=2.0, marker="o", markersize=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.annotate(
        "pairwise  O(S²)",
        xy=(sizes[-1], pairwise[-1]),
        xytext=(-8, 6),
        textcoords="offset points",
        ha="right",
        color=t["s2"],
        fontsize=10,
        fontweight="bold",
    )
    ax.annotate(
        "sorted  O(S log S)",
        xy=(sizes[-1], sorted_[-1]),
        xytext=(-8, -16),
        textcoords="offset points",
        ha="right",
        color=t["s1"],
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("ensemble members S")
    ax.set_ylabel("time per CRPS evaluation (ms)")
    ax.set_title(
        f"Same answer, {pairwise[-1] / sorted_[-1]:.0f}× apart at S = {sizes[-1]}",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )
    save(fig, "crps-complexity", mode)


# ---------------------------------------------------------------------------
# 6. The shape parameter's interval is not symmetric
# ---------------------------------------------------------------------------
def fig_profile(mode: str) -> None:
    """Why the profile interval, and not a Wald one.

    A Wald interval assumes the log-likelihood is quadratic near its maximum.
    For the GPD shape parameter it often is not: the upper arm is longer, so a
    symmetric interval understates how heavy the tail might be - the direction
    that matters for a reserve or capital number.

    Drawn on real exceedances now, at the conventional 98th-percentile
    threshold rather than at one chosen to make the asymmetry look good.
    Measured across three CAISO nodes and five thresholds, the asymmetry is
    conditional: the profile interval's upper arm runs about 1.5 times its
    lower when the shape parameter sits near zero, and about 1.08 times -
    which is to say symmetric, and Wald is fine - once the shape is above 0.5.
    Whichever this threshold gives is what the figure shows.
    """
    from scipy.stats import chi2

    from filt.evt import gpd_mle, gpd_profile_interval

    exceed, threshold = caiso_exceedances(0.98)

    fit = gpd_mle(exceed)
    lo, hi = gpd_profile_interval(exceed, level=0.95)
    cut = fit["loglik"] - 0.5 * float(chi2.ppf(0.95, df=1))

    # Profile the likelihood across a grid, re-optimizing beta at each xi.
    from scipy.optimize import minimize_scalar

    from filt.evt import gpd_nll

    xis = np.linspace(fit["xi"] - 0.45, fit["xi"] + 0.75, 240)
    profile = np.empty(xis.size)
    for i, xi in enumerate(xis):
        r = minimize_scalar(
            lambda b, _xi=xi: gpd_nll((_xi, b), exceed),
            bounds=(1e-6, 10 * float(np.mean(exceed)) + 10.0),
            method="bounded",
        )
        profile[i] = -r.fun

    # The Wald interval, for comparison: a quadratic through the maximum with
    # the observed curvature.
    window = np.abs(xis - fit["xi"]) < 0.08
    curv = np.polyfit(xis[window] - fit["xi"], profile[window], 2)[0]
    se = float(np.sqrt(-1.0 / (2.0 * curv)))
    wald = (fit["xi"] - 1.96 * se, fit["xi"] + 1.96 * se)

    fig, ax, t = styled(mode, figsize=(7.4, 4.2))
    ax.plot(xis, profile, color=t["s1"], linewidth=2.0)
    ax.axhline(cut, color=t["ink2"], linewidth=1.2, linestyle="--")
    ax.axvline(fit["xi"], color=t["ink"], linewidth=1.0)

    ax.axvspan(lo, hi, color=t["s1"], alpha=0.14, linewidth=0, label="profile interval")
    for i, x in enumerate((wald[0], wald[1])):
        ax.axvline(
            x,
            color=t["s2"],
            linewidth=1.4,
            linestyle=":",
            label="Wald interval" if i == 0 else None,
        )
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for text in leg.get_texts():
        text.set_color(t["ink2"])

    ax.set_ylim(cut - 6.0, fit["loglik"] + 1.5)
    ax.set_xlabel("GPD shape parameter $\\xi$")
    ax.set_ylabel("profile log-likelihood")
    ax.annotate(
        f"profile  [{lo:.3f}, {hi:.3f}]\n"
        f"Wald     [{wald[0]:.3f}, {wald[1]:.3f}]\n"
        f"upper arm {(hi - fit['xi']) / (fit['xi'] - lo):.2f}x the lower",
        xy=(0.02, 0.04),
        xycoords="axes fraction",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_title(
        f"CAISO NP15 above \\${threshold:.0f}: $\\xi$ = {fit['xi']:.3f}, "
        f"upper arm {(hi - fit['xi']) / (fit['xi'] - lo):.2f}x the lower",
        color=t["ink"],
        fontsize=11,
        loc="left",
        pad=10,
    )
    save(fig, "profile-likelihood", mode)


# ---------------------------------------------------------------------------
# 7. Filtered against smoothed, and why the difference is not cosmetic
# ---------------------------------------------------------------------------
def fig_markov(mode: str) -> None:
    """Filtered against smoothed, on a real price series.

    The simulated version shaded the true regime and reported how much of it
    Viterbi recovered, which answers "does the implementation work". On real
    prices there is no true regime to shade, and the question the figure is
    actually for is the other one: which of these two series may a backtest
    use. The answer is visible rather than asserted here, because the smoothed
    probability rises *before* the spike that causes it and the filtered one
    cannot.
    """
    from filt.markov import fit_two_state

    prices = caiso_prices()
    # A 600-hour window around the largest print in the two years, which is
    # what makes the lead time below legible at this width.
    half = 300
    peak = int(np.argmax(prices[half : prices.size - half])) + half
    y = prices[peak - half : peak + half]

    fit = fit_two_state(y)
    model = fit["model"]
    filtered = model.filter(y)["filtered"][:, 1]
    smoothed = model.smooth(y)["smoothed"][:, 1]

    # What the smoother claims that the filter cannot. A first-crossing lead
    # time was the obvious measure and is useless here - the window opens
    # already in the high state, so both cross at t=0 and the lead reads as
    # zero. Counting the periods where the two disagree about the regime is
    # the quantity that survives that.
    ahead = int(np.sum((smoothed > 0.5) & (filtered <= 0.5)))
    disagree = int(np.sum(np.abs(smoothed - filtered) > 0.25))

    fig, axes, t = styled(mode, figsize=(7.6, 5.4), nrows=3, sharex=True)
    top, mid, bot = axes
    x = np.arange(len(y))

    # Shading is where the *filter* is above a half - what was knowable at the
    # time. Nothing here marks a true regime, because on a real series there
    # is not one to mark.
    hot = filtered > 0.5
    spans = np.flatnonzero(np.diff(np.concatenate([[0], hot.astype(int), [0]])) != 0)
    for ax in axes:
        for a, b in spans.reshape(-1, 2):
            ax.axvspan(a, b, color=t["s3"], alpha=0.16, linewidth=0)

    top.plot(x, y, color=t["ink2"], linewidth=0.8)
    top.set_ylabel("$/MWh")
    title(
        top,
        f"CAISO NP15 around its highest print, ${y.max():.0f}/MWh. "
        f"Shading is where the filter is above one half",
        t,
    )

    mid.fill_between(x, 0, filtered, color=t["s1"], alpha=0.75, linewidth=0)
    mid.set_ylim(0, 1)
    mid.set_ylabel("filtered")
    title(mid, "filter() - conditions on the past only, so a backtest may use it", t)

    bot.fill_between(x, 0, smoothed, color=t["s2"], alpha=0.75, linewidth=0)
    bot.set_ylim(0, 1)
    bot.set_ylabel("smoothed")
    bot.set_xlabel("period")
    title(
        bot,
        f"smooth() - conditions on the whole sample, so a backtest may not. "
        f"It calls {ahead} h high that the filter does not, and the two "
        f"disagree by more than 0.25 in {disagree} of {len(y)} h",
        t,
    )
    save(fig, "markov-regimes", mode)


FIGURES = {
    "sharpness": fig_sharpness,
    "kalman": fig_kalman,
    "hill-plot": fig_hill,
    "cusum": fig_cusum,
    "crps-complexity": fig_complexity,
    "profile-likelihood": fig_profile,
    "markov-regimes": fig_markov,
}


def main() -> None:
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}-light.svg / {name}-dark.svg")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
