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
def fig_hill(mode: str) -> None:
    rng = np.random.default_rng(0)
    alpha_true = 2.5
    x = (1 - rng.random(20_000)) ** (-1 / alpha_true)
    ks = np.unique(np.linspace(50, 8000, 120).astype(int))
    est = np.array([hill_estimator(x, k=int(k)) for k in ks])

    fig, ax, t = styled(mode)
    ax.plot(ks, est, color=t["s1"], linewidth=2.0)
    ax.axhline(alpha_true, color=t["s3"], linewidth=2.0, linestyle="--")
    ax.axvspan(1200, 3000, color=t["s1"], alpha=0.10, linewidth=0)
    ax.annotate(
        f"true α = {alpha_true}",
        xy=(ks[-1], alpha_true),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        color=t["s3"],
        fontsize=10,
        fontweight="bold",
    )
    ax.annotate(
        "stable region",
        xy=(2100, est.max() * 0.97),
        ha="center",
        color=t["ink2"],
        fontsize=9,
    )
    ax.set_xlabel("k (number of upper order statistics)")
    ax.set_ylabel("estimated tail index α̂")
    ax.set_title(
        "Too few order statistics is noisy; too many is biased",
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
        colour = t["s1"] if label == "with slack" else t["s2"]
        bottom.scatter(
            [idx], [threshold], s=42, color=colour, zorder=6, edgecolor=t["surface"], linewidth=1.5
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
    sizes = [64, 128, 256, 512, 1024, 2048]
    periods = 168
    rng = np.random.default_rng(0)
    obs = rng.normal(40, 12, periods)
    pairwise, sorted_ = [], []
    for s in sizes:
        ens = rng.normal(40, 12, (s, periods))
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


FIGURES = {
    "sharpness": fig_sharpness,
    "kalman": fig_kalman,
    "hill-plot": fig_hill,
    "cusum": fig_cusum,
    "crps-complexity": fig_complexity,
}


def main() -> None:
    for name, fn in FIGURES.items():
        for mode in ("light", "dark"):
            fn(mode)
        print(f"  {name}-light.svg / {name}-dark.svg")
    print(f"{len(FIGURES)} figures written to {OUT}")


if __name__ == "__main__":
    main()
