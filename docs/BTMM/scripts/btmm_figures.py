"""
Generate the schematic figures used in the BTMM guideline (docs/BTMM/figures/).

All figures are ILLUSTRATIVE SCHEMATICS built from deterministic synthetic data.
They show the shape of the concepts described in the guideline; they are not
empirical results. To produce the real versions from market data, use the
estimators in `05-testing-btmm-with-data.md`.

Usage:
    python docs/BTMM/scripts/btmm_figures.py

Requires: numpy, matplotlib.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# --- Palette (light surface) -------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"      # series 1 - price
ORANGE = "#eb6834"    # series 2 - 13 EMA / secondary series
AQUA = "#1baf7a"      # series 3
RED = "#e34948"       # series 8 - warning / sweep
VIOLET = "#4a3aa7"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "figure.dpi": 140,
    }
)


def _clean(ax, ylabel=None, xlabel=None):
    ax.tick_params(length=0)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)


def _save(fig, name):
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {path}")


# -----------------------------------------------------------------------------
# 1. Idealised BTMM day: accumulation -> manipulation -> distribution
# -----------------------------------------------------------------------------
def fig_day_cycle():
    rng = np.random.default_rng(7)

    # 5-minute bars from 19:00 ET to 17:00 ET the next day (22 hours).
    n = 22 * 12
    t = np.arange(n)

    def hour_to_idx(h):
        """Hours on a 19:00-anchored clock -> bar index."""
        return int(((h - 19) % 24) * 12)

    box_low, box_high = 1.0800, 1.0824

    # Anchor points: (bar index, price). Geometry is chosen so the trade clears
    # the rule book's 2R minimum to T1 (R21) — a schematic that broke its own
    # rules would teach the wrong thing.
    anchors = [
        (0, 1.0812),
        (hour_to_idx(21), 1.0819),
        (hour_to_idx(23), 1.0805),
        (hour_to_idx(1), 1.0818),
        (hour_to_idx(2), 1.0806),
        (hour_to_idx(2) + 4, 1.0793),   # the sweep: ~7 pips below box low
        (hour_to_idx(2) + 9, 1.0800),   # rejection back inside
        (hour_to_idx(2) + 12, 1.0801),  # 13 EMA reclaim -> entry
        (hour_to_idx(5), 1.0827),       # London expansion, T1 (box high) taken out
        (hour_to_idx(7), 1.0819),       # mid-session pullback
        (hour_to_idx(8), 1.0816),       # NY-open shakeout
        (hour_to_idx(11), 1.0850),      # NY distribution -> T2
        (hour_to_idx(12), 1.0843),      # London close reversal
        (hour_to_idx(14), 1.0846),
        (n - 1, 1.0839),
    ]
    xs = np.array([a[0] for a in anchors])
    ys = np.array([a[1] for a in anchors])
    price = np.interp(t, xs, ys)

    # Texture: small noise, damped inside the Asian box so it reads as a range.
    noise = rng.normal(0, 1.0, n).cumsum()
    noise = (noise - noise.mean()) / (np.abs(noise).max() + 1e-9)
    price = price + noise * 0.00035
    price[: hour_to_idx(2)] = np.clip(price[: hour_to_idx(2)], box_low + 2e-5, box_high - 2e-5)

    # Light smoothing so the schematic reads as a price path, not a polyline.
    kernel = np.ones(3) / 3
    price = np.convolve(np.pad(price, 1, mode="edge"), kernel, mode="valid")

    ema13 = np.zeros(n)
    alpha = 2 / (13 + 1)
    ema13[0] = price[0]
    for i in range(1, n):
        ema13[i] = alpha * price[i] + (1 - alpha) * ema13[i - 1]

    fig, ax = plt.subplots(figsize=(12, 6.2))

    # Session bands
    bands = [
        (0, hour_to_idx(2), "#f0efec", "ACCUMULATION\nAsian session"),
        (hour_to_idx(2), hour_to_idx(8), "#e8f0fb", "MANIPULATION → expansion\nLondon"),
        (hour_to_idx(8), hour_to_idx(12), "#e6f5ef", "DISTRIBUTION\nNew York"),
        (hour_to_idx(12), n - 1, "#f5f4f1", "Drift / wrap"),
    ]
    for x0, x1, color, label in bands:
        ax.axvspan(x0, x1, color=color, zorder=0)
        ax.text(
            (x0 + x1) / 2, 1.0, label, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.5, color=INK_2, linespacing=1.4,
        )

    # Asian box
    ax.add_patch(
        Rectangle(
            (0, box_low), hour_to_idx(2), box_high - box_low,
            facecolor="none", edgecolor=MUTED, linestyle="--", linewidth=1.2, zorder=2,
        )
    )
    ax.hlines([box_low, box_high], 0, n - 1, color=MUTED, linestyle=":", linewidth=1.1, zorder=2)
    ax.text(n - 2, box_low, " box low (sell-side liquidity)", va="center", fontsize=8, color=MUTED)

    # Price and the 13 EMA
    ax.plot(t, price, color=BLUE, linewidth=2.0, zorder=4, label="Price (5m)")
    ax.plot(t, ema13, color=ORANGE, linewidth=2.0, zorder=3, label='13 EMA ("ketchup")')

    sweep_i = hour_to_idx(2) + 4
    entry_i = hour_to_idx(2) + 12
    exit_i, t2 = hour_to_idx(11), 1.0850

    # Risk / target geometry
    stop = price[sweep_i] - 0.00025
    entry = price[entry_i]
    r = entry - stop

    ax.add_patch(
        Rectangle(
            (entry_i, stop), 20, r, facecolor=RED, alpha=0.10, edgecolor="none", zorder=1,
        )
    )
    ax.annotate(
        "", xy=(entry_i + 20, entry), xytext=(entry_i + 20, stop),
        arrowprops=dict(arrowstyle="<->", color=INK_2, linewidth=1.2),
    )
    ax.text(entry_i + 23, (entry + stop) / 2, "1R", ha="left", va="center",
            fontsize=8.5, color=INK_2)

    ax.hlines(stop, entry_i, n - 1, color=RED, linewidth=1.2, linestyle="-.")
    ax.text(n - 2, stop, " stop", va="center", fontsize=8, color=RED)
    ax.text(n - 2, box_high, f" box high = T1  ({(box_high - entry) / r:.1f}R)",
            va="center", fontsize=8, color=AQUA)
    ax.hlines(t2, entry_i, n - 1, color=AQUA, linewidth=1.2, linestyle="-.")
    ax.text(n - 2, t2, f" T2  ~70% ADR  ({(t2 - entry) / r:.1f}R)",
            va="center", fontsize=8, color=AQUA)

    # Event annotations
    ax.scatter([sweep_i], [price[sweep_i]], s=70, color=RED, zorder=6,
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        "1. STOP HUNT\nbox low swept, then rejected\n(02:00–03:00 ET)",
        xy=(sweep_i, price[sweep_i]), xytext=(sweep_i - 62, 1.0787),
        fontsize=8.5, color=INK, linespacing=1.4,
        arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.4),
    )

    ax.scatter([entry_i], [price[entry_i]], s=70, color=AQUA, zorder=6,
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        "2. ENTRY\nclose back above the 13 EMA;\nstop below the sweep wick",
        xy=(entry_i, price[entry_i]), xytext=(entry_i + 34, 1.07935),
        fontsize=8.5, color=INK, linespacing=1.4,
        arrowprops=dict(arrowstyle="->", color=AQUA, linewidth=1.4),
    )

    ax.scatter([exit_i], [t2], s=70, color=VIOLET, zorder=6,
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        "3. EXIT — ADR ~80% used,\nmomentum divergence at the PFH",
        xy=(exit_i, t2), xytext=(hour_to_idx(8) + 2, 1.08545),
        fontsize=8.5, color=INK, linespacing=1.4,
        arrowprops=dict(arrowstyle="->", color=VIOLET, linewidth=1.4),
    )

    ticks = [hour_to_idx(h) for h in [19, 22, 1, 2, 5, 8, 11, 14]]
    labels = ["19:00", "22:00", "01:00", "02:00", "05:00", "08:00", "11:00", "14:00"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(0, n - 1)
    ax.set_ylim(1.0784, 1.08625)
    ax.set_title(
        "The idealised BTMM day — accumulation, manipulation, distribution",
        loc="left", fontsize=13, color=INK, pad=62,
    )
    ax.text(
        0, 1.125, "Schematic on synthetic data. New York time; BTMM day runs 17:00 → 17:00 ET.",
        transform=ax.transAxes, fontsize=8.5, color=MUTED,
    )
    _clean(ax, ylabel="Price", xlabel="New York time")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2,
                    frameon=False, fontsize=9)
    for txt in leg.get_texts():
        txt.set_color(INK_2)
    _save(fig, "btmm_day_cycle.png")


# -----------------------------------------------------------------------------
# 2. Intraday volatility profile (H4)
# -----------------------------------------------------------------------------
def fig_intraday_profile():
    # 96 fifteen-minute buckets on a 17:00-anchored day.
    idx = np.arange(96)
    hours = (17 + idx * 0.25) % 24

    def bump(centre, width, height):
        d = np.minimum(np.abs(hours - centre), 24 - np.abs(hours - centre))
        return height * np.exp(-0.5 * (d / width) ** 2)

    profile = (
        0.45
        + bump(20.0, 1.1, 0.35)   # Tokyo open
        + bump(3.0, 1.0, 1.25)    # London open
        + bump(9.0, 1.2, 1.45)    # NY open / overlap
        + bump(11.5, 0.7, 0.45)   # London close
        + bump(14.0, 0.5, 0.20)   # afternoon fix
    )
    profile = profile / profile.mean()

    fig, ax = plt.subplots(figsize=(12, 4.8))

    colors = np.where(
        ((hours >= 2) & (hours < 4)) | ((hours >= 8) & (hours < 9)), ORANGE, BLUE
    )
    ax.bar(idx, profile, width=0.86, color=colors, zorder=3)

    ax.axhline(1.0, color=AXIS, linewidth=1.2, zorder=2)
    ax.text(95, 1.03, "daily average", ha="right", fontsize=8, color=MUTED)

    for centre, label in [(3.0, "London open\nstop-hunt window"),
                          (9.0, "NY open\nstop-hunt window"),
                          (11.5, "London\nclose"),
                          (14.0, "afternoon drift\n(no-trade window)")]:
        pos = ((centre - 17) % 24) * 4
        ax.annotate(
            label, xy=(pos, profile[int(pos) % 96]), xytext=(pos, 2.55),
            ha="center", fontsize=8.5, color=INK_2, linespacing=1.4,
            arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1),
        )

    ticks = [((h - 17) % 24) * 4 for h in [17, 20, 23, 2, 5, 8, 11, 14]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["17:00", "20:00", "23:00", "02:00", "05:00", "08:00", "11:00", "14:00"])
    ax.set_xlim(-1, 96)
    ax.set_ylim(0, 2.9)
    ax.set_title(
        "Intraday volatility profile — why BTMM trades a clock (H4)",
        loc="left", fontsize=13, color=INK, pad=26,
    )
    ax.text(
        0, 1.02,
        "Stylised shape of the well-documented FX double hump. Orange = BTMM manipulation windows. "
        "Reproduce on your own data with Ch.05 §4.1.",
        transform=ax.transAxes, fontsize=8.5, color=MUTED,
    )
    _clean(ax, ylabel="Mean |return| ÷ daily average", xlabel="New York time")
    _save(fig, "intraday_volatility_profile.png")


# -----------------------------------------------------------------------------
# 3. Peak formations: M (PFH) and W (PFL)
# -----------------------------------------------------------------------------
def fig_peak_formations():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # --- M pattern (bearish, PFH) ---
    ax = axes[0]
    x = np.array([0, 1.4, 2.6, 3.6, 4.6, 5.8, 7.0, 8.4, 10.0])
    y = np.array([0.0, 1.2, 2.6, 3.4, 2.2, 2.9, 3.62, 2.1, 0.6])
    xs = np.linspace(x.min(), x.max(), 320)
    ax.plot(xs, np.interp(xs, x, y), color=BLUE, linewidth=2.2, zorder=4)

    neckline = 2.2
    ax.hlines(neckline, -0.2, 10.4, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(10.55, neckline, "neckline\n(swing low\nbetween pushes)", va="center",
            fontsize=8, color=MUTED, linespacing=1.4)
    ax.hlines(3.4, 3.6, 7.1, color=AXIS, linestyle=":", linewidth=1.1, zorder=2)

    ax.annotate("push ①", xy=(3.6, 3.4), xytext=(2.1, 4.25), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK_2, linewidth=1.1))
    ax.annotate("push ② sweeps ①\nby a small margin,\nthen fails",
                xy=(7.0, 3.62), xytext=(7.5, 4.75), fontsize=8.5, color=INK,
                linespacing=1.4, va="top",
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.3))
    ax.scatter([7.0], [3.62], s=70, color=RED, zorder=6, edgecolor=SURFACE, linewidth=2)

    ax.annotate("SHORT on neckline break\n(or on 13 EMA loss)",
                xy=(8.05, neckline), xytext=(3.4, 0.55), fontsize=8.5, color=INK,
                linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=AQUA, linewidth=1.3))
    ax.annotate("", xy=(12.6, neckline), xytext=(12.6, neckline - 1.42),
                arrowprops=dict(arrowstyle="<->", color=AQUA, linewidth=1.2))
    ax.text(12.4, neckline - 0.71, "target =\npattern height", ha="right", va="center",
            fontsize=8, color=INK_2, linespacing=1.4)
    ax.set_title("M pattern — Peak Formation High (bearish)", loc="left",
                 fontsize=11.5, color=INK)

    # --- W pattern (bullish, PFL) ---
    ax = axes[1]
    y2 = 4.0 - y
    ax.plot(xs, np.interp(xs, x, y2), color=BLUE, linewidth=2.2, zorder=4)
    neckline2 = 4.0 - neckline
    ax.hlines(neckline2, -0.2, 10.4, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(10.55, neckline2, "neckline\n(swing high\nbetween pushes)", va="center",
            fontsize=8, color=MUTED, linespacing=1.4)
    ax.hlines(0.6, 3.6, 7.1, color=AXIS, linestyle=":", linewidth=1.1, zorder=2)

    ax.annotate("push ①", xy=(3.6, 0.6), xytext=(2.1, -0.35), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK_2, linewidth=1.1))
    ax.annotate("push ② sweeps ① low,\nthen reclaims",
                xy=(7.0, 0.38), xytext=(7.5, -0.85), fontsize=8.5, color=INK,
                linespacing=1.4, va="bottom",
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.3))
    ax.scatter([7.0], [0.38], s=70, color=RED, zorder=6, edgecolor=SURFACE, linewidth=2)
    ax.annotate("LONG on neckline break\n(or on 13 EMA reclaim)",
                xy=(8.05, neckline2), xytext=(3.4, 3.25), fontsize=8.5, color=INK,
                linespacing=1.4,
                arrowprops=dict(arrowstyle="->", color=AQUA, linewidth=1.3))
    ax.annotate("", xy=(12.6, neckline2), xytext=(12.6, neckline2 + 1.42),
                arrowprops=dict(arrowstyle="<->", color=AQUA, linewidth=1.2))
    ax.text(12.4, neckline2 + 0.71, "target =\npattern height", ha="right", va="center",
            fontsize=8, color=INK_2, linespacing=1.4)
    ax.set_title("W pattern — Peak Formation Low (bullish)", loc="left",
                 fontsize=11.5, color=INK)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_ylim(-1.15, 5.05)
        ax.set_xlim(-0.3, 13.0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)

    fig.suptitle(
        "Peak formations — the two-push structures that mark cycle extremes",
        x=0.02, ha="left", fontsize=13, color=INK, y=1.10,
    )
    fig.text(
        0.02, 1.03,
        "Only tradeable if push ① and the neckline were marked BEFORE push ② completed (Assumption A8).",
        fontsize=8.5, color=MUTED,
    )
    _save(fig, "peak_formations.png")


# -----------------------------------------------------------------------------
# 4. Expectancy maths: break-even win rate and drawdown arithmetic
# -----------------------------------------------------------------------------
def fig_expectancy():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # --- (a) break-even win rate vs payoff ---
    ax = axes[0]
    r = np.linspace(0.5, 5.0, 300)
    ax.plot(r, 100 / (1 + r), color=BLUE, linewidth=2.2, zorder=4,
            label="Break-even win rate")
    ax.plot(r, 100 * (0.3 + 1) / (1 + r), color=ORANGE, linewidth=2.2, zorder=4,
            label="Win rate for E[R] = +0.30")

    ax.scatter([2.0], [100 / 3], s=80, color=BLUE, zorder=6, edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        "R21: minimum 1:2\n→ break even at 33.3%\n(you may be wrong 2 of 3 times)",
        xy=(2.0, 100 / 3), xytext=(2.35, 52), fontsize=8.5, color=INK, linespacing=1.4,
        arrowprops=dict(arrowstyle="->", color=INK_2, linewidth=1.2),
    )
    ax.set_ylim(0, 85)
    ax.set_xlim(0.5, 5.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["1:1", "1:2", "1:3", "1:4", "1:5"])
    ax.set_title("Payoff buys you a lower win rate", loc="left", fontsize=11.5, color=INK)
    _clean(ax, ylabel="Required win rate (%)", xlabel="Reward-to-risk at T1")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(INK_2)

    # --- (b) drawdown from a 9-loss streak, by risk per trade ---
    ax = axes[1]
    risks = np.array([0.01, 0.02, 0.03, 0.05, 0.10])
    dd = (1 - (1 - risks) ** 9) * 100
    recover = ((1 / (1 - risks) ** 9) - 1) * 100

    ypos = np.arange(len(risks))
    ax.barh(ypos - 0.19, dd, height=0.34, color=BLUE, zorder=3, label="Drawdown")
    ax.barh(ypos + 0.19, recover, height=0.34, color=RED, zorder=3,
            label="Gain needed to recover")
    for i, (d, rc) in enumerate(zip(dd, recover)):
        ax.text(d + 2, i - 0.19, f"{d:.0f}%", va="center", fontsize=8.5, color=INK_2)
        ax.text(rc + 2, i + 0.19, f"{rc:.0f}%", va="center", fontsize=8.5, color=INK_2)

    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{int(r_ * 100)}%" for r_ in risks])
    ax.invert_yaxis()
    ax.set_xlim(0, 185)
    ax.grid(axis="y", visible=False)
    ax.set_title("The cost of a 9-loss streak (R19)", loc="left", fontsize=11.5, color=INK)
    _clean(ax, ylabel="Risk per trade", xlabel="% of equity")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for txt in leg.get_texts():
        txt.set_color(INK_2)

    fig.suptitle(
        "Expectancy and survivability — the arithmetic behind the risk rules",
        x=0.02, ha="left", fontsize=13, color=INK, y=1.12,
    )
    fig.text(
        0.02, 1.04,
        "A 9-loss streak is a normal event for a 50%-win system inside 200 trades.",
        fontsize=8.5, color=MUTED,
    )
    _save(fig, "expectancy_math.png")


# -----------------------------------------------------------------------------
# 5. ADR: conditional remaining range (H8)
# -----------------------------------------------------------------------------
def fig_adr_curve():
    used = np.linspace(0.05, 1.30, 60)
    # Illustrative decay of expected remaining range as the day's range fills.
    remaining = 0.92 * np.exp(-2.1 * used) + 0.06

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.axvspan(0.0, 0.30, color="#e6f5ef", zorder=0)
    ax.axvspan(0.30, 0.60, color="#e8f0fb", zorder=0)
    ax.axvspan(0.60, 0.80, color="#fdf3e3", zorder=0)
    ax.axvspan(0.80, 1.35, color="#fbeaea", zorder=0)

    ax.plot(used, remaining, color=BLUE, linewidth=2.4, zorder=4)
    ax.fill_between(used, remaining * 0.55, remaining * 1.55, color=BLUE, alpha=0.12, zorder=3)

    ax.axhline(0.25, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(1.28, 0.265, "typical distance to T1", ha="right", fontsize=8.5, color=MUTED)

    cross = used[np.argmax(remaining < 0.25)]
    ax.scatter([cross], [0.25], s=80, color=RED, zorder=6, edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        "Below this point the median remaining\nrange no longer covers a normal target.\n"
        "Estimate this crossing on YOUR data —\ndo not assume 80%.",
        xy=(cross, 0.25), xytext=(cross + 0.13, 0.55), fontsize=8.5, color=INK, linespacing=1.5,
        arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.3),
    )

    for x0, x1, label in [(0.0, 0.30, "full size"), (0.30, 0.60, "best window"),
                          (0.60, 0.80, "targets only"), (0.80, 1.35, "reversals or stand down")]:
        ax.text((x0 + x1) / 2, 0.98, label, ha="center", fontsize=8.5, color=INK_2)

    ax.set_xlim(0, 1.32)
    ax.set_ylim(0, 1.05)
    ax.set_title("ADR as a prior, not a wall (H8)", loc="left", fontsize=13, color=INK, pad=26)
    ax.text(
        0, 1.02,
        "Illustrative shape of E[remaining range | range used]. Band = interquartile spread; "
        "the right tail is why ADR never justifies fading a trend alone.",
        transform=ax.transAxes, fontsize=8.5, color=MUTED,
    )
    _clean(ax, ylabel="Expected remaining range (× ADR)", xlabel="Range used so far (× ADR)")
    _save(fig, "adr_conditional_range.png")


if __name__ == "__main__":
    fig_day_cycle()
    fig_intraday_profile()
    fig_peak_formations()
    fig_expectancy()
    fig_adr_curve()
    print("done")
