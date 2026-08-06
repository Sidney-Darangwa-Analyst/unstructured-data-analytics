"""
Vectorised technical indicators.

Two rules are enforced everywhere in this module:

1. **Explicit warm-up.** An indicator returns ``NaN`` until it has consumed a
   full window of data. We never let a partially-seeded EMA/ATR leak into a
   trading decision.
2. **No lookahead.** Any function whose name ends in ``_prior`` excludes the
   current bar from its own window, so the value at bar ``t`` is computable
   from information available strictly before ``t`` closes.

Recursive indicators (EMA, Wilder ATR) are computed with ``Series.ewm``, which
runs in C. ``selftest.py`` asserts these match a naive Python recursion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Moving averages
# --------------------------------------------------------------------------- #
def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average over ``period`` bars (inclusive of the current)."""
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """SMA-seeded exponential moving average.

    Recursion:  ``e_t = alpha * x_t + (1 - alpha) * e_{t-1}``,  ``alpha = 2/(n+1)``
    with ``e_{n-1} = mean(x_0 .. x_{n-1})`` and ``NaN`` before that.

    Seeding with an SMA (rather than with ``x_0``) removes the initialisation
    transient, which matters when comparing a 21-period and a 200-period EMA:
    an unseeded EMA200 needs several hundred bars before it is meaningful.
    """
    if period < 1:
        raise ValueError("period must be >= 1")

    values = series.astype("float64")
    seeded = values.copy()
    seeded.iloc[: period - 1] = np.nan
    if len(seeded) >= period:
        # Replace the first in-window observation with the SMA seed.
        seeded.iloc[period - 1] = values.iloc[:period].mean()

    # ewm skips the leading NaNs and initialises from the first valid value,
    # which is exactly the SMA seed placed above.
    return seeded.ewm(alpha=2.0 / (period + 1.0), adjust=False).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (a.k.a. RMA / SMMA): ``alpha = 1/n``, SMA-seeded."""
    if period < 1:
        raise ValueError("period must be >= 1")

    values = series.astype("float64")
    seeded = values.copy()
    seeded.iloc[: period - 1] = np.nan
    if len(seeded) >= period:
        seeded.iloc[period - 1] = values.iloc[:period].mean()

    return seeded.ewm(alpha=1.0 / period, adjust=False).mean()


# --------------------------------------------------------------------------- #
# Volatility
# --------------------------------------------------------------------------- #
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Wilder's True Range.

    ``TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)``

    The first bar has no prior close, so it degenerates to the bar range.
    """
    prev_close = close.shift(1)
    ranges = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    tr = ranges.max(axis=1)
    tr.iloc[0] = float(high.iloc[0] - low.iloc[0])
    return tr.rename("true_range")


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Average True Range using Wilder's smoothing."""
    return rma(true_range(high, low, close), period).rename(f"atr_{period}")


# --------------------------------------------------------------------------- #
# Channels and volume
# --------------------------------------------------------------------------- #
def donchian_prior(
    high: pd.Series, low: pd.Series, period: int
) -> tuple[pd.Series, pd.Series]:
    """Donchian channel over the ``period`` bars *preceding* the current bar.

    Returns ``(upper, lower)``. The ``.shift(1)`` is what makes a close above
    ``upper`` a genuine breakout rather than a tautology (the current bar's own
    high would otherwise always sit on the upper band).
    """
    upper = high.rolling(period, min_periods=period).max().shift(1)
    lower = low.rolling(period, min_periods=period).min().shift(1)
    return upper.rename("donchian_upper"), lower.rename("donchian_lower")


def rolling_mean_prior(series: pd.Series, period: int) -> pd.Series:
    """Rolling mean over the ``period`` bars preceding the current bar.

    Used for the volume filter: comparing volume against an average that
    already contains that same volume would mechanically dampen the signal.
    """
    return series.rolling(period, min_periods=period).mean().shift(1)


def slope(series: pd.Series, lookback: int = 1) -> pd.Series:
    """Per-bar slope of a series, estimated as a simple finite difference.

    ``slope_t = (x_t - x_{t-k}) / k``, in price units per bar.
    """
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    return (series - series.shift(lookback)) / float(lookback)
