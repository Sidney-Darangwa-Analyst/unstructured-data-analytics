"""
Feature construction: M5 regime gate, M1 entry triggers, ATR state.

This module is where lookahead bias lives or dies, so the timing convention is
spelled out explicitly.

Bar labelling
-------------
A bar stamped ``t`` covers the half-open interval ``[t, t + freq)``. Its close
is therefore *not* observable until ``t + freq``. This is true of both the M1
input and the M5 aggregate.

Decision timeline for a signal on M1 bar ``i``
----------------------------------------------
::

    ...  [ bar i-1 ]  [ bar i ]  [ bar i+1 ]  ...
                          ^          ^
                          |          |
        signal evaluated -+          +- fill at this bar's OPEN
        on bar i's CLOSE

Everything that feeds the decision at bar ``i`` — Donchian channel, volume
average, ATR, the M5 regime — is measurable at or before the close of bar ``i``.
The fill happens at the open of bar ``i+1``. The engine never reads a price it
could not have traded on.

M5 alignment
------------
The M5 series is built with ``closed='left', label='left'``, so the bar stamped
``12:00`` aggregates the M1 bars ``12:00..12:04`` and is finalised at ``12:05``.
We therefore shift the M5 index forward by one M5 period to obtain each value's
*availability time*, and join it onto the M1 grid with a backward
:func:`pandas.merge_asof`. An M1 bar can only ever see M5 bars that had already
closed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .indicators import atr, donchian_prior, ema, rolling_mean_prior, slope

M1_FREQ = "min"
M5_FREQ = "5min"

_OHLCV_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


@dataclass
class FeatureSet:
    """M1 feature frame plus the intermediate M5 frame, kept for inspection."""

    m1: pd.DataFrame
    m5: pd.DataFrame

    @property
    def n_bars(self) -> int:
        return len(self.m1)


class FeatureEngine:
    """Builds every input the H_GS1 state machine consumes."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build(self, m1: pd.DataFrame, strategy: object | None = None) -> FeatureSet:
        """Return M1 features (indicators, regime, triggers) and the M5 frame.

        ``strategy`` is an optional entry-signal provider exposing
        ``signals(features, config) -> (long, short)``. When omitted the H_GS1
        specification triggers are used. Swapping only the entry signal while
        holding the exit engine fixed is what makes different edge families
        comparable: any difference in the result is attributable to entry
        timing rather than to a different risk model.
        """
        m1 = self._validate(m1)
        m5 = self.resample_to_m5(m1)
        m5 = self._add_m5_regime(m5)

        features = m1.copy()
        features = self._add_m1_indicators(features)
        features = self._join_m5_regime(features, m5)
        features = self._add_session_flag(features)
        features = self._add_tradable_flag(features)
        features = self._apply_signals(features, strategy)
        return FeatureSet(m1=features, m5=m5)

    # ------------------------------------------------------------------ #
    # Resampling
    # ------------------------------------------------------------------ #
    @staticmethod
    def resample_to_m5(m1: pd.DataFrame) -> pd.DataFrame:
        """Aggregate M1 -> M5 with ``closed='left', label='left'``.

        Empty buckets (weekend gaps, broker downtime) are dropped rather than
        forward-filled: a synthetic bar with no trades would corrupt both the
        EMA state and the slope estimate.
        """
        m5 = (
            m1.resample(M5_FREQ, closed="left", label="left")
            .agg(_OHLCV_AGG)
            .dropna(subset=["open", "high", "low", "close"])
        )
        m5.index.name = "timestamp"
        return m5

    # ------------------------------------------------------------------ #
    # M5 regime gate
    # ------------------------------------------------------------------ #
    def _add_m5_regime(self, m5: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        out = m5.copy()

        out["ema_fast"] = ema(out["close"], cfg.m5_fast_ema)
        out["ema_slow"] = ema(out["close"], cfg.m5_slow_ema)
        out["ema_fast_slope"] = slope(out["ema_fast"], cfg.m5_slope_lookback)

        # Long regime: fast above slow AND fast rising. Short regime: mirrored.
        # Both legs must be non-NaN, so no trade is taken during EMA warm-up.
        out["regime_long"] = (
            (out["ema_fast"] > out["ema_slow"])
            & (out["ema_fast_slope"] > cfg.m5_min_abs_slope)
        ).fillna(False)
        out["regime_short"] = (
            (out["ema_fast"] < out["ema_slow"])
            & (out["ema_fast_slope"] < -cfg.m5_min_abs_slope)
        ).fillna(False)
        return out

    def _join_m5_regime(self, m1: pd.DataFrame, m5: pd.DataFrame) -> pd.DataFrame:
        """Map M5 regime flags onto the M1 grid at their availability time."""
        regime = m5[["regime_long", "regime_short", "ema_fast", "ema_slow", "ema_fast_slope"]]
        regime = regime.rename(
            columns={
                "ema_fast": "m5_ema_fast",
                "ema_slow": "m5_ema_slow",
                "ema_fast_slope": "m5_ema_fast_slope",
            }
        )
        # Shift the label from "bar start" to "bar finalised" — the instant the
        # value first becomes knowable. This single line is what prevents the
        # classic resample lookahead.
        available = regime.copy()
        available.index = available.index + pd.Timedelta(M5_FREQ)

        joined = pd.merge_asof(
            m1.sort_index(),
            available.sort_index(),
            left_index=True,
            right_index=True,
            direction="backward",
            allow_exact_matches=True,
        )
        joined["regime_long"] = joined["regime_long"].fillna(False).astype(bool)
        joined["regime_short"] = joined["regime_short"].fillna(False).astype(bool)
        return joined

    # ------------------------------------------------------------------ #
    # M1 indicators and triggers
    # ------------------------------------------------------------------ #
    def _add_m1_indicators(self, m1: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        out = m1.copy()

        upper, lower = donchian_prior(out["high"], out["low"], cfg.donchian_lookback)
        out["donchian_upper"] = upper
        out["donchian_lower"] = lower

        out["volume_avg"] = rolling_mean_prior(out["volume"], cfg.volume_lookback)
        out["volume_threshold"] = cfg.volume_multiple * out["volume_avg"]

        out["atr_stop"] = atr(out["high"], out["low"], out["close"], cfg.atr_stop_period)
        out["atr_trail"] = atr(out["high"], out["low"], out["close"], cfg.atr_trail_period)
        return out

    def _add_session_flag(self, m1: pd.DataFrame) -> pd.DataFrame:
        """Flag bars inside the London/NY overlap, in UTC.

        Bars are half-open ``[start, end)``: with a 12-17 window the bar stamped
        ``16:59`` is the last in-session bar, and ``17:00`` is already out.
        """
        cfg = self.config
        out = m1.copy()
        idx = out.index
        if idx.tz is None:
            raise ValueError(
                "M1 index must be timezone-aware so the session filter is unambiguous"
            )
        hours = idx.tz_convert("UTC").hour
        out["in_session"] = (hours >= cfg.session_start_utc) & (hours < cfg.session_end_utc)
        return out

    @staticmethod
    def _add_tradable_flag(m1: pd.DataFrame) -> pd.DataFrame:
        """Bars on which a position may be opened at all, regardless of signal.

        ATR must be available and strictly positive: without it, stop placement
        is undefined and the position is unsizeable. This gate is common to
        every strategy so that none of them can quietly trade during warm-up.
        """
        out = m1.copy()
        out["tradable"] = (
            out["in_session"]
            & out["atr_stop"].notna()
            & out["atr_trail"].notna()
            & (out["atr_stop"] > 0)
            & (out["atr_trail"] > 0)
        )
        return out

    def _apply_signals(self, m1: pd.DataFrame, strategy: object | None) -> pd.DataFrame:
        """Attach entry flags from a strategy, or the H_GS1 default."""
        cfg = self.config
        out = m1.copy()

        if strategy is None:
            raw_long, raw_short = self._hgs1_signals(out)
        else:
            raw_long, raw_short = strategy.signals(out, cfg)  # type: ignore[attr-defined]

        raw_long = raw_long.reindex(out.index).fillna(False).astype(bool)
        raw_short = raw_short.reindex(out.index).fillna(False).astype(bool)

        if not cfg.allow_longs:
            raw_long = pd.Series(False, index=out.index)
        if not cfg.allow_shorts:
            raw_short = pd.Series(False, index=out.index)

        # A bar cannot open in both directions. Rather than silently preferring
        # one, drop the bar: a strategy firing both ways is a bug in the
        # strategy, and masking it would flatter the result.
        conflict = raw_long & raw_short
        out["long_signal"] = (out["tradable"] & raw_long & ~conflict).to_numpy()
        out["short_signal"] = (out["tradable"] & raw_short & ~conflict).to_numpy()
        out["signal_conflicts"] = conflict.to_numpy()
        return out

    def _hgs1_signals(self, out: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """The H_GS1 specification trigger: regime gate + breakout + volume."""
        breakout_up = (out["close"] > out["donchian_upper"]).fillna(False)
        breakout_dn = (out["close"] < out["donchian_lower"]).fillna(False)
        volume_ok = (out["volume"] > out["volume_threshold"]).fillna(False)
        return (
            out["regime_long"] & breakout_up & volume_ok,
            out["regime_short"] & breakout_dn & volume_ok,
        )

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(m1: pd.DataFrame) -> pd.DataFrame:
        required = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in m1.columns]
        if missing:
            raise ValueError(f"M1 frame missing columns: {missing}")
        if not isinstance(m1.index, pd.DatetimeIndex):
            raise TypeError("M1 frame must be indexed by a DatetimeIndex")
        if not m1.index.is_monotonic_increasing:
            raise ValueError("M1 index must be sorted ascending")
        if m1.index.has_duplicates:
            raise ValueError("M1 index contains duplicate timestamps")

        out = m1[required].astype("float64")
        bad_bars = (
            (out["high"] < out["low"])
            | (out["high"] < out[["open", "close"]].max(axis=1))
            | (out["low"] > out[["open", "close"]].min(axis=1))
        )
        if bool(bad_bars.any()):
            raise ValueError(
                f"{int(bad_bars.sum())} bars violate OHLC ordering "
                f"(first at {out.index[np.argmax(bad_bars.to_numpy())]})"
            )
        return out
