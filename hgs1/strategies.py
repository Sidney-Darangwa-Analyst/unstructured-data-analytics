"""
Strategy library: distinct entry-edge hypotheses for XAUUSD M1.

Every strategy here plugs into the *same* exit engine (ATR hard stop,
activation-gated trail, time stop, session flat). That is deliberate. If each
candidate brought its own risk model, a difference in results would be
unattributable — you could not tell an entry edge from a lucky stop placement.
Holding exits fixed makes the comparison about entry timing and nothing else.

Each strategy declares a ``hypothesis``: the economic claim it is testing. A
strategy whose hypothesis cannot be stated in a sentence is a parameter search,
not a hypothesis, and should not be in a research program.

The null control
----------------
:class:`RandomEntry` fires at random with a matched trade frequency. It is the
most important entry in this file. Run through the same exit engine and the same
costs, it measures what the *risk model alone* produces on this data. Any
strategy that does not clearly beat it has no entry edge — it merely inherited
whatever the trailing stop and the session filter were going to do anyway. Most
published "edges" at this timeframe do not clear this bar.

Directional conventions
-----------------------
``signals()`` receives the M1 feature frame (OHLCV plus base indicators, session
flag, M5 regime) and returns ``(long, short)`` boolean Series. It must not read
the current bar's own future: everything is evaluated on bar ``i``'s close and
filled at bar ``i+1``'s open by the engine. Rolling windows that include the
current bar are fine; anything requiring ``.shift(-1)`` is not.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .indicators import ema, rolling_mean_prior, sma

SignalPair = Tuple[pd.Series, pd.Series]


class Strategy(ABC):
    """Base class for an entry-signal provider."""

    name: str = "unnamed"
    description: str = ""
    hypothesis: str = ""
    family: str = "other"        # trend | reversion | volatility | seasonal | control

    @abstractmethod
    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        """Return ``(long, short)`` boolean Series indexed like ``f``."""

    # -- helpers available to subclasses -------------------------------- #
    @staticmethod
    def _false(f: pd.DataFrame) -> pd.Series:
        return pd.Series(False, index=f.index)

    @staticmethod
    def _session_day(f: pd.DataFrame) -> pd.Series:
        """Group key that resets once per calendar day (UTC)."""
        return pd.Series(f.index.normalize(), index=f.index)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} {self.name!r}>"


# --------------------------------------------------------------------------- #
# Trend / breakout family
# --------------------------------------------------------------------------- #
class DonchianTrendRegime(Strategy):
    """The H_GS1 specification: regime-gated Donchian breakout on volume."""

    name = "donchian_trend_regime"
    description = "M5 EMA regime gate + M1 Donchian breakout + 1.5x volume"
    hypothesis = (
        "Breakouts of a short-term range persist when the higher-timeframe "
        "trend agrees and the breakout carries volume expansion."
    )
    family = "trend"

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        up = (f["close"] > f["donchian_upper"]).fillna(False)
        dn = (f["close"] < f["donchian_lower"]).fillna(False)
        vol = (f["volume"] > f["volume_threshold"]).fillna(False)
        return f["regime_long"] & up & vol, f["regime_short"] & dn & vol


class DonchianNoFilter(Strategy):
    """Raw breakout with no regime and no volume filter.

    Included as an ablation of :class:`DonchianTrendRegime`: if the filtered
    version does not beat this, the filters are decoration.
    """

    name = "donchian_raw"
    description = "M1 Donchian breakout, no regime or volume filter"
    hypothesis = "Short-term range breakouts persist, unconditionally."
    family = "trend"

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        return (
            (f["close"] > f["donchian_upper"]).fillna(False),
            (f["close"] < f["donchian_lower"]).fillna(False),
        )


class MomentumPersistence(Strategy):
    """Time-series momentum: continue the last ``lookback`` bars of direction."""

    name = "momentum_persistence"
    description = "Enter in the direction of the trailing k-bar return"
    hypothesis = (
        "M1 gold returns are positively autocorrelated at short lags, so the "
        "sign of the last k bars predicts the next move."
    )
    family = "trend"

    def __init__(self, lookback: int = 10, min_move_atr: float = 0.75) -> None:
        self.lookback = lookback
        self.min_move_atr = min_move_atr

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        move = f["close"] - f["close"].shift(self.lookback)
        # Require the move to be material relative to noise, else every bar fires.
        threshold = self.min_move_atr * f["atr_stop"]
        return (move > threshold).fillna(False), (move < -threshold).fillna(False)


class MACrossover(Strategy):
    """Classic fast/slow SMA crossover. A control for 'obvious' technicals."""

    name = "ma_crossover"
    description = "Fast SMA crosses slow SMA on M1"
    hypothesis = (
        "The canonical retail trend signal. Included to measure how much of a "
        "result is available from the most widely known rule on the chart."
    )
    family = "trend"

    def __init__(self, fast: int = 9, slow: int = 30) -> None:
        self.fast, self.slow = fast, slow

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        fast = sma(f["close"], self.fast)
        slow = sma(f["close"], self.slow)
        above = (fast > slow).fillna(False)
        # Fire only on the crossing bar, not on every bar of the condition.
        return above & ~above.shift(1, fill_value=False), (
            ~above & above.shift(1, fill_value=False)
        )


# --------------------------------------------------------------------------- #
# Mean-reversion family
# --------------------------------------------------------------------------- #
class VWAPReversion(Strategy):
    """Fade extension away from the session VWAP.

    VWAP is computed *within* each UTC day and is causal by construction
    (cumulative sums only look backwards).
    """

    name = "vwap_reversion"
    description = "Fade price when it extends N x ATR from session VWAP"
    hypothesis = (
        "Intraday gold oscillates around a volume-weighted fair value; "
        "extensions away from it revert within minutes."
    )
    family = "reversion"

    def __init__(self, extension_atr: float = 2.0) -> None:
        self.extension_atr = extension_atr

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        typical = (f["high"] + f["low"] + f["close"]) / 3.0
        day = self._session_day(f)
        pv = (typical * f["volume"]).groupby(day).cumsum()
        vv = f["volume"].groupby(day).cumsum()
        vwap = pv / vv.replace(0.0, np.nan)

        deviation = f["close"] - vwap
        band = self.extension_atr * f["atr_stop"]
        # Stretched below VWAP -> buy the reversion, and vice versa.
        return (deviation < -band).fillna(False), (deviation > band).fillna(False)


class BollingerFade(Strategy):
    """Fade a close outside the Bollinger band."""

    name = "bollinger_fade"
    description = "Buy closes below the lower band, sell closes above the upper"
    hypothesis = (
        "Short-horizon deviations beyond N standard deviations of a rolling "
        "mean are overreactions that revert."
    )
    family = "reversion"

    def __init__(self, period: int = 20, num_std: float = 2.0) -> None:
        self.period, self.num_std = period, num_std

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        mid = f["close"].rolling(self.period, min_periods=self.period).mean()
        sd = f["close"].rolling(self.period, min_periods=self.period).std(ddof=0)
        upper, lower = mid + self.num_std * sd, mid - self.num_std * sd
        return (f["close"] < lower).fillna(False), (f["close"] > upper).fillna(False)


class VolumeClimaxReversal(Strategy):
    """Fade a wide-range bar on climactic volume.

    The hypothesis is about *exhaustion*: a bar that is simultaneously an
    outlier in range and in volume is more likely to be the end of a move than
    the start of one.
    """

    name = "volume_climax_reversal"
    description = "Fade wide-range bars printed on outlier volume"
    hypothesis = (
        "Simultaneous range and volume outliers mark exhaustion rather than "
        "initiation, so the next move is against the climax bar."
    )
    family = "reversion"

    def __init__(self, volume_mult: float = 3.0, range_atr_mult: float = 1.5) -> None:
        self.volume_mult, self.range_atr_mult = volume_mult, range_atr_mult

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        avg_vol = rolling_mean_prior(f["volume"], cfg.volume_lookback)
        climax_vol = (f["volume"] > self.volume_mult * avg_vol).fillna(False)
        wide = ((f["high"] - f["low"]) > self.range_atr_mult * f["atr_stop"]).fillna(False)
        bull_bar = f["close"] > f["open"]
        climax = climax_vol & wide
        # Fade the direction of the climax bar.
        return climax & ~bull_bar, climax & bull_bar


# --------------------------------------------------------------------------- #
# Volatility family
# --------------------------------------------------------------------------- #
class RangeCompressionBreakout(Strategy):
    """Trade the expansion that follows a volatility contraction.

    Uses the ratio of a fast ATR to a slow ATR as the compression measure, then
    requires a break of the recent range to confirm the direction.
    """

    name = "range_compression_breakout"
    description = "Fast/slow ATR contraction, then a break of the recent range"
    hypothesis = (
        "Volatility is mean-reverting and clusters: unusually quiet periods "
        "are followed by expansion, and the break direction carries."
    )
    family = "volatility"

    def __init__(
        self, slow_atr: int = 50, compression: float = 0.7, breakout_lookback: int = 10
    ) -> None:
        self.slow_atr = slow_atr
        self.compression = compression
        self.breakout_lookback = breakout_lookback

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        slow = f["atr_stop"].rolling(self.slow_atr, min_periods=self.slow_atr).mean()
        compressed = (f["atr_stop"] < self.compression * slow).fillna(False)
        k = self.breakout_lookback
        hi = f["high"].rolling(k, min_periods=k).max().shift(1)
        lo = f["low"].rolling(k, min_periods=k).min().shift(1)
        return (
            compressed & (f["close"] > hi).fillna(False),
            compressed & (f["close"] < lo).fillna(False),
        )


class OpeningRangeBreakout(Strategy):
    """Break of the range established in the first N minutes of the session.

    The opening range is frozen after ``range_minutes`` and only referenced
    afterwards, so no bar ever trades on a range that includes itself.
    """

    name = "opening_range_breakout"
    description = "Break of the first N minutes of the trading session"
    hypothesis = (
        "The session open establishes a reference range; institutional order "
        "flow that breaks it continues in that direction."
    )
    family = "volatility"

    def __init__(self, range_minutes: int = 15) -> None:
        self.range_minutes = range_minutes

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        in_session = f["in_session"]
        day = self._session_day(f)

        # Minutes elapsed since this day's session opened.
        session_only = f.index.to_series().where(in_session)
        first_bar = session_only.groupby(day).transform("min")
        elapsed = (f.index.to_series() - first_bar).dt.total_seconds() / 60.0

        forming = in_session & (elapsed < self.range_minutes)
        # Freeze the range: cumulative max/min taken only over the forming window,
        # then carried forward for the rest of the day.
        hi = f["high"].where(forming).groupby(day).cummax().groupby(day).ffill()
        lo = f["low"].where(forming).groupby(day).cummin().groupby(day).ffill()

        after = in_session & (elapsed >= self.range_minutes)
        return (
            (after & (f["close"] > hi)).fillna(False),
            (after & (f["close"] < lo)).fillna(False),
        )


# --------------------------------------------------------------------------- #
# Seasonal family
# --------------------------------------------------------------------------- #
class LondonFixDrift(Strategy):
    """Trade the window around the LBMA PM auction (15:00 London).

    Speck's averaging of five years of one-minute gold data reported a
    systematic downward tendency into the PM fix. This tests that claim
    directly: short into the window, on a clock rather than on price.

    Note the auction is 15:00 *London*, which is 14:00 or 15:00 UTC depending on
    British Summer Time. ``fix_hour_utc`` must be set for the sample's season, or
    split the sample and run it twice — averaging across a DST boundary smears
    the very effect being measured.
    """

    name = "london_fix_drift"
    description = "Short a fixed window into the 15:00 London PM auction"
    hypothesis = (
        "Benchmark-fixing order flow produces a repeatable directional drift "
        "into the PM auction window."
    )
    family = "seasonal"

    def __init__(
        self, fix_hour_utc: int = 15, window_minutes: int = 30, direction: int = -1
    ) -> None:
        self.fix_hour_utc = fix_hour_utc
        self.window_minutes = window_minutes
        self.direction = direction

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        idx = f.index.tz_convert("UTC")
        minutes_to_fix = (self.fix_hour_utc * 60) - (idx.hour * 60 + idx.minute)
        in_window = pd.Series(
            (minutes_to_fix > 0) & (minutes_to_fix <= self.window_minutes), index=f.index
        )
        # Fire once, on the first bar of the window, rather than every bar.
        trigger = in_window & ~in_window.shift(1, fill_value=False)
        if self.direction >= 0:
            return trigger, self._false(f)
        return self._false(f), trigger


class SessionMomentumBias(Strategy):
    """Trade a directional bias conditional on the hour of day.

    Tests the "rises in Asia, falls in London/NY" folklore as a pure clock
    effect: no price input at all beyond the entry timestamp.
    """

    name = "session_momentum_bias"
    description = "Fixed directional bias by UTC hour, no price input"
    hypothesis = (
        "Gold carries a repeatable intraday directional bias by session, "
        "independent of price action."
    )
    family = "seasonal"

    def __init__(self, long_hours: Tuple[int, ...] = (12, 13), short_hours: Tuple[int, ...] = (15, 16)) -> None:
        self.long_hours, self.short_hours = long_hours, short_hours

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        idx = f.index.tz_convert("UTC")
        hour = pd.Series(idx.hour, index=f.index)
        minute = pd.Series(idx.minute, index=f.index)
        at_top = minute == 0     # one entry per hour, not one per bar
        return (
            at_top & hour.isin(self.long_hours),
            at_top & hour.isin(self.short_hours),
        )


# --------------------------------------------------------------------------- #
# Null control
# --------------------------------------------------------------------------- #
class RandomEntry(Strategy):
    """Random entries at a matched frequency. The benchmark every edge must beat.

    Run through the identical exit engine and cost model, this isolates what the
    *risk management* contributes on its own. A candidate strategy that does not
    beat a distribution of random-entry runs is not an edge: it is the trailing
    stop, the session filter and the time stop, wearing a hat.

    ``seed`` is explicit so a run is reproducible; :func:`random_entry_ensemble`
    builds the distribution across many seeds, which is how this should actually
    be used — a single random run is itself a sample of one.
    """

    name = "random_entry"
    description = "Random long/short entries at a matched trade frequency"
    hypothesis = "Null: there is no entry edge, only the exit engine."
    family = "control"

    def __init__(self, signal_rate: float = 0.01, seed: int = 0) -> None:
        if not 0 < signal_rate < 1:
            raise ValueError("signal_rate must be in (0, 1)")
        self.signal_rate = signal_rate
        self.seed = seed

    def signals(self, f: pd.DataFrame, cfg: StrategyConfig) -> SignalPair:
        rng = np.random.default_rng(self.seed)
        draw = rng.random(len(f))
        fires = draw < self.signal_rate
        # Independent coin flip for direction, so the control has no net bias.
        direction_up = rng.random(len(f)) < 0.5
        return (
            pd.Series(fires & direction_up, index=f.index),
            pd.Series(fires & ~direction_up, index=f.index),
        )


def random_entry_ensemble(n_seeds: int = 50, signal_rate: float = 0.01) -> List[RandomEntry]:
    """A family of random-entry controls, for building a null distribution."""
    return [RandomEntry(signal_rate=signal_rate, seed=s) for s in range(n_seeds)]


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def default_library() -> List[Strategy]:
    """The candidate set evaluated by the research harness.

    Kept deliberately small and *pre-registered*. Every strategy added here
    inflates the multiple-testing correction applied to the winner, so the cost
    of a speculative addition is borne by every other candidate. Add a strategy
    because it encodes a hypothesis worth testing, not because it might work.
    """
    return [
        DonchianTrendRegime(),
        DonchianNoFilter(),
        MomentumPersistence(),
        MACrossover(),
        VWAPReversion(),
        BollingerFade(),
        VolumeClimaxReversal(),
        RangeCompressionBreakout(),
        OpeningRangeBreakout(),
        LondonFixDrift(),
        SessionMomentumBias(),
        RandomEntry(seed=0),
    ]
