"""
H_GS1 execution engine: a bar-by-bar state machine over the M1 grid.

Why a loop and not a vectorised expression
------------------------------------------
The trailing stop is *path dependent*: whether it arms on bar ``k`` depends on
the running maximum favourable excursion, and where it sits on bar ``k+1``
depends on whether it armed. A vectorised formulation would need the answer
before it could compute it. The loop below therefore walks bars in order,
carrying explicit state, while every *input* it reads was precomputed
vectorised in :mod:`hgs1.features`.

Intrabar path assumption (the one that matters)
-----------------------------------------------
OHLC bars do not tell us the order in which the high and the low were printed.
Any bar-based backtest must pick a convention; an optimistic one is the single
largest source of phantom edge in trailing-stop research. This engine is
deliberately **adverse-first**:

1. The stop is tested *before* anything else on every bar, against the bar's
   low (long) / high (short). If a bar could have stopped us out, it did.
2. Only if we survive the stop does the same bar get to arm the trail (tested
   against the bar's extreme) and advance it.
3. The trail anchors on the bar **close**, never on the bar's extreme, so a
   long wick cannot ratchet the stop to a price we never traded at.

Consequence: on a bar that both stops us out and would have extended the trail,
we always take the stop. Results are a lower bound, not a best case.

Fill conventions
----------------
* Entry: at the **open** of the bar *after* the signal bar. No same-bar fills.
* Stop exit: at the stop price, unless the bar **opened** through it, in which
  case the fill is the open (a gap is filled where the market actually was).
* Time stop / session flat: at the bar **close**.
* Friction: one round-trip charge per trade, applied on exit.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import BacktestConfig, CostModel, StrategyConfig
from .features import FeatureEngine, FeatureSet

LONG, SHORT = 1, -1

EXIT_STOP = "stop_loss"          # initial hard stop, trail never armed
EXIT_TRAIL = "trailing_stop"     # stop hit after the trail had armed
EXIT_TIME = "time_stop"          # held for N bars
EXIT_SESSION = "session_end"     # forced flat at the session boundary
EXIT_EOD = "end_of_data"         # forced flat because the series ran out


@dataclass
class Trade:
    """One completed round trip, with enough state to audit it after the fact."""

    trade_id: int
    direction: int                   # +1 long, -1 short
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_bar: int
    exit_bar: int
    bars_held: int
    entry_price: float
    exit_price: float
    lots: float
    initial_stop: float
    final_stop: float
    atr_stop_at_entry: float         # ATR(14) that sized the initial stop
    activation_price: float          # price at which the trail would arm
    trail_activated: bool
    exit_reason: str
    gross_price_move: float          # signed, $/oz, before friction
    gross_pnl: float                 # USD, before friction
    friction: float                  # USD, round-trip
    net_pnl: float                   # USD, after friction
    mae_price: float                 # max adverse excursion, $/oz (>= 0)
    mfe_price: float                 # max favourable excursion, $/oz (>= 0)
    equity_after: float              # account equity once this trade booked

    @property
    def is_winner(self) -> bool:
        """A winner is a winner *net of costs*. Gross winners pay no bills."""
        return self.net_pnl > 0.0

    @property
    def is_churn(self) -> bool:
        """Losing trade that had already armed its trailing stop.

        This is the pathology the H_GS1 design is most exposed to: price runs
        far enough to arm the trail, then retraces through it, converting a
        would-be winner into a small loss plus a full round trip of friction.
        """
        return self.trail_activated and self.net_pnl < 0.0


class _Position:
    """Mutable in-flight position state. Internal to the engine loop."""

    __slots__ = (
        "direction", "entry_bar", "entry_time", "entry_price", "lots",
        "atr_stop_at_entry", "initial_stop", "stop", "activation_price",
        "activated", "mae", "mfe",
    )

    def __init__(
        self,
        direction: int,
        entry_bar: int,
        entry_time: pd.Timestamp,
        entry_price: float,
        lots: float,
        atr_stop_at_entry: float,
        stop: float,
        activation_price: float,
    ) -> None:
        self.direction = direction
        self.entry_bar = entry_bar
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.lots = lots
        self.atr_stop_at_entry = atr_stop_at_entry
        self.initial_stop = stop
        self.stop = stop
        self.activation_price = activation_price
        self.activated = False
        self.mae = 0.0
        self.mfe = 0.0


class HGS1Backtester:
    """Event-driven backtester for the H_GS1 XAUUSD scalper.

    Usage::

        bt = HGS1Backtester(BacktestConfig())
        result = bt.run(m1_ohlcv_frame)
        print(result.trades.head())
    """

    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        signal_strategy: object | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.strategy: StrategyConfig = self.config.strategy
        self.costs: CostModel = self.config.costs
        # Optional pluggable entry-signal provider. None means the H_GS1
        # specification triggers. The exit engine is identical either way, so
        # comparisons across providers isolate the entry edge.
        self.signal_strategy = signal_strategy
        self.features: Optional[FeatureSet] = None
        self.trades: List[Trade] = []

    # ------------------------------------------------------------------ #
    # Entry point
    # ------------------------------------------------------------------ #
    def run(self, m1: pd.DataFrame) -> "BacktestResult":
        """Build features, walk the bars, and return trades + equity curve."""
        self.features = FeatureEngine(self.strategy).build(m1, self.signal_strategy)
        self.trades = self._walk(self.features.m1)
        return BacktestResult(
            config=self.config,
            features=self.features,
            trades_frame=trades_to_frame(self.trades),
            trades=self.trades,
            equity=self._build_equity_curve(self.features.m1.index),
        )

    # ------------------------------------------------------------------ #
    # The state machine
    # ------------------------------------------------------------------ #
    def _walk(self, f: pd.DataFrame) -> List[Trade]:
        cfg = self.strategy

        # Pull numpy views once: attribute lookups on a DataFrame inside a
        # 10k-iteration loop dominate the runtime otherwise.
        timestamps = f.index
        open_ = f["open"].to_numpy(dtype="float64")
        high = f["high"].to_numpy(dtype="float64")
        low = f["low"].to_numpy(dtype="float64")
        close = f["close"].to_numpy(dtype="float64")
        atr_stop = f["atr_stop"].to_numpy(dtype="float64")
        atr_trail = f["atr_trail"].to_numpy(dtype="float64")
        in_session = f["in_session"].to_numpy(dtype=bool)
        long_signal = f["long_signal"].to_numpy(dtype=bool)
        short_signal = f["short_signal"].to_numpy(dtype=bool)

        n = len(f)
        trades: List[Trade] = []
        position: Optional[_Position] = None
        pending: Optional[int] = None       # direction queued for the next open
        cooldown_until = -1
        equity = cfg.initial_capital

        for i in range(n):
            # -------- 1. Fill any entry queued by the previous bar --------- #
            if position is None and pending is not None:
                position = self._open_position(
                    direction=pending,
                    bar=i,
                    timestamp=timestamps[i],
                    fill_price=open_[i],
                    atr_at_entry=atr_stop[i - 1],
                    equity=equity,
                )
                pending = None

            # -------- 2. Manage the open position on this bar -------------- #
            if position is not None:
                trade = self._manage_bar(
                    position=position,
                    bar=i,
                    timestamp=timestamps[i],
                    bar_open=open_[i],
                    bar_high=high[i],
                    bar_low=low[i],
                    bar_close=close[i],
                    atr_trail_now=atr_trail[i],
                    # Flatten if the *next* bar leaves the session or does not
                    # exist. This bar's close is the last tradable print.
                    force_flat=(i + 1 >= n) or (
                        cfg.flatten_at_session_end and not in_session[i + 1]
                    ),
                    is_last_bar=(i + 1 >= n),
                    trade_id=len(trades) + 1,
                    equity_before=equity,
                )
                if trade is not None:
                    trades.append(trade)
                    equity = trade.equity_after
                    position = None
                    cooldown_until = i + cfg.cooldown_bars

            # -------- 3. Evaluate this bar's close for a new signal -------- #
            # Only when flat, off cooldown, and with a next bar to fill into.
            if position is None and pending is None and i >= cooldown_until and i + 1 < n:
                if not (in_session[i] and in_session[i + 1]):
                    continue  # no entries outside the overlap, no straddling out
                if long_signal[i]:
                    pending = LONG
                elif short_signal[i]:
                    pending = SHORT

        return trades

    # ------------------------------------------------------------------ #
    # Position lifecycle
    # ------------------------------------------------------------------ #
    def _open_position(
        self,
        direction: int,
        bar: int,
        timestamp: pd.Timestamp,
        fill_price: float,
        atr_at_entry: float,
        equity: float,
    ) -> _Position:
        """Place the initial hard stop and the trail activation threshold.

        Both are anchored on ``ATR(14)`` **as of the signal bar** — the last
        fully closed bar before the fill. Using the fill bar's own ATR would
        read a value that is not known until that bar closes.
        """
        cfg = self.strategy
        stop_distance = cfg.stop_atr_mult * atr_at_entry
        activation_distance = cfg.activation_atr_mult * atr_at_entry

        stop = fill_price - direction * stop_distance
        activation_price = fill_price + direction * activation_distance
        lots = self._size_position(stop_distance, equity)

        return _Position(
            direction=direction,
            entry_bar=bar,
            entry_time=timestamp,
            entry_price=fill_price,
            lots=lots,
            atr_stop_at_entry=atr_at_entry,
            stop=stop,
            activation_price=activation_price,
        )

    def _size_position(self, stop_distance: float, equity: float) -> float:
        """Fixed lots by default; fixed-fractional risk sizing when configured."""
        cfg = self.strategy
        if cfg.risk_per_trade_pct is None:
            return cfg.lots
        risk_usd = equity * cfg.risk_per_trade_pct
        risk_per_lot = stop_distance * self.costs.usd_per_price_point_per_lot
        if risk_per_lot <= 0:
            return 0.0
        return float(np.clip(risk_usd / risk_per_lot, 0.0, cfg.max_lots))

    def _manage_bar(
        self,
        position: _Position,
        bar: int,
        timestamp: pd.Timestamp,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        atr_trail_now: float,
        force_flat: bool,
        is_last_bar: bool,
        trade_id: int,
        equity_before: float,
    ) -> Optional[Trade]:
        """Advance one bar of position state. Returns a ``Trade`` on exit."""
        cfg = self.strategy
        d = position.direction
        bars_held = bar - position.entry_bar + 1

        # ---- Excursion bookkeeping (for MAE/MFE diagnostics) -------------- #
        favourable = (bar_high - position.entry_price) if d == LONG else (
            position.entry_price - bar_low
        )
        adverse = (position.entry_price - bar_low) if d == LONG else (
            bar_high - position.entry_price
        )
        position.mfe = max(position.mfe, favourable)
        position.mae = max(position.mae, adverse)

        # ---- 1. ADVERSE FIRST: did this bar take out the stop? ------------ #
        stop_hit = (bar_low <= position.stop) if d == LONG else (bar_high >= position.stop)
        if stop_hit:
            # A gap through the stop fills at the open, not at the stop price.
            gapped = (bar_open <= position.stop) if d == LONG else (bar_open >= position.stop)
            fill = bar_open if gapped else position.stop
            reason = EXIT_TRAIL if position.activated else EXIT_STOP
            return self._close_position(
                position, trade_id, bar, timestamp, fill, reason, bars_held, equity_before
            )

        # ---- 2. Arm the trail once the excursion threshold is cleared ------ #
        if not position.activated:
            reached = (
                bar_high >= position.activation_price
                if d == LONG
                else bar_low <= position.activation_price
            )
            if reached:
                position.activated = True

        # ---- 3. Advance the trail (ratchet only, anchored on the close) ---- #
        if position.activated and np.isfinite(atr_trail_now) and atr_trail_now > 0:
            candidate = bar_close - d * cfg.trail_atr_mult * atr_trail_now
            # A stop may only ever move in the trade's favour.
            position.stop = max(position.stop, candidate) if d == LONG else min(
                position.stop, candidate
            )

        # ---- 4. Time stop -------------------------------------------------- #
        if bars_held >= cfg.time_stop_bars:
            return self._close_position(
                position, trade_id, bar, timestamp, bar_close, EXIT_TIME,
                bars_held, equity_before,
            )

        # ---- 5. Session boundary / end of data ----------------------------- #
        if force_flat:
            reason = EXIT_EOD if is_last_bar else EXIT_SESSION
            return self._close_position(
                position, trade_id, bar, timestamp, bar_close, reason,
                bars_held, equity_before,
            )

        return None

    def _close_position(
        self,
        position: _Position,
        trade_id: int,
        bar: int,
        timestamp: pd.Timestamp,
        exit_price: float,
        reason: str,
        bars_held: int,
        equity_before: float,
    ) -> Trade:
        """Book the round trip, applying friction once."""
        gross_move = position.direction * (exit_price - position.entry_price)
        gross_pnl = self.costs.price_move_to_usd(gross_move, position.lots)
        friction = self.costs.friction_usd(position.lots)
        net_pnl = gross_pnl - friction

        return Trade(
            trade_id=trade_id,
            direction=position.direction,
            entry_time=position.entry_time,
            exit_time=timestamp,
            entry_bar=position.entry_bar,
            exit_bar=bar,
            bars_held=bars_held,
            entry_price=position.entry_price,
            exit_price=exit_price,
            lots=position.lots,
            initial_stop=position.initial_stop,
            final_stop=position.stop,
            atr_stop_at_entry=position.atr_stop_at_entry,
            activation_price=position.activation_price,
            trail_activated=position.activated,
            exit_reason=reason,
            gross_price_move=gross_move,
            gross_pnl=gross_pnl,
            friction=friction,
            net_pnl=net_pnl,
            mae_price=position.mae,
            mfe_price=position.mfe,
            equity_after=equity_before + net_pnl,
        )

    # ------------------------------------------------------------------ #
    # Equity curve
    # ------------------------------------------------------------------ #
    def _build_equity_curve(self, index: pd.DatetimeIndex) -> pd.Series:
        """Realised-equity step function on the M1 grid.

        Equity steps at each trade's *exit* bar. Because H_GS1 holds for at most
        ``time_stop_bars`` minutes, marking open positions to market would move
        the drawdown figures by minutes, not materially — and realised equity
        keeps the drawdown definition unambiguous.
        """
        equity = pd.Series(
            self.strategy.initial_capital, index=index, dtype="float64", name="equity"
        )
        if not self.trades:
            return equity

        pnl = pd.Series(0.0, index=index, dtype="float64")
        for trade in self.trades:
            pnl.iloc[trade.exit_bar] += trade.net_pnl
        return (self.strategy.initial_capital + pnl.cumsum()).rename("equity")


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class BacktestResult:
    """Everything a run produces. Metrics are computed lazily on request."""

    config: BacktestConfig
    features: FeatureSet
    trades_frame: pd.DataFrame
    trades: List[Trade]
    equity: pd.Series

    def metrics(self) -> Dict[str, Any]:
        from .metrics import PerformanceAnalytics  # local import avoids a cycle

        return PerformanceAnalytics(self).compute()

    def report(self) -> str:
        from .metrics import PerformanceAnalytics

        return PerformanceAnalytics(self).report()


def trades_to_frame(trades: List[Trade]) -> pd.DataFrame:
    """Convert a list of :class:`Trade` records into a tidy DataFrame."""
    columns = list(Trade.__dataclass_fields__.keys()) + ["is_winner", "is_churn"]
    if not trades:
        return pd.DataFrame(columns=columns)

    rows = []
    for t in trades:
        row = asdict(t)
        row["is_winner"] = t.is_winner
        row["is_churn"] = t.is_churn
        rows.append(row)

    frame = pd.DataFrame(rows, columns=columns)
    frame["side"] = np.where(frame["direction"] == LONG, "long", "short")
    return frame
