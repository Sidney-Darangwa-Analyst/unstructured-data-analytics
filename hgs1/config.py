"""
Configuration objects for the H_GS1 XAUUSD scalper.

Everything that is a *strategy choice* lives in ``StrategyConfig``; everything
that is a *market microstructure / accounting* choice lives in ``CostModel``.
Keeping the two apart means we can re-run the same signal set against a
different broker cost assumption without touching the alpha.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


# --------------------------------------------------------------------------- #
# Cost / contract specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CostModel:
    """Execution friction and contract accounting for spot Gold.

    Contract convention used throughout:
        * 1.0 standard lot = 100 troy oz.
        * A $1.00 move in XAUUSD  ->  $100 P&L per 1.0 lot.
        * "1 pip" is taken as $0.10 of price (the broker convention where
          XAUUSD is quoted to 2 decimals), i.e. $10 per pip per 1.0 lot.

    The round-trip cost is expressed in *price* units ($/oz) so that it can be
    subtracted directly from the gross price excursion of a trade before it is
    converted into dollars. ``0.35 $/oz`` == ``3.5 pips`` == ``$35`` per
    round-trip on a 1.0 lot, and is intended to cover spread + commission +
    one tick of slippage on each side.
    """

    round_trip_cost_per_oz: float = 0.35   # $/oz, all-in, per round trip
    contract_size_oz: float = 100.0        # oz per 1.0 standard lot
    usd_per_price_point_per_lot: float = 100.0  # $ P&L per $1.00 move per lot
    pip_size: float = 0.10                 # price units per "pip"

    # ---- derived helpers -------------------------------------------------- #
    @property
    def round_trip_cost_per_lot(self) -> float:
        """Round-trip friction in USD for a 1.0 lot position."""
        return self.round_trip_cost_per_oz * self.contract_size_oz

    @property
    def round_trip_cost_pips(self) -> float:
        """Round-trip friction expressed in pips."""
        return self.round_trip_cost_per_oz / self.pip_size

    def price_move_to_usd(self, price_move: float, lots: float) -> float:
        """Convert a signed price excursion ($/oz) into USD P&L."""
        return price_move * self.usd_per_price_point_per_lot * lots

    def friction_usd(self, lots: float) -> float:
        """Total round-trip friction in USD for a given position size."""
        return self.round_trip_cost_per_lot * lots


# --------------------------------------------------------------------------- #
# Strategy specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StrategyConfig:
    """Full parameterisation of the H_GS1 trend-following scalper."""

    # ---- Session filter (UTC, half-open interval [start, end)) ------------ #
    session_start_utc: int = 12          # 12:00 UTC — London/NY overlap opens
    session_end_utc: int = 17            # 17:00 UTC — overlap closes
    flatten_at_session_end: bool = True  # force flat on the last in-session bar

    # ---- Regime gate (M5) ------------------------------------------------- #
    m5_fast_ema: int = 21
    m5_slow_ema: int = 200
    m5_slope_lookback: int = 1           # bars used for the EMA21 slope estimate
    m5_min_abs_slope: float = 0.0        # slope must clear this (in $/bar)

    # ---- Entry trigger (M1) ----------------------------------------------- #
    donchian_lookback: int = 10          # prior-N-bar channel, current bar excluded
    volume_lookback: int = 20            # rolling average volume window
    volume_multiple: float = 1.5         # required volume expansion vs. average

    # ---- Execution / trailing engine (M1) --------------------------------- #
    atr_stop_period: int = 14            # ATR used for the initial hard stop
    atr_trail_period: int = 5            # faster ATR used for the dynamic trail
    stop_atr_mult: float = 1.2           # initial hard SL  = entry -/+ 1.2*ATR14
    activation_atr_mult: float = 1.0     # trail arms after +1.0*ATR14 excursion
    trail_atr_mult: float = 1.5          # trail = price -/+ 1.5*ATR5
    time_stop_bars: int = 15             # hard exit after N M1 bars held

    # ---- Position sizing --------------------------------------------------- #
    initial_capital: float = 100_000.0
    lots: float = 1.0                    # fixed size used when risk sizing is off
    risk_per_trade_pct: Optional[float] = None
    # If set (e.g. 0.005 for 0.5%), size is solved from the initial stop distance
    # instead of using the fixed ``lots`` value.
    max_lots: float = 10.0               # sizing cap, applies to risk sizing only

    # ---- Loop mechanics ---------------------------------------------------- #
    cooldown_bars: int = 0               # bars to wait after an exit before re-entry
    allow_longs: bool = True
    allow_shorts: bool = True

    # ---- Metrics ----------------------------------------------------------- #
    trading_days_per_year: int = 252
    risk_free_rate: float = 0.0          # annualised, used by Sharpe/Sortino

    def __post_init__(self) -> None:
        if not 0 <= self.session_start_utc < 24:
            raise ValueError("session_start_utc must be in [0, 24)")
        if not 0 < self.session_end_utc <= 24:
            raise ValueError("session_end_utc must be in (0, 24]")
        if self.session_start_utc >= self.session_end_utc:
            raise ValueError(
                "H_GS1 assumes a session that does not wrap midnight: "
                "session_start_utc must be < session_end_utc"
            )
        if self.m5_fast_ema >= self.m5_slow_ema:
            raise ValueError("m5_fast_ema must be shorter than m5_slow_ema")
        if self.time_stop_bars < 1:
            raise ValueError("time_stop_bars must be >= 1")
        if self.risk_per_trade_pct is not None and self.risk_per_trade_pct <= 0:
            raise ValueError("risk_per_trade_pct must be positive when supplied")
        if not (self.allow_longs or self.allow_shorts):
            raise ValueError("at least one of allow_longs/allow_shorts must be True")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestConfig:
    """Container bundling strategy + costs, so a run is one object."""

    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    costs: CostModel = field(default_factory=CostModel)

    def to_dict(self) -> Dict[str, Any]:
        return {"strategy": asdict(self.strategy), "costs": asdict(self.costs)}
