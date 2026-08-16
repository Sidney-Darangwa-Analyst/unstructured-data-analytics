"""
H_GS1 -- High-Frequency Spot Gold (XAUUSD) Trend-Following Scalper
==================================================================

Vectorised / event-driven hybrid backtesting framework.

    * Indicators, gates and entry triggers are computed VECTORISED (pandas/numpy)
      over the whole M1 history in one pass.
    * Position lifecycle (hard stop -> trail activation -> ratcheting trail ->
      time stop) is resolved EVENT-DRIVEN, bar-by-bar, on raw numpy arrays.

Strategy specification
----------------------
Asset            : XAUUSD spot, 1.0 lot = 100 oz ($1.00 move = $100 / lot)
Timeframes       : M1 execution, M5 regime filter
Session gate     : 12:00 <= t < 17:00 UTC (London / New York overlap)

Regime filter (M5)
    Long  gate : EMA(21) > EMA(200) and d/dt EMA(21) > 0
    Short gate : EMA(21) < EMA(200) and d/dt EMA(21) < 0

Entry trigger (M1)
    Long  : close > Donchian_upper(10) and volume > 1.5 * SMA_volume(20)
    Short : close < Donchian_lower(10) and volume > 1.5 * SMA_volume(20)

Execution engine (M1)
    Initial hard SL : entry +/- 1.2 * ATR(14)
    Trail arming    : price must achieve +1.0 * ATR(14) of open profit
    Trail step      : once armed, stop tracks close -/+ 1.5 * ATR(5) (ratchet only)
    Time stop       : flat at market after 15 M1 bars in position

Friction
    $0.35 / oz round trip (spread + commission + one tick of slippage)
    = $35.00 per 1.0 lot round turn.

Look-ahead controls
-------------------
1. M5 bars are built with ``closed='left', label='left'`` and then re-stamped to
   their *bin-end* timestamp before being joined onto M1. An M5 bar covering
   [12:00, 12:05) therefore only becomes visible to the M1 stream at 12:05 --
   the instant it is genuinely complete.
2. Donchian channels and the volume baseline are ``.shift(1)``-ed so the current
   bar can never be part of the channel it is required to break.
3. A signal formed on the close of bar *t* is filled at the OPEN of bar *t+1*.
4. Stop levels applied during bar *i* were fixed on the close of bar *i-1*.

Usage
-----
    python src/backtester.py                 # default 90-day synthetic sample
    python src/backtester.py --days 30 --seed 7 --no-save
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #

MINUTES_PER_DAY = 1440


@dataclass(frozen=True)
class Config:
    """Immutable strategy / market / cost parameter block."""

    # -- session gate (UTC) --------------------------------------------------
    session_start_min: int = 12 * 60          # 12:00 UTC inclusive
    session_end_min: int = 17 * 60            # 17:00 UTC exclusive

    # -- M5 regime filter ----------------------------------------------------
    ema_fast: int = 21
    ema_slow: int = 200

    # -- M1 entry trigger ----------------------------------------------------
    donchian_len: int = 10
    vol_lookback: int = 20
    vol_multiple: float = 1.5

    # -- M1 execution engine -------------------------------------------------
    atr_stop_len: int = 14                    # ATR used for hard SL + arming
    atr_trail_len: int = 5                    # ATR used for the dynamic trail
    hard_stop_atr: float = 1.2
    trail_arm_atr: float = 1.0
    trail_step_atr: float = 1.5
    time_stop_bars: int = 15

    # -- contract / cost -----------------------------------------------------
    lots: float = 1.0
    oz_per_lot: float = 100.0                 # $1.00 move = $100 per 1.0 lot
    round_trip_cost_per_oz: float = 0.35      # 3.5 "pips" of gold
    initial_equity: float = 100_000.0

    # -- housekeeping --------------------------------------------------------
    flat_at_session_end: bool = True          # never carry risk past 17:00 UTC
    tick_size: float = 0.01

    @property
    def cost_per_trade(self) -> float:
        """Round-trip friction in dollars for the configured position size."""
        return self.round_trip_cost_per_oz * self.oz_per_lot * self.lots

    @property
    def dollars_per_point(self) -> float:
        """P&L in dollars for a $1.00 move in gold at the configured size."""
        return self.oz_per_lot * self.lots


# --------------------------------------------------------------------------- #
#  1. Synthetic market data generator
# --------------------------------------------------------------------------- #

def _build_m1_index(days: int, start: str = "2024-01-02") -> pd.DatetimeIndex:
    """Continuous 24h M1 stamps for `days` consecutive weekdays (UTC)."""
    sessions = pd.bdate_range(start=start, periods=days, tz="UTC")
    minutes = pd.to_timedelta(np.arange(MINUTES_PER_DAY), unit="m")
    stamps = (sessions.values[:, None] + minutes.values[None, :]).reshape(-1)
    return pd.DatetimeIndex(stamps, tz="UTC", name="timestamp")


def _intraday_seasonality(minute_of_day: np.ndarray) -> np.ndarray:
    """
    Volatility multiplier as a function of UTC minute-of-day.

    Three overlapping gaussian humps reproduce the familiar gold profile:
    a thin Asian session, a London-open expansion, and the fat 12:00-17:00
    London/NY overlap where this strategy is allowed to trade.
    """
    def hump(centre_min: float, width_min: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((minute_of_day - centre_min) / width_min) ** 2)

    return (
        0.40                              # Asian / overnight floor
        + hump(8 * 60 + 30, 70, 0.70)     # London open
        + hump(13 * 60 + 30, 115, 1.05)   # London / NY overlap  <-- trading window
        + hump(19 * 60 + 30, 65, 0.35)    # NY afternoon / COMEX close
    )


def generate_synthetic_m1(
    days: int = 90,
    seed: int = 42,
    start_price: float = 2350.0,
    sub_steps: int = 12,
    base_vol_bp: float = 3.2,
    trend_strength: float = 0.06,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """
    Generate a synthetic but structurally realistic XAUUSD M1 OHLCV series.

    The generator layers four effects so the tape is not a naive random walk:

    1. **Regime drift** -- a 3-state Markov chain (up-trend / down-trend / range)
       with ~4-hour expected dwell time, giving the M5 EMA filter something real
       to detect instead of pure noise.
    2. **Stochastic volatility** -- persistent AR(1) log-vol plus Poisson news
       shocks that decay, producing genuine intraday volatility *spikes* and
       volatility clustering.
    3. **Intraday seasonality** -- the seasonal multiplier above.
    4. **Coherent OHLC** -- every M1 bar is walked as `sub_steps` sub-ticks, so
       high/low are true path extrema rather than fabricated offsets.

    Volume is driven by realised bar volatility (|z|) plus its own seasonality
    and lognormal noise, which is what makes the 1.5x volume-surge filter
    meaningful rather than a coin flip.
    """
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)

    idx = _build_m1_index(days)
    n = len(idx)
    minute_of_day = (idx.hour * 60 + idx.minute).to_numpy()
    seas = _intraday_seasonality(minute_of_day)

    # -- (1) regime drift ----------------------------------------------------
    # states: 0 = range, 1 = up-trend, 2 = down-trend
    trans = np.array(
        [[1.0 - 1.0 / 180.0, 1.0 / 360.0, 1.0 / 360.0],     # range  ~3h dwell
         [1.0 / 240.0, 1.0 - 1.0 / 200.0, 1.0 / 1200.0],    # up     ~3.3h dwell
         [1.0 / 240.0, 1.0 / 1200.0, 1.0 - 1.0 / 200.0]],   # down   ~3.3h dwell
    )
    trans /= trans.sum(axis=1, keepdims=True)

    draws = rng.random(n)
    state = np.empty(n, dtype=np.int8)
    cur = 0
    cum = np.cumsum(trans, axis=1)
    for i in range(n):
        cur = int(np.searchsorted(cum[cur], draws[i]))
        state[i] = cur
    drift_sign = np.array([0.0, 1.0, -1.0])[state]

    # -- (2) stochastic volatility + news shocks -----------------------------
    log_vol = np.empty(n)
    lv, phi, eta = 0.0, 0.995, 0.055
    shocks = rng.normal(0.0, eta, n)
    jump_hits = rng.random(n) < (1.0 / 900.0)          # ~1.6 news pops / day
    jump_size = np.where(jump_hits, rng.gamma(2.2, 0.42, n), 0.0)
    for i in range(n):
        lv = phi * lv + shocks[i] + jump_size[i]
        lv = min(lv, 2.3)                              # keep spikes finite
        log_vol[i] = lv
    vol_state = np.exp(log_vol)

    base_vol = base_vol_bp / 10_000.0                  # per-bar log-return sigma
    sigma_bar = base_vol * seas * vol_state
    # Trend strength is the single most abusable knob in a synthetic study: an
    # inflated drift hands a momentum system free alpha. `trend_strength` is the
    # per-bar drift expressed in units of that bar's sigma, i.e. the information
    # ratio of the regime. Real intraday gold momentum lives around 0.03-0.08.
    mu_bar = drift_sign * trend_strength * sigma_bar

    # -- (4) coherent intrabar path ------------------------------------------
    s = sub_steps
    step_mu = (mu_bar / s)[:, None]
    step_sd = (sigma_bar / np.sqrt(s))[:, None]
    steps = rng.normal(size=(n, s)) * step_sd + step_mu
    intrabar = np.cumsum(steps, axis=1)

    bar_ret = intrabar[:, -1]
    log_open = np.log(start_price) + np.concatenate(([0.0], np.cumsum(bar_ret)[:-1]))
    log_path = log_open[:, None] + intrabar

    tick = cfg.tick_size
    op = np.round(np.exp(log_open) / tick) * tick
    hi = np.round(np.maximum(np.exp(log_path).max(axis=1), np.exp(log_open)) / tick) * tick
    lo = np.round(np.minimum(np.exp(log_path).min(axis=1), np.exp(log_open)) / tick) * tick
    cl = np.round(np.exp(log_path[:, -1]) / tick) * tick
    hi = np.maximum.reduce([hi, op, cl])
    lo = np.minimum.reduce([lo, op, cl])

    # -- volume --------------------------------------------------------------
    z = np.abs(bar_ret) / np.maximum(sigma_bar, 1e-12)
    vol_noise = np.exp(rng.normal(0.0, 0.38, n))
    volume = 110.0 * (0.30 + seas) * (0.55 + 0.95 * z) * vol_noise
    volume = np.maximum(np.rint(volume), 1.0)

    return pd.DataFrame(
        {"open": op, "high": hi, "low": lo, "close": cl, "volume": volume},
        index=idx,
    )


# --------------------------------------------------------------------------- #
#  2. Indicators
# --------------------------------------------------------------------------- #

def ema(series: pd.Series, span: int) -> pd.Series:
    """Standard exponential moving average (recursive, no warm-up rescaling)."""
    return series.ewm(span=span, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr_wilder(df: pd.DataFrame, length: int) -> pd.Series:
    """Wilder's ATR (RMA smoothing, alpha = 1/length)."""
    return true_range(df).ewm(alpha=1.0 / length, adjust=False).mean()


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Aggregate to any coarser timeframe with strictly left-closed, left-labelled
    bins.

    A bar stamped 12:00 on a '5min' rule spans [12:00, 12:05) -- the 12:05 input
    bar belongs to the *next* output bar, so no future information can bleed
    backwards. Callers that join the result onto a finer clock must re-stamp to
    the bin END (see `bin_end_stamp`), because that is the first instant the bar
    is actually complete.
    """
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    out = df.resample(rule, closed="left", label="left").agg(agg)
    return out.dropna(subset=["open"])


def bin_end_stamp(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Re-stamp a resampled frame from bin-start to bin-end (completion time)."""
    out = df.copy()
    out.index = out.index + pd.tseries.frequencies.to_offset(rule)
    return out


def resample_m5(m1: pd.DataFrame) -> pd.DataFrame:
    """M1 -> M5, left-closed / left-labelled."""
    return resample_ohlc(m1, "5min")


def m5_regime_gates(m5: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Long/short regime gates stamped at the moment each M5 bar *completes*."""
    fast = ema(m5["close"], cfg.ema_fast)
    slow = ema(m5["close"], cfg.ema_slow)
    slope = fast.diff()

    gates = pd.DataFrame(
        {
            "long_gate": (fast > slow) & (slope > 0),
            "short_gate": (fast < slow) & (slope < 0),
            "m5_ema_fast": fast,
            "m5_ema_slow": slow,
        }
    )
    # Warm-up: the slow EMA is meaningless before `ema_slow` bars exist.
    gates.iloc[: cfg.ema_slow, gates.columns.get_indexer(["long_gate", "short_gate"])] = False

    # Re-stamp to bin-END: this is the single line that kills M5 look-ahead.
    gates.index = gates.index + pd.Timedelta("5min")
    return gates


def build_feature_frame(m1: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Vectorised pass: every gate, channel, ATR and trigger for the full history."""
    f = m1.copy()

    # --- M5 regime, forward-filled onto the M1 clock -------------------------
    gates = m5_regime_gates(resample_m5(m1), cfg)
    mapped = gates.reindex(f.index, method="ffill")
    f["long_gate"] = mapped["long_gate"].fillna(False).astype(bool)
    f["short_gate"] = mapped["short_gate"].fillna(False).astype(bool)
    f["m5_ema_fast"] = mapped["m5_ema_fast"]
    f["m5_ema_slow"] = mapped["m5_ema_slow"]

    # --- M1 breakout channel (prior N bars only) -----------------------------
    f["don_up"] = f["high"].rolling(cfg.donchian_len).max().shift(1)
    f["don_dn"] = f["low"].rolling(cfg.donchian_len).min().shift(1)

    # --- M1 volume surge baseline (prior N bars only) ------------------------
    f["vol_avg"] = f["volume"].rolling(cfg.vol_lookback).mean().shift(1)
    f["vol_surge"] = f["volume"] > cfg.vol_multiple * f["vol_avg"]

    # --- ATRs ----------------------------------------------------------------
    f["atr_stop"] = atr_wilder(m1, cfg.atr_stop_len)
    f["atr_trail"] = atr_wilder(m1, cfg.atr_trail_len)

    # --- session gate --------------------------------------------------------
    mod = f.index.hour * 60 + f.index.minute
    f["in_session"] = (mod >= cfg.session_start_min) & (mod < cfg.session_end_min)

    # --- composite triggers (valid at the CLOSE of the stamped bar) ----------
    warm = cfg.donchian_len + cfg.vol_lookback + cfg.atr_stop_len
    ready = np.zeros(len(f), dtype=bool)
    ready[warm:] = True
    finite = f[["don_up", "don_dn", "vol_avg", "atr_stop", "atr_trail"]].notna().all(axis=1)

    f["long_signal"] = (
        f["long_gate"] & f["in_session"] & f["vol_surge"] & (f["close"] > f["don_up"])
        & ready & finite
    )
    f["short_signal"] = (
        f["short_gate"] & f["in_session"] & f["vol_surge"] & (f["close"] < f["don_dn"])
        & ready & finite
    )
    # A bar can only fire one way.
    both = f["long_signal"] & f["short_signal"]
    f.loc[both, ["long_signal", "short_signal"]] = False
    return f


# --------------------------------------------------------------------------- #
#  3. Event-driven execution engine
# --------------------------------------------------------------------------- #

EXIT_HARD_SL = "HARD_SL"
EXIT_TRAIL = "TRAIL"
EXIT_TIME = "TIME_STOP"
EXIT_SESSION = "SESSION_END"
EXIT_EOD = "DATA_END"


def run_backtest(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Bar-by-bar position state machine over the M1 stream.

    Within a bar the resolution order is deliberately pessimistic:
    stop-out is tested BEFORE the trail is advanced, so a bar that both
    takes out the stop and would have extended the trail is booked as a stop.
    """
    ts = feat.index.to_numpy()
    op = feat["open"].to_numpy(float)
    hi = feat["high"].to_numpy(float)
    lo = feat["low"].to_numpy(float)
    cl = feat["close"].to_numpy(float)
    atr_stop = feat["atr_stop"].to_numpy(float)
    atr_trail = feat["atr_trail"].to_numpy(float)
    long_sig = feat["long_signal"].to_numpy(bool)
    short_sig = feat["short_signal"].to_numpy(bool)
    in_sess = feat["in_session"].to_numpy(bool)
    n = len(feat)

    dpp = cfg.dollars_per_point
    cost = cfg.cost_per_trade

    trades: List[Dict] = []

    # -- live position state -------------------------------------------------
    side = 0                 # +1 long, -1 short, 0 flat
    entry_px = 0.0
    entry_i = 0
    stop_px = 0.0
    atr_entry = 0.0          # ATR(14) frozen at the signal bar
    armed = False
    mfe = 0.0                # max favourable excursion, price units

    def book(exit_i: int, exit_px: float, reason: str) -> None:
        nonlocal side
        gross = (exit_px - entry_px) * side * dpp
        trades.append(
            {
                "entry_time": ts[entry_i],
                "exit_time": ts[exit_i],
                "side": "LONG" if side > 0 else "SHORT",
                "entry_px": entry_px,
                "exit_px": exit_px,
                "bars_held": exit_i - entry_i + 1,
                "atr_entry": atr_entry,
                "exit_reason": reason,
                "trail_armed": armed,
                "mfe_atr": mfe / atr_entry if atr_entry > 0 else np.nan,
                "gross_pnl": gross,
                "cost": cost,
                "net_pnl": gross - cost,
            }
        )
        side = 0

    for i in range(1, n):
        # ---------------- manage an already-open position -------------------
        if side != 0:
            exited = False

            # 1. gap through the stop -> fill at the open (worst realistic case)
            if side > 0 and op[i] <= stop_px:
                book(i, op[i], EXIT_TRAIL if armed else EXIT_HARD_SL)
                exited = True
            elif side < 0 and op[i] >= stop_px:
                book(i, op[i], EXIT_TRAIL if armed else EXIT_HARD_SL)
                exited = True

            # 2. intrabar stop touch
            if not exited:
                if side > 0 and lo[i] <= stop_px:
                    book(i, stop_px, EXIT_TRAIL if armed else EXIT_HARD_SL)
                    exited = True
                elif side < 0 and hi[i] >= stop_px:
                    book(i, stop_px, EXIT_TRAIL if armed else EXIT_HARD_SL)
                    exited = True

            # 3. session flat-out then time stop (both fill at the bar close)
            if not exited and cfg.flat_at_session_end and not in_sess[i]:
                book(i, cl[i], EXIT_SESSION)
                exited = True

            if not exited and (i - entry_i + 1) >= cfg.time_stop_bars:
                book(i, cl[i], EXIT_TIME)
                exited = True

            # 4. still open -> arm / advance the trail on this bar's close
            if not exited:
                fav = (hi[i] - entry_px) if side > 0 else (entry_px - lo[i])
                mfe = max(mfe, fav)
                if not armed and atr_entry > 0 and fav >= cfg.trail_arm_atr * atr_entry:
                    armed = True
                if armed:
                    step = cfg.trail_step_atr * atr_trail[i]
                    if side > 0:
                        stop_px = max(stop_px, cl[i] - step)
                    else:
                        stop_px = min(stop_px, cl[i] + step)
            continue  # a bar that carried a position never opens a new one

        # ---------------- flat: act on the previous bar's signal -------------
        if not in_sess[i]:
            continue
        want = 1 if long_sig[i - 1] else (-1 if short_sig[i - 1] else 0)
        if want == 0:
            continue

        side = want
        entry_i = i
        entry_px = op[i]                       # fill at next bar's open
        atr_entry = atr_stop[i - 1]            # ATR known at the signal close
        if not np.isfinite(atr_entry) or atr_entry <= 0:
            side = 0
            continue
        stop_px = entry_px - side * cfg.hard_stop_atr * atr_entry
        armed = False
        mfe = 0.0

        # the entry bar itself is still a live risk bar -> test the hard stop
        if side > 0 and lo[i] <= stop_px:
            book(i, stop_px, EXIT_HARD_SL)
            continue
        if side < 0 and hi[i] >= stop_px:
            book(i, stop_px, EXIT_HARD_SL)
            continue

        fav = (hi[i] - entry_px) if side > 0 else (entry_px - lo[i])
        mfe = max(mfe, fav)
        if fav >= cfg.trail_arm_atr * atr_entry:
            armed = True
            step = cfg.trail_step_atr * atr_trail[i]
            stop_px = (max(stop_px, cl[i] - step) if side > 0
                       else min(stop_px, cl[i] + step))

    # any position still open when the tape ends is marked out at the last close
    if side != 0:
        book(n - 1, cl[n - 1], EXIT_EOD)

    cols = [
        "entry_time", "exit_time", "side", "entry_px", "exit_px", "bars_held",
        "atr_entry", "exit_reason", "trail_armed", "mfe_atr",
        "gross_pnl", "cost", "net_pnl",
    ]
    return pd.DataFrame(trades, columns=cols)


# --------------------------------------------------------------------------- #
#  4. Performance analytics
# --------------------------------------------------------------------------- #

def _profit_factor(pnl: np.ndarray) -> float:
    gains = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    if losses <= 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def _max_drawdown_pct(equity: np.ndarray) -> Tuple[float, float]:
    """Peak-to-trough drawdown of the realised equity curve, in % and dollars."""
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    i = int(np.argmin(dd))
    return float(dd[i] / peak[i] * 100.0), float(dd[i])


def _sharpe(trades: pd.DataFrame, cfg: Config) -> Tuple[float, int]:
    """
    Annualised Sharpe from DAILY realised returns (252-day convention).

    Days inside the sample with no trade contribute a 0% return, which is the
    honest treatment for a strategy that is only exposed 5 hours a day.
    """
    if trades.empty:
        return float("nan"), 0
    daily = (
        trades.assign(day=pd.DatetimeIndex(trades["exit_time"]).normalize())
        .groupby("day")["net_pnl"].sum()
    )
    span = pd.bdate_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(span, fill_value=0.0)
    equity_bod = cfg.initial_equity + daily.cumsum().shift(1).fillna(0.0)
    rets = daily / equity_bod
    sd = rets.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return float("nan"), len(daily)
    return float(rets.mean() / sd * np.sqrt(252)), len(daily)


def compute_metrics(trades: pd.DataFrame, feat: pd.DataFrame, cfg: Config) -> Dict:
    """Full telemetry block for the report."""
    m: Dict = {
        "bars_m1": len(feat),
        "bars_m5": int(np.ceil(len(feat) / 5)),
        "sample_start": feat.index[0],
        "sample_end": feat.index[-1],
        "session_bars": int(feat["in_session"].sum()),
        "trades": len(trades),
    }
    if trades.empty:
        return m

    net = trades["net_pnl"].to_numpy(float)
    gross = trades["gross_pnl"].to_numpy(float)

    equity = cfg.initial_equity + np.concatenate(([0.0], np.cumsum(net)))
    dd_pct, dd_usd = _max_drawdown_pct(equity)
    sharpe, n_days = _sharpe(trades, cfg)

    wins, losses = net[net > 0], net[net < 0]
    trail_exits = trades["exit_reason"] == EXIT_TRAIL
    churn = trail_exits & (trades["net_pnl"] < 0)

    m.update(
        {
            "longs": int((trades["side"] == "LONG").sum()),
            "shorts": int((trades["side"] == "SHORT").sum()),
            "trades_per_day": len(trades) / max(n_days, 1),
            "win_rate_net": float((net > 0).mean() * 100.0),
            "win_rate_gross": float((gross > 0).mean() * 100.0),
            "pf_gross": _profit_factor(gross),
            "pf_net": _profit_factor(net),
            "gross_pnl": float(gross.sum()),
            "friction": float(trades["cost"].sum()),
            "net_pnl": float(net.sum()),
            "return_pct": float(net.sum() / cfg.initial_equity * 100.0),
            "expectancy": float(net.mean()),
            "avg_win": float(wins.mean()) if wins.size else 0.0,
            "avg_loss": float(losses.mean()) if losses.size else 0.0,
            "payoff": float(wins.mean() / abs(losses.mean())) if wins.size and losses.size else float("nan"),
            "best": float(net.max()),
            "worst": float(net.min()),
            "max_dd_pct": dd_pct,
            "max_dd_usd": dd_usd,
            "sharpe": sharpe,
            "trading_days": n_days,
            "avg_hold": float(trades["bars_held"].mean()),
            "median_hold": float(trades["bars_held"].median()),
            "max_hold": int(trades["bars_held"].max()),
            "churn_rate": float(churn.sum() / len(trades) * 100.0),
            "churn_n": int(churn.sum()),
            "trail_exits": int(trail_exits.sum()),
            "cost_drag_pct": float(trades["cost"].sum() / abs(gross.sum()) * 100.0) if gross.sum() != 0 else float("nan"),
            "exit_mix": trades["exit_reason"].value_counts().to_dict(),
            "equity": equity,
        }
    )
    return m


# --------------------------------------------------------------------------- #
#  5. Reporting
# --------------------------------------------------------------------------- #

def _fmt(x: float, spec: str = "{:,.2f}") -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "inf" if isinstance(x, float) and x == float("inf") else "n/a"
    return spec.format(x)


def render_report(m: Dict, trades: pd.DataFrame, cfg: Config) -> str:
    """Clean ASCII telemetry, built with tabulate."""
    out: List[str] = []
    rule = "=" * 78

    out.append(rule)
    out.append("  H_GS1 :: XAUUSD M1 TREND-FOLLOWING SCALPER  ::  BACKTEST TELEMETRY")
    out.append(rule)

    spec = [
        ["Sample window", f"{m['sample_start']:%Y-%m-%d %H:%M} -> {m['sample_end']:%Y-%m-%d %H:%M} UTC"],
        ["M1 bars / M5 bars", f"{m['bars_m1']:,} / {m['bars_m5']:,}"],
        ["Session gate", "12:00-17:00 UTC  "
                         f"({m['session_bars']:,} eligible M1 bars)"],
        ["Regime filter (M5)", f"EMA{cfg.ema_fast} vs EMA{cfg.ema_slow} + slope"],
        ["Entry trigger (M1)", f"Donchian({cfg.donchian_len}) break + vol > "
                               f"{cfg.vol_multiple}x SMA({cfg.vol_lookback})"],
        ["Risk model", f"SL {cfg.hard_stop_atr}xATR({cfg.atr_stop_len}) | "
                       f"arm +{cfg.trail_arm_atr}xATR | trail "
                       f"{cfg.trail_step_atr}xATR({cfg.atr_trail_len}) | "
                       f"time {cfg.time_stop_bars} bars"],
        ["Friction", f"${cfg.round_trip_cost_per_oz:.2f}/oz round trip = "
                     f"${cfg.cost_per_trade:,.2f} per {cfg.lots} lot"],
    ]
    out.append(tabulate(spec, headers=["CONFIGURATION", ""], tablefmt="grid"))

    if m["trades"] == 0:
        out.append("\n  NO TRADES GENERATED -- filters admitted zero setups.\n")
        return "\n".join(out)

    core = [
        ["Total Trades", f"{m['trades']:,}", f"{m['longs']} long / {m['shorts']} short"],
        ["Win Rate % (net)", _fmt(m["win_rate_net"], "{:.2f} %"), f"gross {m['win_rate_gross']:.2f} %"],
        ["Profit Factor (gross)", _fmt(m["pf_gross"], "{:.3f}"), f"gross P&L ${m['gross_pnl']:,.2f}"],
        ["Profit Factor (net)", _fmt(m["pf_net"], "{:.3f}"), f"after ${m['friction']:,.2f} friction"],
        ["Max Drawdown %", _fmt(m["max_dd_pct"], "{:.2f} %"), f"${m['max_dd_usd']:,.2f} peak-to-trough"],
        ["Sharpe Ratio (ann.)", _fmt(m["sharpe"], "{:.3f}"), f"{m['trading_days']} daily obs, sqrt(252)"],
        ["Avg Holding Time", _fmt(m["avg_hold"], "{:.2f} bars"),
         f"median {m['median_hold']:.0f} / max {m['max_hold']} bars"],
        ["Churn Rate", _fmt(m["churn_rate"], "{:.2f} %"),
         f"{m['churn_n']} of {m['trades']} trailed out at a net loss"],
    ]
    out.append("")
    out.append(tabulate(core, headers=["HEADLINE METRIC", "VALUE", "DETAIL"], tablefmt="grid"))

    pnl = [
        ["Gross P&L", f"${m['gross_pnl']:,.2f}"],
        ["Friction paid", f"-${m['friction']:,.2f}"],
        ["Net P&L", f"${m['net_pnl']:,.2f}"],
        ["Return on $%s equity" % f"{cfg.initial_equity:,.0f}", f"{m['return_pct']:.2f} %"],
        ["Net expectancy / trade", f"${m['expectancy']:,.2f}"],
        ["Avg win / avg loss", f"${m['avg_win']:,.2f} / ${m['avg_loss']:,.2f}"],
        ["Payoff ratio", _fmt(m["payoff"], "{:.3f}")],
        ["Best / worst trade", f"${m['best']:,.2f} / ${m['worst']:,.2f}"],
        ["Trades per day", _fmt(m["trades_per_day"], "{:.2f}")],
        ["Friction as % of gross", _fmt(m["cost_drag_pct"], "{:.2f} %")],
    ]
    out.append("")
    out.append(tabulate(pnl, headers=["P&L DECOMPOSITION", "VALUE"], tablefmt="grid"))

    mix = []
    for reason, cnt in sorted(m["exit_mix"].items(), key=lambda kv: -kv[1]):
        sub = trades[trades["exit_reason"] == reason]["net_pnl"]
        mix.append([
            reason,
            cnt,
            f"{cnt / m['trades'] * 100:.1f} %",
            f"${sub.sum():,.2f}",
            f"${sub.mean():,.2f}",
            f"{(sub > 0).mean() * 100:.1f} %",
        ])
    out.append("")
    out.append(tabulate(
        mix,
        headers=["EXIT REASON", "N", "SHARE", "NET P&L", "AVG", "WIN %"],
        tablefmt="grid",
    ))
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  6. Robustness: seed sweep + randomised-entry null control
# --------------------------------------------------------------------------- #

def shuffle_signals(feat: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Null control: relocate the entry triggers at random among in-session bars.

    Trade count, direction mix and session placement are preserved; only the
    *timing information* is destroyed. If the live strategy cannot beat this
    null, the P&L is coming from the cost/exit structure and the drift of the
    tape -- not from the Donchian/volume trigger.
    """
    rng = np.random.default_rng(seed)
    out = feat.copy()
    pool = np.flatnonzero(feat["in_session"].to_numpy())
    for col in ("long_signal", "short_signal"):
        k = int(feat[col].sum())
        new = np.zeros(len(feat), dtype=bool)
        if k:
            new[rng.choice(pool, size=min(k, pool.size), replace=False)] = True
        out[col] = new
    both = out["long_signal"] & out["short_signal"]
    out.loc[both, "short_signal"] = False
    return out


def run_sweep(seeds: List[int], days: int, cfg: Config, trend: float) -> str:
    """Re-run the whole pipeline across seeds, live vs null, and tabulate."""
    rows, live_pf, null_pf, live_sh = [], [], [], []
    for sd in seeds:
        m1 = generate_synthetic_m1(days=days, seed=sd, trend_strength=trend, cfg=cfg)
        feat = build_feature_frame(m1, cfg)

        lm = compute_metrics(run_backtest(feat, cfg), feat, cfg)
        nm = compute_metrics(run_backtest(shuffle_signals(feat, sd), cfg), feat, cfg)

        live_pf.append(lm.get("pf_net", np.nan))
        null_pf.append(nm.get("pf_net", np.nan))
        live_sh.append(lm.get("sharpe", np.nan))
        rows.append([
            sd,
            lm.get("trades", 0),
            f"{lm.get('pf_gross', float('nan')):.3f}",
            f"{lm.get('pf_net', float('nan')):.3f}",
            f"{lm.get('net_pnl', 0.0):>10,.0f}",
            f"{lm.get('sharpe', float('nan')):.2f}",
            f"{lm.get('max_dd_pct', float('nan')):.1f}%",
            f"{nm.get('pf_net', float('nan')):.3f}",
        ])

    lp = np.array(live_pf, dtype=float)
    np_ = np.array(null_pf, dtype=float)
    rows.append(["-" * 5] * 8)
    rows.append([
        "MEAN", "", "", f"{np.nanmean(lp):.3f}", "", f"{np.nanmean(live_sh):.2f}",
        "", f"{np.nanmean(np_):.3f}",
    ])
    rows.append([
        "MEDIAN", "", "", f"{np.nanmedian(lp):.3f}", "", "", "",
        f"{np.nanmedian(np_):.3f}",
    ])
    rows.append([
        "WIN>1.0", "", "",
        f"{np.mean(lp > 1.0) * 100:.0f}%", "", "", "",
        f"{np.mean(np_ > 1.0) * 100:.0f}%",
    ])

    body = tabulate(
        rows,
        headers=["SEED", "TRADES", "PF gr", "PF net", "NET $", "SHARPE", "MAXDD",
                 "NULL PF net"],
        tablefmt="grid",
    )
    return ("\n  ROBUSTNESS SWEEP -- live strategy vs randomised-entry null\n"
            f"  ({len(seeds)} independent tapes x {days} weekdays each)\n\n" + body + "\n")


# --------------------------------------------------------------------------- #
#  7. Entry point
# --------------------------------------------------------------------------- #

def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="H_GS1 XAUUSD scalper backtester")
    p.add_argument("--days", type=int, default=90, help="synthetic weekdays to generate")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--lots", type=float, default=1.0, help="position size in lots")
    p.add_argument("--cost", type=float, default=0.35, help="round-trip cost per oz ($)")
    p.add_argument("--trend", type=float, default=0.06,
                   help="per-bar drift in sigma units inside a trending regime")
    p.add_argument("--outdir", default="data", help="directory for CSV artefacts")
    p.add_argument("--no-save", action="store_true", help="skip writing CSV artefacts")
    p.add_argument("--sweep", type=int, default=0,
                   help="also run N independent seeds vs a randomised-entry null")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config(lots=args.lots, round_trip_cost_per_oz=args.cost)

    print(f"[H_GS1] generating {args.days} weekdays of synthetic XAUUSD M1 "
          f"({args.days * MINUTES_PER_DAY:,} bars, seed={args.seed}) ...")
    m1 = generate_synthetic_m1(days=args.days, seed=args.seed,
                               trend_strength=args.trend, cfg=cfg)

    print(f"[H_GS1] resampling M1 -> M5 (closed='left', label='left') ...")
    feat = build_feature_frame(m1, cfg)
    print(f"[H_GS1] triggers armed: {int(feat['long_signal'].sum())} long / "
          f"{int(feat['short_signal'].sum())} short")

    print("[H_GS1] running event-driven execution engine ...")
    trades = run_backtest(feat, cfg)
    metrics = compute_metrics(trades, feat, cfg)

    report = render_report(metrics, trades, cfg)
    print()
    print(report)

    if args.sweep > 0:
        print(f"[H_GS1] sweeping {args.sweep} independent tapes (live vs null) ...")
        seeds = [args.seed + 100 * k for k in range(args.sweep)]
        sweep = run_sweep(seeds, args.days, cfg, args.trend)
        print(sweep)
        report = report + "\n" + sweep

    if not args.no_save:
        os.makedirs(args.outdir, exist_ok=True)
        m1.to_csv(os.path.join(args.outdir, "xauusd_m1_synthetic.csv.gz"),
                  compression="gzip")
        resample_m5(m1).to_csv(os.path.join(args.outdir, "xauusd_m5_synthetic.csv.gz"),
                               compression="gzip")
        trades.to_csv(os.path.join(args.outdir, "h_gs1_trades.csv"), index=False)
        with open(os.path.join(args.outdir, "h_gs1_report.txt"), "w") as fh:
            fh.write(report)
        print(f"[H_GS1] artefacts written to ./{args.outdir}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
