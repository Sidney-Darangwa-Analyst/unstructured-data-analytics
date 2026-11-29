"""
Synthetic XAUUSD M1 OHLCV generator.

The point of this module is *not* to be a faithful model of gold. It is to
produce a bar series with the handful of properties H_GS1 actually interacts
with, so that the engine can be exercised end-to-end out of the box:

* **Internally consistent OHLC.** Each minute is built from a simulated
  intra-minute path, so ``low <= min(open, close) <= max(open, close) <= high``
  holds by construction rather than by clipping.
* **Persistent drift.** A mean-reverting (Ornstein-Uhlenbeck) drift process
  creates multi-hour trends, so the M5 regime gate has something to gate on.
* **Volatility clustering + intraday seasonality.** A GARCH(1,1)-flavoured
  variance process is multiplied by a session profile that peaks across the
  12:00-17:00 UTC London/NY overlap.
* **Volume that co-moves with volatility.** Breakout bars carry genuine volume
  expansion, so the ``1.5x`` volume filter is not just noise.

Results are reproducible for a given ``seed``. Nothing here should be mistaken
for a distributional claim about real gold — calibrate on real ticks before any
result from this engine is treated as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticDataParams:
    """Tunable knobs for the synthetic generator."""

    start_price: float = 2_400.00
    # Baseline per-minute return volatility (~0.02% -> roughly $0.48 on a
    # $2400 gold price, which is a realistic quiet-minute range).
    base_vol_bp: float = 2.0            # in basis points of price, per minute
    garch_omega: float = 0.05           # long-run variance weight
    garch_alpha: float = 0.10           # shock persistence
    garch_beta: float = 0.85            # variance persistence
    ou_drift_halflife_min: float = 90.0  # half-life of the trend process
    # Scale of the per-minute drift. Calibrated so a 10k-bar sample drifts a
    # few percent end-to-end (gold's ~15% annualised vol over ~7 trading days)
    # rather than the 10%+ an unconstrained OU sum would produce.
    ou_drift_vol_bp: float = 0.22
    session_peak_multiplier: float = 2.4  # vol multiplier at the 12-17 UTC peak
    session_trough_multiplier: float = 0.45  # vol multiplier in the dead zone
    intraminute_steps: int = 10         # sub-steps used to build each OHLC bar
    base_volume: float = 320.0          # mean ticks/contracts per minute
    volume_vol_beta: float = 2.2        # sensitivity of volume to |return|
    volume_noise_k: float = 6.0         # gamma shape; higher -> less dispersion
    tick_size: float = 0.01             # XAUUSD quoted to 2 dp


def _session_volatility_profile(hours: np.ndarray, params: SyntheticDataParams) -> np.ndarray:
    """Intraday volatility multiplier as a smooth function of UTC hour.

    A raised-cosine bump centred on 14:30 UTC (the middle of the London/NY
    overlap) with a ~7 hour support, floored at the trough multiplier. This
    gives the overlap genuinely fatter bars than the Asian session, which is
    what makes a session filter worth having in the first place.
    """
    centre, width = 14.5, 7.0
    # Distance from the centre, wrapped onto [-12, 12) so 23:00 is near 00:00.
    delta = np.mod(hours - centre + 12.0, 24.0) - 12.0
    bump = np.where(
        np.abs(delta) <= width / 2.0,
        0.5 * (1.0 + np.cos(2.0 * np.pi * delta / width)),
        0.0,
    )
    trough = params.session_trough_multiplier
    return trough + (params.session_peak_multiplier - trough) * bump


def _weekday_minute_index(n_bars: int, start: pd.Timestamp) -> pd.DatetimeIndex:
    """A minute index of length ``n_bars`` covering weekdays only.

    Gold trades ~23h/day Sunday evening to Friday evening; we approximate that
    by dropping Saturday and Sunday entirely. The weekend *gap* matters because
    it is where an unguarded backtest silently carries indicator state across a
    discontinuity — here the engine simply never holds a position across it.
    """
    # Over-allocate (7/5 plus slack), filter weekends, then truncate.
    raw = pd.date_range(start=start, periods=int(n_bars * 1.6) + 2_880, freq="min", tz="UTC")
    weekdays = raw[raw.dayofweek < 5]
    if len(weekdays) < n_bars:  # pragma: no cover - only on absurd n_bars
        raise ValueError("could not build a long enough weekday index")
    return weekdays[:n_bars]


def generate_synthetic_m1(
    n_bars: int = 10_000,
    seed: int = 7,
    start: str | pd.Timestamp = "2026-01-05 00:00",
    params: SyntheticDataParams | None = None,
) -> pd.DataFrame:
    """Generate ``n_bars`` of synthetic XAUUSD M1 OHLCV data.

    Parameters
    ----------
    n_bars
        Number of one-minute bars to produce.
    seed
        Seed for the PRNG; identical seeds give identical data.
    start
        First bar timestamp. Interpreted as UTC. Defaults to a Monday.
    params
        Optional :class:`SyntheticDataParams` override.

    Returns
    -------
    pandas.DataFrame
        Columns ``['open', 'high', 'low', 'close', 'volume']`` indexed by a
        tz-aware (UTC) ``DatetimeIndex`` at 1-minute frequency, weekends removed.
    """
    if n_bars < 1:
        raise ValueError("n_bars must be >= 1")
    params = params or SyntheticDataParams()
    rng = np.random.default_rng(seed)

    index = _weekday_minute_index(n_bars, pd.Timestamp(start, tz="UTC"))
    hours = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    session_mult = _session_volatility_profile(hours, params)

    # ---- 1. Ornstein-Uhlenbeck drift: creates multi-hour directional runs -- #
    phi = 0.5 ** (1.0 / params.ou_drift_halflife_min)     # AR(1) coefficient
    drift_sigma = params.ou_drift_vol_bp * 1e-4
    # Stationary innovation scale so the OU process has unit-ish stationary vol.
    innovation_scale = drift_sigma * np.sqrt(1.0 - phi**2)
    shocks = rng.normal(0.0, innovation_scale, size=n_bars)
    drift = np.empty(n_bars, dtype="float64")
    drift[0] = rng.normal(0.0, drift_sigma)
    for i in range(1, n_bars):
        drift[i] = phi * drift[i - 1] + shocks[i]

    # ---- 2. GARCH(1,1) variance, scaled by the session profile ------------ #
    base_var = (params.base_vol_bp * 1e-4) ** 2
    omega = params.garch_omega * base_var
    alpha, beta = params.garch_alpha, params.garch_beta
    variance = np.empty(n_bars, dtype="float64")
    variance[0] = base_var
    innovations = rng.standard_t(df=5, size=n_bars) / np.sqrt(5.0 / 3.0)  # unit var, fat tails
    epsilon = np.empty(n_bars, dtype="float64")
    for i in range(n_bars):
        if i > 0:
            variance[i] = omega + alpha * epsilon[i - 1] ** 2 + beta * variance[i - 1]
        epsilon[i] = np.sqrt(variance[i]) * innovations[i]

    minute_sigma = np.sqrt(variance) * session_mult
    minute_return = drift + epsilon * session_mult

    # ---- 3. Build each minute from an intra-minute Brownian bridge --------- #
    # Sub-step returns are scaled by 1/sqrt(k) so the k sub-steps aggregate to
    # the intended per-minute volatility, then re-centred and re-scaled so the
    # path lands exactly on the target close. This keeps OHLC self-consistent
    # AND preserves the GARCH/seasonality structure at the minute level.
    k = params.intraminute_steps
    sub = rng.normal(0.0, 1.0, size=(n_bars, k))
    sub -= sub.mean(axis=1, keepdims=True)          # remove the path's own drift
    sub *= (minute_sigma / np.sqrt(k))[:, None]     # scale to per-sub-step vol
    sub += (minute_return / k)[:, None]             # lay the target return on top

    log_price = np.log(params.start_price) + np.cumsum(sub.reshape(-1))
    path = np.exp(log_price).reshape(n_bars, k)

    prev_close = np.empty(n_bars, dtype="float64")
    prev_close[0] = params.start_price
    prev_close[1:] = path[:-1, -1]

    open_ = prev_close                              # continuous quoting: no gaps
    close = path[:, -1]
    high = np.maximum(path.max(axis=1), np.maximum(open_, close))
    low = np.minimum(path.min(axis=1), np.minimum(open_, close))

    # ---- 4. Volume: a gamma draw whose mean scales with realised range ----- #
    realised = np.abs(np.log(close / open_))
    intensity = 1.0 + params.volume_vol_beta * realised / max(base_var**0.5, 1e-12)
    mean_volume = params.base_volume * session_mult * np.clip(intensity, 0.2, 12.0)
    shape = params.volume_noise_k
    volume = rng.gamma(shape=shape, scale=mean_volume / shape)

    frame = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.maximum(np.round(volume), 1.0),
        },
        index=index,
    )
    frame.index.name = "timestamp"

    # Quantise to the tick grid, then repair the OHLC ordering that rounding
    # can violate by a single tick.
    tick = params.tick_size
    for col in ("open", "high", "low", "close"):
        frame[col] = np.round(frame[col] / tick) * tick
    frame["high"] = frame[["open", "high", "close"]].max(axis=1)
    frame["low"] = frame[["open", "low", "close"]].min(axis=1)

    return frame


def load_m1_csv(path: str, tz: str = "UTC") -> pd.DataFrame:
    """Load real M1 OHLCV data from CSV and coerce it into the engine's schema.

    Expects a timestamp column (named ``timestamp``, ``time``, ``date`` or
    ``datetime``) plus ``open/high/low/close/volume`` in any capitalisation.
    """
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]

    time_col = next(
        (c for c in ("timestamp", "datetime", "time", "date") if c in raw.columns), None
    )
    if time_col is None:
        raise ValueError("CSV must contain a timestamp/datetime/time/date column")

    missing = {"open", "high", "low", "close", "volume"} - set(raw.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    stamps = pd.to_datetime(raw[time_col], utc=False)
    stamps = stamps.dt.tz_localize(tz) if stamps.dt.tz is None else stamps.dt.tz_convert(tz)

    frame = raw.set_index(stamps)[["open", "high", "low", "close", "volume"]].astype("float64")
    frame.index.name = "timestamp"
    return frame.sort_index()
