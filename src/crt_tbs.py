"""
CRT + TBS -- Candle Range Theory bias with a Three Bar Setup trigger
====================================================================

R&D framework for a two-timeframe liquidity-sweep model on spot gold.

    HTF (default H1)  -- Candle Range Theory supplies DIRECTION and LEVELS
    LTF (default M5)  -- Three Bar Setup supplies the ENTRY TIMING

Pattern definitions
-------------------
These are the interpretations this module implements. Every threshold is a
`CrtConfig` field, so a different house definition is a parameter change rather
than a rewrite.

**CRT (Candle Range Theory)** -- a three-candle accumulation / manipulation /
distribution model read on the HTF:

    C1  the RANGE candle. Defines the reference range [C1.low, C1.high].
    C2  the MANIPULATION candle. Trades beyond one extreme of C1 (sweeping the
        liquidity resting there) but CLOSES BACK INSIDE C1's range. The sweep
        is what makes it a CRT; the close-back-inside is what makes it a
        failure, and therefore a signal.
    C3  the DISTRIBUTION candle. The traded window: price is expected to
        expand away from the swept side, toward the opposite extreme of C1.

    Bullish CRT : C2.low  < C1.low  and C2.close > C1.low   -> long during C3
    Bearish CRT : C2.high > C1.high and C2.close < C1.high  -> short during C3

    The setup is CONFIRMED at C2's close, which is exactly C3's open. Nothing
    about C3 is used to detect it.

**TBS (Three Bar Setup)** -- the same sweep-and-reclaim logic read on the LTF,
used only to time an entry in the direction CRT has already chosen:

    bar A   establishes a local extreme (the prior `tbs_lookback`-bar low/high)
    bar B   SWEEPS that extreme (trades through it)
    bar C   RECLAIMS it (closes back on the original side)  -> entry next open

Trade management
----------------
    stop    beyond the sweep extreme (the LTF sweep low/high) + ATR buffer
    target  the opposite extreme of C1's range -- the CRT thesis itself
    time    flat at the close of the C3 candle; the thesis expires with it

Why this file leads with statistics, not P&L
--------------------------------------------
The previous study (H_GS1) established that on generated data a strategy's
headline P&L is mostly a readout of the generator's drift. This module is
therefore built around discriminating tests rather than a profit number:

    * the synthetic tape contains NO engineered CRT structure, so it is a true
      NULL. Any edge measured on it is the pattern reading its own noise.
    * every result is reported against matched null models (random entries,
      and rotated CRT flags that preserve pattern frequency but destroy
      alignment).
    * the edge is reported with a bootstrap CI and a t-stat, plus the sample
      size that WOULD be required to call it -- which is generator-independent
      and the number that actually matters for planning live research.

Usage
-----
    python src/crt_tbs.py                          # full R&D run
    python src/crt_tbs.py --days 250 --boot 5000   # more tape, more resamples
    python src/crt_tbs.py --csv data/real_m1.csv   # real data if you have it
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

from backtester import (
    Config,
    atr_wilder,
    bin_end_stamp,
    generate_synthetic_m1,
    resample_ohlc,
)


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CrtConfig:
    """Every rule threshold in the model. Nothing is hard-coded downstream."""

    # -- timeframes ----------------------------------------------------------
    htf: str = "1h"                     # Candle Range Theory timeframe
    ltf: str = "5min"                   # Three Bar Setup / execution timeframe

    # -- CRT detection -------------------------------------------------------
    require_close_inside: bool = True   # C2 must close back inside C1's range
    min_sweep_atr: float = 0.10         # sweep must exceed C1's extreme by this
    max_sweep_atr: float = 3.00         # ... but not be a runaway breakout
    require_close_half: bool = False    # C2 close in the far half of C1's range
    min_range_atr: float = 0.50         # ignore degenerate (tiny) C1 candles

    # -- TBS trigger ---------------------------------------------------------
    tbs_lookback: int = 3               # bars defining the local extreme (bar A)
    require_body_close: bool = True     # reclaim bar must close in its direction

    # -- execution -----------------------------------------------------------
    stop_buffer_atr: float = 0.25       # buffer beyond the LTF sweep extreme
    target_mode: str = "c1_opposite"    # 'c1_opposite' | 'r_multiple'
    target_r: float = 2.0               # used when target_mode == 'r_multiple'
    hold_candles: int = 1               # HTF candles the thesis may live (1 = C3)
    max_trades_per_crt: int = 1         # one expression of each thesis
    min_rr: float = 0.5                 # skip setups whose geometry is hopeless
    atr_len: int = 14                   # LTF ATR, for buffers and sizing

    # -- session (UTC minutes) ----------------------------------------------
    session_start_min: int = 7 * 60     # London open
    session_end_min: int = 20 * 60      # NY afternoon

    @property
    def htf_delta(self) -> pd.Timedelta:
        return pd.Timedelta(self.htf)


# --------------------------------------------------------------------------- #
#  1. Data layer
# --------------------------------------------------------------------------- #

def load_or_generate(csv: str | None, days: int, seed: int,
                     cfg: Config) -> Tuple[pd.DataFrame, str]:
    """
    Prefer real M1 data; fall back to the (CRT-agnostic) synthetic generator.

    A real CSV needs a parseable timestamp in the first column and
    open/high/low/close[/volume] columns.
    """
    if csv and os.path.exists(csv):
        df = pd.read_csv(csv, index_col=0, parse_dates=True)
        df.columns = [c.strip().lower() for c in df.columns]
        need = ["open", "high", "low", "close"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"{csv} is missing column(s): {missing}")
        if "volume" not in df.columns:
            df["volume"] = 1.0
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df = df.sort_index()
        return df[need + ["volume"]], f"REAL ({os.path.basename(csv)})"

    m1 = generate_synthetic_m1(days=days, seed=seed, cfg=cfg)
    return m1, "SYNTHETIC (no CRT structure engineered in)"


# --------------------------------------------------------------------------- #
#  2. CRT detection (HTF)
# --------------------------------------------------------------------------- #

def detect_crt(htf: pd.DataFrame, ccfg: CrtConfig) -> pd.DataFrame:
    """
    Flag Candle Range Theory setups on the HTF.

    Row `i` describes the setup in which bar `i` is C2 and bar `i-1` is C1.
    The row is stamped at bar `i`'s bin-START; `avail` carries the instant the
    setup becomes actionable (C2's close == C3's open) and `c3_end` the instant
    the thesis expires. Nothing here reads bar `i+1`.
    """
    h = htf.copy()
    rng_atr = atr_wilder(h, 14)

    c1_high, c1_low = h["high"].shift(1), h["low"].shift(1)
    c1_range = c1_high - c1_low
    c2_high, c2_low, c2_close = h["high"], h["low"], h["close"]

    sweep_dn = c1_low - c2_low                       # how far C2 pierced the low
    sweep_up = c2_high - c1_high

    valid_range = c1_range >= ccfg.min_range_atr * rng_atr
    lo, hi = ccfg.min_sweep_atr * rng_atr, ccfg.max_sweep_atr * rng_atr

    bull = (sweep_dn >= lo) & (sweep_dn <= hi) & valid_range
    bear = (sweep_up >= lo) & (sweep_up <= hi) & valid_range

    if ccfg.require_close_inside:
        bull &= (c2_close > c1_low) & (c2_close <= c1_high)
        bear &= (c2_close < c1_high) & (c2_close >= c1_low)
    if ccfg.require_close_half:
        mid = c1_low + 0.5 * c1_range
        bull &= c2_close >= mid
        bear &= c2_close <= mid

    both = bull & bear                                # swept both sides: no read
    bull &= ~both
    bear &= ~both

    out = pd.DataFrame(
        {
            "crt_bull": bull.fillna(False),
            "crt_bear": bear.fillna(False),
            "c1_high": c1_high,
            "c1_low": c1_low,
            "c2_high": c2_high,
            "c2_low": c2_low,
            "htf_atr": rng_atr,
        },
        index=h.index,
    )
    out["avail"] = out.index + ccfg.htf_delta          # == C3 open
    # thesis expiry: C3 close by default, extendable to C4+ via hold_candles
    out["c3_end"] = out.index + (1 + ccfg.hold_candles) * ccfg.htf_delta
    return out


# --------------------------------------------------------------------------- #
#  3. TBS trigger (LTF) + feature assembly
# --------------------------------------------------------------------------- #

def build_features(m1: pd.DataFrame, ccfg: CrtConfig) -> pd.DataFrame:
    """
    Assemble the LTF decision frame: CRT context joined leak-safely onto the
    LTF clock, plus the TBS sweep/reclaim triggers.
    """
    ltf = resample_ohlc(m1, ccfg.ltf)
    htf = resample_ohlc(m1, ccfg.htf)

    # --- CRT context, visible only from C2's close onwards -------------------
    crt = detect_crt(htf, ccfg)
    ctx = crt.set_index("avail")                       # stamp at completion time
    ctx = ctx[~ctx.index.duplicated(keep="last")].sort_index()
    mapped = ctx.reindex(ltf.index, method="ffill")

    f = ltf.copy()
    for col in ("crt_bull", "crt_bear", "c1_high", "c1_low",
                "c2_high", "c2_low", "c3_end", "htf_atr"):
        f[col] = mapped[col]            # index-aligned; preserves tz on c3_end
    f["crt_bull"] = f["crt_bull"].fillna(False).astype(bool)
    f["crt_bear"] = f["crt_bear"].fillna(False).astype(bool)

    # the thesis is live only inside the C3 window it was raised for
    live = pd.Series(f.index < pd.DatetimeIndex(f["c3_end"]), index=f.index)
    f["crt_bull"] &= live
    f["crt_bear"] &= live

    # --- TBS: bar A extreme -> bar B sweep -> bar C reclaim ------------------
    n = ccfg.tbs_lookback
    prior_low = f["low"].rolling(n).min().shift(1)     # bar A, excludes B and C
    prior_high = f["high"].rolling(n).max().shift(1)

    swept_dn = f["low"].shift(1) < prior_low.shift(1)  # bar B pierced it
    swept_up = f["high"].shift(1) > prior_high.shift(1)
    reclaim_up = f["close"] > prior_low.shift(1)       # bar C closed back inside
    reclaim_dn = f["close"] < prior_high.shift(1)

    tbs_long = swept_dn & reclaim_up
    tbs_short = swept_up & reclaim_dn
    if ccfg.require_body_close:
        tbs_long &= f["close"] > f["open"]
        tbs_short &= f["close"] < f["open"]

    f["tbs_long"] = tbs_long.fillna(False)
    f["tbs_short"] = tbs_short.fillna(False)
    # the swept extreme = the low/high of the two-bar sweep leg (bars B and C)
    f["sweep_low"] = np.minimum(f["low"], f["low"].shift(1))
    f["sweep_high"] = np.maximum(f["high"], f["high"].shift(1))

    f["atr"] = atr_wilder(ltf, ccfg.atr_len)

    mod = f.index.hour * 60 + f.index.minute
    f["in_session"] = ((mod >= ccfg.session_start_min)
                       & (mod < ccfg.session_end_min))

    f["long_signal"] = f["crt_bull"] & f["tbs_long"] & f["in_session"]
    f["short_signal"] = f["crt_bear"] & f["tbs_short"] & f["in_session"]
    return f


# --------------------------------------------------------------------------- #
#  4. Event-driven execution
# --------------------------------------------------------------------------- #

EXIT_STOP, EXIT_TARGET, EXIT_C3, EXIT_END = "STOP", "TARGET", "C3_EXPIRY", "DATA_END"


def run_backtest(f: pd.DataFrame, cfg: Config, ccfg: CrtConfig) -> pd.DataFrame:
    """
    Bar-by-bar on the LTF. Pessimistic intrabar ordering: when a bar spans both
    the stop and the target, the STOP is booked -- we cannot see the path.
    """
    ts = f.index                                   # for stamping the blotter
    op, hi = f["open"].to_numpy(float), f["high"].to_numpy(float)
    lo, cl = f["low"].to_numpy(float), f["close"].to_numpy(float)
    atr = f["atr"].to_numpy(float)
    swl, swh = f["sweep_low"].to_numpy(float), f["sweep_high"].to_numpy(float)
    c1h, c1l = f["c1_high"].to_numpy(float), f["c1_low"].to_numpy(float)
    lsig, ssig = f["long_signal"].to_numpy(bool), f["short_signal"].to_numpy(bool)
    # integer nanoseconds sidestep every tz/dtype trap in the hot loop
    ts_ns = f.index.asi8
    c3_ns = pd.DatetimeIndex(f["c3_end"]).asi8     # NaT -> INT64_MIN
    n = len(f)

    dpp, cost = cfg.dollars_per_point, cfg.cost_per_trade
    trades: List[Dict] = []

    side = 0
    entry_px = stop_px = target_px = 0.0
    entry_i = 0
    expiry = None
    crt_key = None
    used: Dict = {}
    mfe = mae = 0.0

    def book(i: int, px: float, reason: str) -> None:
        nonlocal side
        gross = (px - entry_px) * side * dpp
        risk = abs(entry_px - stop_px) * dpp
        trades.append({
            "entry_time": ts[entry_i], "exit_time": ts[i],
            "side": "LONG" if side > 0 else "SHORT",
            "entry_px": entry_px, "exit_px": px,
            "stop_px": stop_px, "target_px": target_px,
            "bars_held": i - entry_i + 1,
            "planned_rr": abs(target_px - entry_px) / max(abs(entry_px - stop_px), 1e-9),
            "exit_reason": reason,
            "risk_usd": risk,
            "gross_pnl": gross, "cost": cost, "net_pnl": gross - cost,
            "gross_r": gross / risk if risk > 0 else np.nan,
            "net_r": (gross - cost) / risk if risk > 0 else np.nan,
            "mfe_r": mfe * dpp / risk if risk > 0 else np.nan,
            "mae_r": mae * dpp / risk if risk > 0 else np.nan,
        })
        side = 0

    for i in range(1, n):
        if side != 0:
            exited = False
            # 1. gap beyond the stop -> fill at the open
            if (side > 0 and op[i] <= stop_px) or (side < 0 and op[i] >= stop_px):
                book(i, op[i], EXIT_STOP)
                exited = True
            # 2. stop before target (pessimistic: path within the bar is unknown)
            if not exited and ((side > 0 and lo[i] <= stop_px)
                               or (side < 0 and hi[i] >= stop_px)):
                book(i, stop_px, EXIT_STOP)
                exited = True
            # 3. target
            if not exited and ((side > 0 and hi[i] >= target_px)
                               or (side < 0 and lo[i] <= target_px)):
                book(i, target_px, EXIT_TARGET)
                exited = True
            # 4. the CRT thesis expires with C3
            if not exited and expiry is not None and ts_ns[i] >= expiry:
                book(i, cl[i], EXIT_C3)
                exited = True
            if not exited:
                fav = (hi[i] - entry_px) if side > 0 else (entry_px - lo[i])
                adv = (entry_px - lo[i]) if side > 0 else (hi[i] - entry_px)
                mfe, mae = max(mfe, fav), max(mae, adv)
            continue

        want = 1 if lsig[i - 1] else (-1 if ssig[i - 1] else 0)
        if want == 0 or not np.isfinite(atr[i - 1]) or atr[i - 1] <= 0:
            continue

        # one expression per CRT thesis
        key = (int(c3_ns[i - 1]), want)
        if used.get(key, 0) >= ccfg.max_trades_per_crt:
            continue
        if not np.isfinite(c1h[i - 1]) or not np.isfinite(c1l[i - 1]):
            continue

        px = op[i]
        buf = ccfg.stop_buffer_atr * atr[i - 1]
        if want > 0:
            stop = swl[i - 1] - buf
            tgt = (c1h[i - 1] if ccfg.target_mode == "c1_opposite"
                   else px + ccfg.target_r * (px - stop))
        else:
            stop = swh[i - 1] + buf
            tgt = (c1l[i - 1] if ccfg.target_mode == "c1_opposite"
                   else px - ccfg.target_r * (stop - px))

        risk_pts = abs(px - stop)
        reward_pts = (tgt - px) * want
        if risk_pts <= 0 or reward_pts <= 0:
            continue                                   # target already breached
        if reward_pts / risk_pts < ccfg.min_rr:
            continue

        side, entry_i, entry_px = want, i, px
        stop_px, target_px = stop, tgt
        expiry = int(c3_ns[i - 1])
        used[key] = used.get(key, 0) + 1
        mfe = mae = 0.0

        # the entry bar is live risk
        if (side > 0 and lo[i] <= stop_px) or (side < 0 and hi[i] >= stop_px):
            book(i, stop_px, EXIT_STOP)
        elif (side > 0 and hi[i] >= target_px) or (side < 0 and lo[i] <= target_px):
            book(i, target_px, EXIT_TARGET)

    if side != 0:
        book(n - 1, cl[n - 1], EXIT_END)

    cols = ["entry_time", "exit_time", "side", "entry_px", "exit_px", "stop_px",
            "target_px", "bars_held", "planned_rr", "exit_reason", "risk_usd",
            "gross_pnl", "cost", "net_pnl", "gross_r", "net_r", "mfe_r", "mae_r"]
    return pd.DataFrame(trades, columns=cols)


# --------------------------------------------------------------------------- #
#  5. Null models
# --------------------------------------------------------------------------- #

def null_random_entry(f: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Same number of longs/shorts, placed at random in-session bars."""
    rng = np.random.default_rng(seed)
    out = f.copy()
    pool = np.flatnonzero(f["in_session"].to_numpy() & f["crt_bull"].to_numpy()
                          | f["in_session"].to_numpy() & f["crt_bear"].to_numpy())
    if pool.size == 0:
        pool = np.flatnonzero(f["in_session"].to_numpy())
    for col in ("long_signal", "short_signal"):
        k = int(f[col].sum())
        new = np.zeros(len(f), dtype=bool)
        if k and pool.size:
            new[rng.choice(pool, size=min(k, pool.size), replace=False)] = True
        out[col] = new
    return out


def null_rotated_crt(f: pd.DataFrame, shift_bars: int) -> pd.DataFrame:
    """
    Rotate the CRT context relative to price.

    Pattern frequency, C3 window length and TBS triggers are all preserved --
    only the ALIGNMENT between the HTF thesis and the actual tape is destroyed.
    This is the sharpest control: it isolates whether CRT's directional read
    carries information, as opposed to the trade geometry doing the work.
    """
    out = f.copy()
    for col in ("crt_bull", "crt_bear", "c1_high", "c1_low"):
        out[col] = np.roll(f[col].to_numpy(), shift_bars)
    out["long_signal"] = out["crt_bull"] & out["tbs_long"] & out["in_session"]
    out["short_signal"] = out["crt_bear"] & out["tbs_short"] & out["in_session"]
    return out


# --------------------------------------------------------------------------- #
#  6. Statistics
# --------------------------------------------------------------------------- #

def bootstrap_ci(x: np.ndarray, n_boot: int, seed: int,
                 alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap CI for the mean (i.i.d. trade resampling)."""
    if x.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), \
           float(np.percentile(means, 100 * (1 - alpha / 2)))


def edge_stats(trades: pd.DataFrame, n_boot: int, seed: int) -> Dict:
    """The block that decides whether anything here is real."""
    if trades.empty:
        return {"n": 0}
    r = trades["net_r"].dropna().to_numpy(float)
    if r.size < 2:
        return {"n": int(r.size)}
    sd = r.std(ddof=1)
    t = r.mean() / (sd / np.sqrt(r.size)) if sd > 0 else np.nan
    lo, hi = bootstrap_ci(r, n_boot, seed)
    need = int(np.ceil((2.0 * sd / r.mean()) ** 2)) if r.mean() > 0 else None
    return {
        "n": int(r.size), "mean_r": float(r.mean()), "sd_r": float(sd),
        "t": float(t), "ci_lo": lo, "ci_hi": hi, "need_n": need,
        "mean_gross_r": float(trades["gross_r"].mean()),
    }


def _pf(x: np.ndarray) -> float:
    g, l = x[x > 0].sum(), -x[x < 0].sum()
    return float(g / l) if l > 0 else (float("inf") if g > 0 else float("nan"))


def summarise(trades: pd.DataFrame, cfg: Config) -> Dict:
    if trades.empty:
        return {"trades": 0}
    net = trades["net_pnl"].to_numpy(float)
    gross = trades["gross_pnl"].to_numpy(float)
    eq = cfg.initial_equity + np.concatenate(([0.0], np.cumsum(net)))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak)
    j = int(np.argmin(dd))
    return {
        "trades": len(trades),
        "longs": int((trades["side"] == "LONG").sum()),
        "shorts": int((trades["side"] == "SHORT").sum()),
        "win_rate": float((net > 0).mean() * 100),
        "pf_gross": _pf(gross), "pf_net": _pf(net),
        "gross_pnl": float(gross.sum()), "net_pnl": float(net.sum()),
        "friction": float(trades["cost"].sum()),
        "max_dd_pct": float(dd[j] / peak[j] * 100),
        "avg_hold": float(trades["bars_held"].mean()),
        "planned_rr": float(trades["planned_rr"].median()),
        "mean_net_r": float(trades["net_r"].mean()),
        "exit_mix": trades["exit_reason"].value_counts().to_dict(),
    }


# --------------------------------------------------------------------------- #
#  7. Parameter sweep with a multiple-testing correction
# --------------------------------------------------------------------------- #

from dataclasses import replace as _replace  # noqa: E402


def build_grid(base: CrtConfig) -> List[Tuple[str, CrtConfig]]:
    """A deliberately modest grid over the knobs a discretionary trader argues about."""
    grid: List[Tuple[str, CrtConfig]] = []
    for htf in ("1h", "4h"):
        for target in ("c1_opposite", "r_multiple"):
            for look in (2, 3, 5):
                for hold in (1, 2):
                    grid.append((
                        f"{htf}/{target[:4]}/tbs{look}/hold{hold}",
                        _replace(base, htf=htf, target_mode=target,
                                 tbs_lookback=look, hold_candles=hold),
                    ))
    return grid


def run_grid(m1: pd.DataFrame, cfg: Config, base: CrtConfig,
             seed: int) -> pd.DataFrame:
    rows = []
    for label, c in build_grid(base):
        f = build_features(m1, c)
        tr = run_backtest(f, cfg, c)
        if tr.empty or tr["net_r"].notna().sum() < 2:
            rows.append({"config": label, "n": len(tr)})
            continue
        gr, nr = tr["gross_r"].dropna(), tr["net_r"].dropna()
        rows.append({
            "config": label, "n": len(tr),
            "gross_r": gr.mean(),
            "t_gross": gr.mean() / (gr.std(ddof=1) / np.sqrt(len(gr))),
            "net_r": nr.mean(),
            "t_net": nr.mean() / (nr.std(ddof=1) / np.sqrt(len(nr))),
            "pf_net": _pf(tr["net_pnl"].to_numpy(float)),
            "win": (tr["net_pnl"] > 0).mean() * 100,
            "hit_target": (tr["exit_reason"] == EXIT_TARGET).mean() * 100,
        })
    return pd.DataFrame(rows).sort_values("t_net", ascending=False,
                                          na_position="last")


def expected_max_t(k: int, n_sim: int = 20000, seed: int = 0) -> float:
    """
    Expected largest t-stat from k INDEPENDENT null tests.

    The honest benchmark for a grid search: if the best config's t does not
    clear this, the grid found noise, not signal. Real grids are correlated,
    so this is conservative (the true threshold is somewhat lower) -- but the
    direction of the bias is the safe one.
    """
    rng = np.random.default_rng(seed)
    return float(np.mean(rng.standard_normal((n_sim, k)).max(axis=1)))


def render_grid(res: pd.DataFrame, top: int = 10) -> str:
    ok = res.dropna(subset=["t_net"])
    k = len(ok)
    thresh = expected_max_t(k) if k else float("nan")
    rows = [[r["config"], int(r["n"]), f"{r['gross_r']:+.3f}", f"{r['t_gross']:+.2f}",
             f"{r['net_r']:+.3f}", f"{r['t_net']:+.2f}", f"{r['pf_net']:.3f}",
             f"{r['win']:.1f}%", f"{r['hit_target']:.1f}%"]
            for _, r in ok.head(top).iterrows()]
    body = tabulate(rows, headers=["CONFIG", "N", "gross R", "t(gr)", "net R",
                                   "t(net)", "PF net", "WIN", "TGT HIT"],
                    tablefmt="grid")
    best = ok.iloc[0] if k else None
    verdict = [
        ["Configs tested", k],
        ["Best naive t(net)", f"{best['t_net']:+.2f}" if best is not None else "n/a"],
        ["E[max |t|] under the null", f"{thresh:.2f}"],
        ["Best clears the null bar?",
         ("YES" if best is not None and best["t_net"] > thresh else "NO")],
        ["Median net R across grid", f"{ok['net_r'].median():+.3f}" if k else "n/a"],
        ["Configs with net R > 0", f"{int((ok['net_r'] > 0).sum())} / {k}"],
        ["Median gross R across grid", f"{ok['gross_r'].median():+.3f}" if k else "n/a"],
    ]
    return ("\n  PARAMETER SWEEP -- best-of-grid vs the selection-bias bar\n\n"
            + body + "\n\n" + tabulate(verdict, headers=["GRID VERDICT", ""],
                                       tablefmt="grid") + "\n")


# --------------------------------------------------------------------------- #
#  8. Reporting
# --------------------------------------------------------------------------- #

def _f(x, spec="{:.3f}"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return spec.format(x)


def render(live: pd.DataFrame, nulls: Dict[str, pd.DataFrame], f: pd.DataFrame,
           cfg: Config, ccfg: CrtConfig, stats: Dict, null_stats: Dict,
           source: str) -> str:
    out: List[str] = []
    rule = "=" * 84
    out.append(rule)
    out.append("  CRT + TBS  ::  CANDLE RANGE THEORY / THREE BAR SETUP  ::  R&D REPORT")
    out.append(rule)

    spec = [
        ["Data source", source],
        ["Timeframes", f"CRT on {ccfg.htf}  ->  TBS / execution on {ccfg.ltf}"],
        ["LTF bars", f"{len(f):,}"],
        ["Session", f"{ccfg.session_start_min // 60:02d}:00-"
                    f"{ccfg.session_end_min // 60:02d}:00 UTC"],
        ["CRT rule", "C2 sweeps a C1 extreme and closes back inside C1"],
        ["CRT sweep band", f"{ccfg.min_sweep_atr}-{ccfg.max_sweep_atr} x HTF ATR"],
        ["TBS rule", f"sweep of prior {ccfg.tbs_lookback}-bar extreme, then reclaim"],
        ["Stop / Target", f"sweep extreme -{ccfg.stop_buffer_atr} ATR  /  "
                          f"{ccfg.target_mode}"],
        ["Expiry", "flat at C3 close"],
        ["Friction", f"${cfg.round_trip_cost_per_oz:.2f}/oz round trip = "
                     f"${cfg.cost_per_trade:,.2f} per {cfg.lots} lot"],
    ]
    out.append(tabulate(spec, headers=["CONFIGURATION", ""], tablefmt="grid"))

    # -- pattern census -------------------------------------------------------
    census = [
        ["CRT bullish theses", int((f["crt_bull"] & ~f["crt_bull"].shift(1).fillna(False)).sum())],
        ["CRT bearish theses", int((f["crt_bear"] & ~f["crt_bear"].shift(1).fillna(False)).sum())],
        ["LTF bars under a live CRT", int((f["crt_bull"] | f["crt_bear"]).sum())],
        ["TBS long triggers (all)", int(f["tbs_long"].sum())],
        ["TBS short triggers (all)", int(f["tbs_short"].sum())],
        ["Confluent long signals", int(f["long_signal"].sum())],
        ["Confluent short signals", int(f["short_signal"].sum())],
    ]
    out.append("")
    out.append(tabulate(census, headers=["PATTERN CENSUS", "COUNT"], tablefmt="grid"))

    if live.empty:
        out.append("\n  NO TRADES -- confluence never occurred.\n")
        return "\n".join(out)

    s = summarise(live, cfg)
    perf = [
        ["Total trades", f"{s['trades']:,}", f"{s['longs']}L / {s['shorts']}S"],
        ["Win rate", _f(s["win_rate"], "{:.2f} %"), f"median planned RR {s['planned_rr']:.2f}"],
        ["Profit factor (gross)", _f(s["pf_gross"]), f"${s['gross_pnl']:,.0f}"],
        ["Profit factor (net)", _f(s["pf_net"]), f"after ${s['friction']:,.0f} friction"],
        ["Net P&L", f"${s['net_pnl']:,.0f}", f"{s['net_pnl'] / cfg.initial_equity * 100:.2f} % of equity"],
        ["Max drawdown", _f(s["max_dd_pct"], "{:.2f} %"), ""],
        ["Mean net R / trade", _f(s["mean_net_r"]), "the number that matters"],
        ["Avg hold", _f(s["avg_hold"], "{:.1f} bars"), ""],
    ]
    out.append("")
    out.append(tabulate(perf, headers=["PERFORMANCE", "VALUE", "DETAIL"], tablefmt="grid"))

    # -- the decisive block ---------------------------------------------------
    sig = [
        ["Trades (n)", stats.get("n", 0)],
        ["Mean gross R", _f(stats.get("mean_gross_r"))],
        ["Mean net R", _f(stats.get("mean_r"))],
        ["Std dev of R", _f(stats.get("sd_r"))],
        ["t-statistic", _f(stats.get("t"), "{:.2f}")],
        ["Bootstrap 95% CI (mean net R)",
         f"[{_f(stats.get('ci_lo'))}, {_f(stats.get('ci_hi'))}]"],
        ["CI excludes zero?",
         "YES -- edge is measurable" if (stats.get("ci_lo") or 0) > 0
         else "NO -- indistinguishable from zero"],
        ["n needed for t=2", f"{stats['need_n']:,}" if stats.get("need_n") else "n/a (edge <= 0)"],
    ]
    out.append("")
    out.append(tabulate(sig, headers=["STATISTICAL SIGNIFICANCE", "VALUE"], tablefmt="grid"))

    # -- null comparison ------------------------------------------------------
    rows = [["LIVE  CRT + TBS", s["trades"], _f(s["pf_gross"]), _f(s["pf_net"]),
             _f(s["mean_net_r"]), _f(stats.get("t"), "{:.2f}")]]
    for name, tr in nulls.items():
        if tr.empty:
            rows.append([name, 0, "n/a", "n/a", "n/a", "n/a"])
            continue
        ns = summarise(tr, cfg)
        rows.append([name, ns["trades"], _f(ns["pf_gross"]), _f(ns["pf_net"]),
                     _f(ns["mean_net_r"]), _f(null_stats.get(name, {}).get("t"), "{:.2f}")])
    out.append("")
    out.append(tabulate(rows, headers=["MODEL", "N", "PF gross", "PF net",
                                       "mean net R", "t"], tablefmt="grid"))

    mix = []
    for reason, cnt in sorted(s["exit_mix"].items(), key=lambda kv: -kv[1]):
        sub = live[live["exit_reason"] == reason]
        mix.append([reason, cnt, f"{cnt / s['trades'] * 100:.1f} %",
                    f"${sub['net_pnl'].sum():,.0f}", _f(sub["net_r"].mean())])
    out.append("")
    out.append(tabulate(mix, headers=["EXIT", "N", "SHARE", "NET $", "mean net R"],
                        tablefmt="grid"))
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
#  9. Entry point
# --------------------------------------------------------------------------- #

def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CRT + TBS research harness")
    p.add_argument("--days", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--csv", default=None, help="real M1 OHLCV CSV (preferred)")
    p.add_argument("--htf", default="1h")
    p.add_argument("--ltf", default="5min")
    p.add_argument("--cost", type=float, default=0.35)
    p.add_argument("--boot", type=int, default=4000)
    p.add_argument("--target", default="c1_opposite",
                   choices=["c1_opposite", "r_multiple"])
    p.add_argument("--outdir", default="data")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--sweep", action="store_true",
                   help="run the parameter grid and the selection-bias check")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    a = parse_args(argv)
    cfg = Config(round_trip_cost_per_oz=a.cost)
    ccfg = CrtConfig(htf=a.htf, ltf=a.ltf, target_mode=a.target)

    m1, source = load_or_generate(a.csv, a.days, a.seed, cfg)
    print(f"[CRT+TBS] data: {source} -- {len(m1):,} M1 bars")

    f = build_features(m1, ccfg)
    print(f"[CRT+TBS] {len(f):,} {ccfg.ltf} bars | "
          f"{int(f['long_signal'].sum())} long / {int(f['short_signal'].sum())} "
          f"short confluent signals")

    live = run_backtest(f, cfg, ccfg)
    stats = edge_stats(live, a.boot, a.seed)

    nulls = {
        "NULL  random entry": run_backtest(null_random_entry(f, a.seed), cfg, ccfg),
        "NULL  rotated CRT": run_backtest(null_rotated_crt(f, 1013), cfg, ccfg),
    }
    null_stats = {k: edge_stats(v, a.boot, a.seed) for k, v in nulls.items()}

    report = render(live, nulls, f, cfg, ccfg, stats, null_stats, source)
    print()
    print(report)

    if a.sweep:
        print("[CRT+TBS] sweeping the parameter grid ...")
        res = run_grid(m1, cfg, ccfg, a.seed)
        grid_report = render_grid(res)
        print(grid_report)
        report = report + "\n" + grid_report
        if not a.no_save:
            os.makedirs(a.outdir, exist_ok=True)
            res.to_csv(os.path.join(a.outdir, "crt_tbs_grid.csv"), index=False)

    if not a.no_save:
        os.makedirs(a.outdir, exist_ok=True)
        live.to_csv(os.path.join(a.outdir, "crt_tbs_trades.csv"), index=False)
        with open(os.path.join(a.outdir, "crt_tbs_report.txt"), "w") as fh:
            fh.write(report)
        print(f"[CRT+TBS] artefacts written to ./{a.outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
