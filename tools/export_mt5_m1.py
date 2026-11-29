#!/usr/bin/env python3
"""
Export XAUUSD M1 history from an Exness MT5 terminal into the engine's CSV schema.

Run this on the machine where your MT5 terminal is installed, then feed the CSV
to the backtester:

    python tools/export_mt5_m1.py --years 3 --out XAUUSD_M1.csv
    python run_hgs1_backtest.py --csv XAUUSD_M1.csv --research --broker exness-zero

Why broker-native data beats a third-party feed
-----------------------------------------------
These are the prices *your* account would actually have traded, from the same
server, with the same symbol specification and the same session boundaries. A
Dukascopy or generic-feed backtest is a different instrument that happens to
correlate with yours.

More importantly, MT5's M1 bars carry a ``spread`` column recording the spread
in points on each bar. That converts the cost model in ``hgs1/broker.py`` from
an assumption into a measurement — see ``--spread-report``, which prints the
observed spread distribution inside the 12:00-17:00 UTC session so the preset
can be calibrated rather than guessed.

Requirements and gotchas
------------------------
* ``pip install MetaTrader5`` — Windows only (the package wraps the terminal's
  Win32 IPC); it runs under Wine but not natively on Linux or macOS.
* The terminal must be **running and logged in** while this script executes.
* MT5 only returns bars it has downloaded. Open a XAUUSD M1 chart and scroll
  back to the earliest date you want *before* running this, or the export will
  silently be short. The script warns when the returned range falls short of
  what was requested.
* Exness symbol names vary by account type (``XAUUSD``, ``XAUUSDm``, ...);
  ``--symbol`` is auto-detected when not supplied.
* MT5 bar timestamps are in *server* time, not UTC. Exness servers generally run
  EET/EEST (UTC+2/+3, with DST). Pass ``--server-tz`` so the session filter lands
  on the real London/NY overlap — getting this wrong shifts every session-based
  result by an hour and silently invalidates the seasonal strategies.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import pandas as pd

CANDIDATE_SYMBOLS = ("XAUUSD", "XAUUSDm", "XAUUSD.", "XAUUSD_", "GOLD", "XAUUSDc")


def _fail(message: str) -> "NoReturn":  # type: ignore[valid-type]
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def resolve_symbol(mt5, requested: Optional[str]) -> str:
    """Find the gold symbol this account actually exposes."""
    if requested:
        if not mt5.symbol_select(requested, True):
            _fail(f"symbol {requested!r} could not be selected in Market Watch")
        return requested

    for name in CANDIDATE_SYMBOLS:
        info = mt5.symbol_info(name)
        if info is not None and mt5.symbol_select(name, True):
            print(f"  auto-detected symbol: {name}")
            return name

    available = [s.name for s in (mt5.symbols_get() or []) if "XAU" in s.name.upper()]
    _fail(
        "could not auto-detect a gold symbol. "
        + (f"Candidates on this account: {available}" if available else "None found.")
        + " Pass --symbol explicitly."
    )


def fetch_m1(mt5, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Pull M1 bars in chunks, since MT5 caps a single request.

    Requests are made in 60-day slices and concatenated; a single multi-year
    ``copy_rates_range`` silently truncates on most terminal builds.
    """
    frames: List[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=60), end)
        rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, cursor, chunk_end)
        if rates is not None and len(rates):
            frames.append(pd.DataFrame(rates))
            print(f"  {cursor:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}: {len(rates):,} bars")
        else:
            print(f"  {cursor:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}: no data")
        cursor = chunk_end

    if not frames:
        _fail("no bars returned — open an M1 chart and scroll back to load history")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset="time")


def to_engine_schema(raw: pd.DataFrame, server_tz: str) -> pd.DataFrame:
    """Convert MT5 rates into the engine's tz-aware UTC OHLCV schema."""
    out = raw.copy()
    # MT5 'time' is epoch seconds stamped in server local time. Localise to the
    # server zone first, then convert; treating it as UTC directly is the single
    # most common error in MT5 exports and silently shifts every session filter.
    naive = pd.to_datetime(out["time"], unit="s")
    try:
        localised = naive.dt.tz_localize(server_tz, ambiguous="NaT", nonexistent="NaT")
    except Exception as exc:  # pragma: no cover - user tz typo
        _fail(f"could not apply server timezone {server_tz!r}: {exc}")

    out["timestamp"] = localised.dt.tz_convert("UTC")
    dropped = int(out["timestamp"].isna().sum())
    if dropped:
        print(f"  dropped {dropped} bars falling in a DST discontinuity")
        out = out[out["timestamp"].notna()]

    # MT5 M1 bars carry tick_volume; real_volume is usually 0 on FX/metals CFDs.
    volume = out["tick_volume"]
    if "real_volume" in out.columns and (out["real_volume"] > 0).mean() > 0.5:
        volume = out["real_volume"]
        print("  using real_volume (exchange volume available)")
    else:
        print("  using tick_volume (real_volume unavailable, normal for CFDs)")

    frame = pd.DataFrame(
        {
            "open": out["open"].astype("float64"),
            "high": out["high"].astype("float64"),
            "low": out["low"].astype("float64"),
            "close": out["close"].astype("float64"),
            "volume": volume.astype("float64"),
        },
        index=pd.DatetimeIndex(out["timestamp"], name="timestamp"),
    ).sort_index()

    if "spread" in out.columns:
        frame["spread_points"] = out["spread"].to_numpy()
    return frame[~frame.index.duplicated(keep="first")]


def spread_report(frame: pd.DataFrame, point_value: float) -> str:
    """Observed spread distribution inside the trading session, in $/oz.

    This is what calibrates ``hgs1/broker.py``. Use the median for a central
    estimate and the p90 for a stress case — a strategy that only works at the
    median spread does not work.
    """
    if "spread_points" not in frame.columns:
        return "  (no spread column in the export — cannot calibrate costs)"

    hours = frame.index.hour
    session = frame[(hours >= 12) & (hours < 17)]
    if session.empty:
        return "  (no bars inside 12:00-17:00 UTC)"

    spread_usd = session["spread_points"] * point_value
    q = spread_usd.quantile([0.5, 0.75, 0.9, 0.99])
    return "\n".join(
        [
            f"  Session bars measured        {len(session):,}",
            f"  Spread median                ${q.loc[0.5]:.3f}/oz",
            f"  Spread p75 / p90             ${q.loc[0.75]:.3f} / ${q.loc[0.9]:.3f} /oz",
            f"  Spread p99 (news)            ${q.loc[0.99]:.3f}/oz",
            "",
            "  Put the median into BrokerPreset.spread_per_oz and re-run",
            "  --compare-brokers. Re-run with the p90 as a stress case.",
        ]
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--symbol", default=None, help="MT5 symbol (auto-detected if omitted)")
    p.add_argument("--years", type=float, default=3.0, help="years of history to pull")
    p.add_argument("--out", default="XAUUSD_M1.csv", help="output CSV path")
    p.add_argument(
        "--server-tz",
        default="Europe/Athens",
        help="MT5 server timezone (Exness servers are typically EET/EEST)",
    )
    p.add_argument("--point-value", type=float, default=0.01,
                   help="price value of one MT5 point for this symbol")
    p.add_argument("--spread-report", action="store_true",
                   help="print the observed session spread distribution")
    p.add_argument("--login", type=int, default=None)
    p.add_argument("--password", default=None)
    p.add_argument("--server", default=None)
    args = p.parse_args(argv)

    try:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]
    except ImportError:
        _fail(
            "MetaTrader5 package not installed (pip install MetaTrader5). "
            "It is Windows-only; run this on the machine hosting your terminal."
        )

    kwargs = {}
    if args.login:
        kwargs = {"login": args.login, "password": args.password, "server": args.server}
    if not mt5.initialize(**kwargs):
        _fail(f"mt5.initialize() failed: {mt5.last_error()}")

    try:
        symbol = resolve_symbol(mt5, args.symbol)
        end = datetime.now(timezone.utc).replace(tzinfo=None)
        start = end - timedelta(days=int(args.years * 365))
        print(f"Fetching {symbol} M1 from {start:%Y-%m-%d} to {end:%Y-%m-%d} ...")

        raw = fetch_m1(mt5, symbol, start, end)
        frame = to_engine_schema(raw, args.server_tz)
    finally:
        mt5.shutdown()

    frame.to_csv(args.out)
    span_days = (frame.index[-1] - frame.index[0]).days
    print(f"\nWrote {len(frame):,} bars to {args.out}")
    print(f"  {frame.index[0]}  ->  {frame.index[-1]}  ({span_days} days)")

    requested_days = int(args.years * 365)
    if span_days < requested_days * 0.8:
        print(
            f"\n  WARNING: got {span_days} days but asked for ~{requested_days}. "
            "MT5 only\n  returns bars it has cached — scroll an M1 chart back "
            "further and re-run."
        )

    if args.spread_report:
        print("\nOBSERVED SPREAD (12:00-17:00 UTC)")
        print(spread_report(frame, args.point_value))

    return 0


if __name__ == "__main__":
    sys.exit(main())
