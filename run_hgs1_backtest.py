#!/usr/bin/env python3
"""
H_GS1 backtest runner.

Runs out of the box on synthetic data:

    python run_hgs1_backtest.py

Other common invocations::

    python run_hgs1_backtest.py --selftest              # invariant checks only
    python run_hgs1_backtest.py --bars 50000 --seed 3   # bigger synthetic sample
    python run_hgs1_backtest.py --csv XAUUSD_M1.csv     # real data
    python run_hgs1_backtest.py --sweep                 # trail/time-stop grid
    python run_hgs1_backtest.py --export-dir out/       # write trades + equity

The strategy itself lives in the ``hgs1`` package; this file is only wiring.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from typing import List, Optional

import pandas as pd

from hgs1 import (
    PRESETS,
    BacktestConfig,
    CostModel,
    HGS1Backtester,
    StrategyConfig,
    bracket_report,
    comparison_table,
    frontier_report,
    generate_synthetic_m1,
    get_preset,
    load_m1_csv,
)
from hgs1.selftest import run_all


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="H_GS1 — XAUUSD M1 trend-following scalper backtest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data = p.add_argument_group("data")
    data.add_argument("--csv", default=None, help="path to real M1 OHLCV CSV")
    data.add_argument("--bars", type=int, default=10_000, help="synthetic bars to generate")
    data.add_argument("--seed", type=int, default=7, help="synthetic data seed")
    data.add_argument("--start", default="2026-01-05 00:00", help="first synthetic bar (UTC)")

    strat = p.add_argument_group("strategy overrides")
    strat.add_argument("--stop-atr-mult", type=float, default=None)
    strat.add_argument("--trail-atr-mult", type=float, default=None)
    strat.add_argument("--activation-atr-mult", type=float, default=None)
    strat.add_argument("--time-stop-bars", type=int, default=None)
    strat.add_argument("--volume-multiple", type=float, default=None)
    strat.add_argument("--donchian-lookback", type=int, default=None)
    strat.add_argument("--lots", type=float, default=None)
    strat.add_argument(
        "--risk-per-trade-pct",
        type=float,
        default=None,
        help="e.g. 0.005 for 0.5%% of equity risked to the initial stop",
    )
    strat.add_argument("--longs-only", action="store_true")
    strat.add_argument("--shorts-only", action="store_true")

    cost = p.add_argument_group("costs")
    cost.add_argument(
        "--broker",
        default=None,
        choices=sorted(PRESETS),
        help="broker cost preset; overrides --round-trip-cost",
    )
    cost.add_argument(
        "--round-trip-cost",
        type=float,
        default=0.35,
        help="all-in round-trip cost in $/oz (0.35 == 3.5 pips == $35/lot)",
    )
    cost.add_argument(
        "--compare-brokers",
        action="store_true",
        help="re-run the same signals under every broker preset",
    )

    analysis = p.add_argument_group("horizon analysis")
    analysis.add_argument(
        "--frontier",
        action="store_true",
        help="print the holding-period viability frontier and exit",
    )
    analysis.add_argument(
        "--research",
        action="store_true",
        help="run the full multi-strategy research protocol (screen, null control, "
             "in/out-of-sample split, selection-bias deflation)",
    )
    analysis.add_argument(
        "--train-fraction", type=float, default=0.6,
        help="fraction of the sample used for strategy selection",
    )
    analysis.add_argument(
        "--control-seeds", type=int, default=40,
        help="random-entry runs used to build the null distribution",
    )
    analysis.add_argument(
        "--frontier-atr",
        type=float,
        default=0.80,
        help="assumed XAUUSD M1 ATR(14) in $/oz for the frontier analysis",
    )

    out = p.add_argument_group("output")
    out.add_argument("--selftest", action="store_true", help="run invariant checks and exit")
    out.add_argument("--skip-selftest", action="store_true", help="do not run checks first")
    out.add_argument("--sweep", action="store_true", help="run a small parameter grid")
    out.add_argument("--export-dir", default=None, help="write trades.csv and equity.csv here")
    out.add_argument("--show-trades", type=int, default=10, help="rows of the blotter to print")
    return p


def build_config(args: argparse.Namespace) -> BacktestConfig:
    """Apply CLI overrides on top of the H_GS1 specification defaults."""
    overrides = {
        k: v
        for k, v in {
            "stop_atr_mult": args.stop_atr_mult,
            "trail_atr_mult": args.trail_atr_mult,
            "activation_atr_mult": args.activation_atr_mult,
            "time_stop_bars": args.time_stop_bars,
            "volume_multiple": args.volume_multiple,
            "donchian_lookback": args.donchian_lookback,
            "lots": args.lots,
            "risk_per_trade_pct": args.risk_per_trade_pct,
        }.items()
        if v is not None
    }
    if args.longs_only:
        overrides["allow_shorts"] = False
    if args.shorts_only:
        overrides["allow_longs"] = False

    costs = (
        get_preset(args.broker).cost_model()
        if args.broker
        else CostModel(round_trip_cost_per_oz=args.round_trip_cost)
    )
    return BacktestConfig(strategy=replace(StrategyConfig(), **overrides), costs=costs)


def run_broker_comparison(m1: pd.DataFrame, base: BacktestConfig) -> pd.DataFrame:
    """Run identical signals under every cost preset.

    Costs never feed back into signal generation, so the trade *set* is
    constant across rows and only the accounting changes. That makes this a
    clean read on how much of the strategy's result is cost sensitivity.
    """
    rows: List[dict] = []
    for name, preset in PRESETS.items():
        cfg = BacktestConfig(strategy=base.strategy, costs=preset.cost_model())
        m = HGS1Backtester(cfg).run(m1).metrics()
        rows.append(
            {
                "preset": name,
                "cost_$/oz": round(preset.round_trip_cost_per_oz, 3),
                "cost_$/lot": round(preset.round_trip_cost_per_lot, 2),
                "trades": m["total_trades"],
                "win_rate_%": round(m["win_rate_pct"], 1),
                "pf_net": round(m["profit_factor_net"], 3),
                "net_pnl": round(m["net_pnl"], 0),
                "friction": round(m["total_friction"], 0),
                "max_dd_%": round(m["max_drawdown_pct"], 2),
                "churn_%": round(m["churn_rate_pct"], 1),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.csv:
        print(f"Loading M1 data from {args.csv} ...")
        m1 = load_m1_csv(args.csv)
        print(f"  {len(m1):,} bars  {m1.index[0]} -> {m1.index[-1]}")
        return m1

    print(f"Generating {args.bars:,} bars of synthetic XAUUSD M1 data (seed={args.seed}) ...")
    m1 = generate_synthetic_m1(n_bars=args.bars, seed=args.seed, start=args.start)
    print(f"  {len(m1):,} bars  {m1.index[0]} -> {m1.index[-1]}")
    print(
        f"  price range ${m1['low'].min():,.2f} - ${m1['high'].max():,.2f}, "
        f"mean 1-min range ${(m1['high'] - m1['low']).mean():.3f}"
    )
    return m1


# --------------------------------------------------------------------------- #
# Parameter sweep
# --------------------------------------------------------------------------- #
def run_sweep(m1: pd.DataFrame, base: BacktestConfig) -> pd.DataFrame:
    """Grid over the two parameters that most directly drive churn.

    The trail multiple sets how much open profit the engine is willing to give
    back; the time stop caps how long a stalled trade can bleed friction. A
    churn rate that collapses only for wide trails is a sign the edge is really
    a volatility artefact rather than a trend signal.
    """
    rows: List[dict] = []
    for trail in (1.0, 1.5, 2.0, 2.5):
        for time_stop in (10, 15, 20, 30):
            cfg = BacktestConfig(
                strategy=replace(base.strategy, trail_atr_mult=trail, time_stop_bars=time_stop),
                costs=base.costs,
            )
            m = HGS1Backtester(cfg).run(m1).metrics()
            rows.append(
                {
                    "trail_atr_mult": trail,
                    "time_stop_bars": time_stop,
                    "trades": m["total_trades"],
                    "win_rate_%": round(m["win_rate_pct"], 1),
                    "pf_gross": round(m["profit_factor_gross"], 3),
                    "pf_net": round(m["profit_factor_net"], 3),
                    "net_pnl": round(m["net_pnl"], 0),
                    "max_dd_%": round(m["max_drawdown_pct"], 2),
                    "churn_%": round(m["churn_rate_pct"], 1),
                    "avg_bars": round(m["avg_bars_held"], 1),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.selftest:
        print("Running H_GS1 invariant checks ...\n")
        return 0 if run_all() else 1

    if args.frontier:
        preset = get_preset(args.broker) if args.broker else get_preset("exness-raw")
        print("BROKER COST PRESETS (XAUUSD, per round trip)\n")
        print(comparison_table())
        print()
        print(frontier_report(
            atr_m1=args.frontier_atr,
            cost_per_round_trip=preset.round_trip_cost_per_oz,
            broker_name=f"{preset.name} — {preset.description}",
        ))
        print(bracket_report(preset.round_trip_cost_per_oz))
        return 0

    if not args.skip_selftest:
        print("Running H_GS1 invariant checks ...\n")
        if not run_all():
            print("\nInvariant checks failed — refusing to report P&L.")
            return 1
        print()

    m1 = load_data(args)
    config = build_config(args)

    if args.research:
        from hgs1.research import ResearchHarness

        broker = get_preset(args.broker) if args.broker else get_preset("exness-zero")
        harness = ResearchHarness(config=config, broker=broker)
        report = harness.run_protocol(
            m1,
            train_fraction=args.train_fraction,
            n_control_seeds=args.control_seeds,
            atr_for_screen=args.frontier_atr,
        )
        print()
        print(report.render())
        if args.export_dir:
            os.makedirs(args.export_dir, exist_ok=True)
            report.in_sample_frame().to_csv(
                os.path.join(args.export_dir, "research_in_sample.csv"), index=False)
            report.out_of_sample_frame().to_csv(
                os.path.join(args.export_dir, "research_out_of_sample.csv"), index=False)
            print(f"\nWrote research CSVs to {args.export_dir}")
        return 0

    print("\nRunning H_GS1 backtest ...")
    result = HGS1Backtester(config).run(m1)
    print(result.report())

    trades = result.trades_frame
    if args.show_trades and len(trades):
        print(f"\nFirst {min(args.show_trades, len(trades))} trades:")
        preview = trades.head(args.show_trades)[
            [
                "trade_id", "side", "entry_time", "exit_time", "bars_held",
                "entry_price", "exit_price", "trail_activated", "exit_reason", "net_pnl",
            ]
        ]
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(preview.to_string(index=False))

    if args.compare_brokers:
        print("\nSame signals, different cost assumptions:")
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(run_broker_comparison(m1, config).to_string(index=False))

    if args.sweep:
        print("\nParameter sweep (trail width x time stop):")
        sweep = run_sweep(m1, config)
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(sweep.to_string(index=False))

    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)
        trades_path = os.path.join(args.export_dir, "trades.csv")
        equity_path = os.path.join(args.export_dir, "equity.csv")
        trades.to_csv(trades_path, index=False)
        result.equity.to_csv(equity_path)
        print(f"\nWrote {trades_path} and {equity_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
