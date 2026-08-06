"""
Multi-strategy research harness with selection-bias discipline built in.

The workflow this enforces, in order:

1. **Pre-screen on cost.** Each strategy's natural holding period is measured,
   and the round-trip cost is compared against the price travel available over
   that period. A strategy whose average trade cannot clear its own spread is
   rejected before its P&L is ever discussed. This kills candidates for
   structural reasons rather than for a bad sample.

2. **Score against a null, not against zero.** Every candidate is compared to an
   ensemble of random-entry runs through the identical exit engine and costs. A
   strategy that does not beat the random ensemble's upper percentile has no
   entry edge — whatever it earned came from the trailing stop and the session
   filter, which random entries get for free.

3. **Select in-sample, report out-of-sample.** Selection happens on the training
   partition only. The holdout is scored once, at the end. An out-of-sample
   number that has been looked at during selection is an in-sample number
   wearing a disguise.

4. **Deflate the winner.** The best of ``N`` searches is inflated by a knowable
   amount. :mod:`hgs1.statistics` computes it and the winner is reported net of
   it. This is the number that decides whether anything here is real.

The harness is deliberately built so that the honest answer "nothing here beats
noise" is a first-class outcome rather than a failure mode. That result is
common at M1 on a liquid instrument, and reporting it correctly is the whole
point of the exercise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .broker import BrokerPreset, get_preset
from .config import BacktestConfig, StrategyConfig
from .engine import HGS1Backtester
from .frontier import expected_abs_move, sigma_from_atr
from .statistics import (
    SharpeMoments,
    Split,
    deflated_sharpe_ratio,
    effective_number_of_trials,
    expected_max_sharpe,
    holdout_split,
    probabilistic_sharpe_ratio,
    selection_bias_report,
)
from .strategies import Strategy, default_library, random_entry_ensemble


# --------------------------------------------------------------------------- #
# Per-strategy result
# --------------------------------------------------------------------------- #
@dataclass
class StrategyResult:
    """Everything the harness records about one strategy on one partition."""

    name: str
    family: str
    partition: str
    trades: int
    win_rate_pct: float
    profit_factor_net: float
    net_pnl: float
    gross_pnl: float
    friction: float
    max_drawdown_pct: float
    avg_bars_held: float
    per_trade_sharpe: float
    expectancy_usd: float
    churn_rate_pct: float
    trade_returns: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    def to_row(self) -> Dict[str, object]:
        return {
            "strategy": self.name,
            "family": self.family,
            "partition": self.partition,
            "trades": self.trades,
            "win_%": round(self.win_rate_pct, 1),
            "pf_net": round(self.profit_factor_net, 3),
            "net_pnl": round(self.net_pnl, 0),
            "friction": round(self.friction, 0),
            "max_dd_%": round(self.max_drawdown_pct, 2),
            "bars": round(self.avg_bars_held, 1),
            "sharpe_tr": round(self.per_trade_sharpe, 4),
            "exp_usd": round(self.expectancy_usd, 2),
        }


# --------------------------------------------------------------------------- #
# Cost pre-screen
# --------------------------------------------------------------------------- #
@dataclass
class ScreenVerdict:
    """Structural viability of a strategy at its own holding period."""

    name: str
    avg_bars_held: float
    expected_travel: float      # $/oz available over the holding period
    cost: float                 # $/oz round trip
    cost_ratio_pct: float
    passes: bool
    note: str


def cost_prescreen(
    results: Sequence[StrategyResult], atr_m1: float, cost_per_round_trip: float
) -> List[ScreenVerdict]:
    """Reject strategies whose average trade cannot clear its own round trip.

    Uses the diffusion bound from :mod:`hgs1.frontier`: over ``n`` bars the
    expected absolute move is ``0.798 * sigma * sqrt(n)``. A strategy needs to
    capture a meaningful *fraction* of that, so a cost consuming more than half
    the available travel is flagged: no entry timing recovers from it.
    """
    sigma_1m = sigma_from_atr(atr_m1)
    verdicts: List[ScreenVerdict] = []
    for r in results:
        if r.trades == 0 or not np.isfinite(r.avg_bars_held):
            verdicts.append(
                ScreenVerdict(r.name, float("nan"), float("nan"), cost_per_round_trip,
                              float("nan"), False, "no trades")
            )
            continue
        travel = expected_abs_move(sigma_1m, r.avg_bars_held * 60.0)
        ratio = 100.0 * cost_per_round_trip / travel if travel > 0 else float("inf")
        passes = ratio < 50.0
        verdicts.append(
            ScreenVerdict(
                name=r.name,
                avg_bars_held=r.avg_bars_held,
                expected_travel=travel,
                cost=cost_per_round_trip,
                cost_ratio_pct=ratio,
                passes=passes,
                note="ok" if passes else "cost eats >50% of available travel",
            )
        )
    return verdicts


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
class ResearchHarness:
    """Runs a strategy library under a fixed exit engine and cost model."""

    def __init__(
        self,
        config: Optional[BacktestConfig] = None,
        broker: Optional[BrokerPreset] = None,
    ) -> None:
        self.broker = broker or get_preset("exness-zero")
        base = config or BacktestConfig()
        self.config = BacktestConfig(strategy=base.strategy, costs=self.broker.cost_model())

    # ---- single run ---------------------------------------------------- #
    def run_one(
        self, m1: pd.DataFrame, strategy: Strategy, partition: str = "full"
    ) -> StrategyResult:
        result = HGS1Backtester(self.config, signal_strategy=strategy).run(m1)
        m = result.metrics()
        trades = result.trades_frame
        returns = (
            trades["net_pnl"].to_numpy(dtype="float64") if len(trades) else np.array([])
        )
        return StrategyResult(
            name=strategy.name,
            family=strategy.family,
            partition=partition,
            trades=m["total_trades"],
            win_rate_pct=m["win_rate_pct"],
            profit_factor_net=m["profit_factor_net"],
            net_pnl=m["net_pnl"],
            gross_pnl=m["gross_pnl"],
            friction=m["total_friction"],
            max_drawdown_pct=m["max_drawdown_pct"],
            avg_bars_held=m["avg_bars_held"],
            per_trade_sharpe=m["per_trade_sharpe"],
            expectancy_usd=m["expectancy_usd"],
            churn_rate_pct=m["churn_rate_pct"],
            trade_returns=returns,
        )

    # ---- library ------------------------------------------------------- #
    def run_library(
        self,
        m1: pd.DataFrame,
        library: Optional[Sequence[Strategy]] = None,
        partition: str = "full",
    ) -> List[StrategyResult]:
        library = library if library is not None else default_library()
        return [self.run_one(m1, s, partition) for s in library]

    # ---- null distribution --------------------------------------------- #
    def random_control(
        self, m1: pd.DataFrame, n_seeds: int = 40, signal_rate: float = 0.01
    ) -> Dict[str, float]:
        """Distribution of outcomes from random entries through the same engine.

        Returns percentiles of net P&L and per-trade Sharpe. The 95th percentile
        of this distribution is the honest bar for any candidate: beating the
        *median* random run is a coin flip, not an edge.
        """
        pnls, sharpes, trade_counts = [], [], []
        for control in random_entry_ensemble(n_seeds, signal_rate):
            r = self.run_one(m1, control, "control")
            pnls.append(r.net_pnl)
            trade_counts.append(r.trades)
            if np.isfinite(r.per_trade_sharpe):
                sharpes.append(r.per_trade_sharpe)

        pnl_arr = np.asarray(pnls, dtype="float64")
        sh_arr = np.asarray(sharpes, dtype="float64") if sharpes else np.array([0.0])
        return {
            "n_seeds": float(n_seeds),
            "avg_trades": float(np.mean(trade_counts)) if trade_counts else 0.0,
            "pnl_mean": float(pnl_arr.mean()),
            "pnl_p05": float(np.percentile(pnl_arr, 5)),
            "pnl_p50": float(np.percentile(pnl_arr, 50)),
            "pnl_p95": float(np.percentile(pnl_arr, 95)),
            "pnl_max": float(pnl_arr.max()),
            "sharpe_p50": float(np.percentile(sh_arr, 50)),
            "sharpe_p95": float(np.percentile(sh_arr, 95)),
        }

    # ---- full protocol -------------------------------------------------- #
    def run_protocol(
        self,
        m1: pd.DataFrame,
        library: Optional[Sequence[Strategy]] = None,
        train_fraction: float = 0.6,
        embargo_bars: int = 1_500,
        n_control_seeds: int = 40,
        atr_for_screen: float = 0.80,
    ) -> "ResearchReport":
        """Full discipline: split, select in-sample, confirm out-of-sample, deflate.

        ``embargo_bars`` drops bars between the partitions. The M5 EMA200 spans
        1,000 M1 bars, so without an embargo the first out-of-sample trades are
        conditioned on indicator state built inside the training window.
        """
        library = list(library if library is not None else default_library())
        split = holdout_split(len(m1), train_fraction)

        train = m1.iloc[split.train_start:split.train_end]
        test = m1.iloc[min(split.test_start + embargo_bars, len(m1)):split.test_end]

        in_sample = self.run_library(train, library, "in_sample")
        out_sample = self.run_library(test, library, "out_of_sample")
        control = self.random_control(train, n_control_seeds)
        screen = cost_prescreen(in_sample, atr_for_screen, self.broker.round_trip_cost_per_oz)

        return ResearchReport(
            broker=self.broker,
            split=split,
            embargo_bars=embargo_bars,
            in_sample=in_sample,
            out_of_sample=out_sample,
            control=control,
            screen=screen,
            library_size=len(library),
            train_bars=len(train),
            test_bars=len(test),
        )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass
class ResearchReport:
    """Aggregated output of a full research protocol run."""

    broker: BrokerPreset
    split: Split
    embargo_bars: int
    in_sample: List[StrategyResult]
    out_of_sample: List[StrategyResult]
    control: Dict[str, float]
    screen: List[ScreenVerdict]
    library_size: int
    train_bars: int
    test_bars: int

    # ---- frames -------------------------------------------------------- #
    def in_sample_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_row() for r in self.in_sample])

    def out_of_sample_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_row() for r in self.out_of_sample])

    def screen_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "strategy": v.name,
                    "avg_bars": round(v.avg_bars_held, 1) if np.isfinite(v.avg_bars_held) else None,
                    "travel_$/oz": round(v.expected_travel, 3) if np.isfinite(v.expected_travel) else None,
                    "cost_$/oz": round(v.cost, 3),
                    "cost/travel_%": round(v.cost_ratio_pct, 0) if np.isfinite(v.cost_ratio_pct) else None,
                    "passes": v.passes,
                    "note": v.note,
                }
                for v in self.screen
            ]
        )

    # ---- selection ----------------------------------------------------- #
    def winner_in_sample(self, exclude_controls: bool = True) -> Optional[StrategyResult]:
        """Best in-sample candidate by per-trade Sharpe, among screened survivors."""
        passing = {v.name for v in self.screen if v.passes}
        pool = [
            r for r in self.in_sample
            if r.name in passing
            and r.trades >= 30
            and np.isfinite(r.per_trade_sharpe)
            and not (exclude_controls and r.family == "control")
        ]
        return max(pool, key=lambda r: r.per_trade_sharpe) if pool else None

    def out_of_sample_for(self, name: str) -> Optional[StrategyResult]:
        return next((r for r in self.out_of_sample if r.name == name), None)

    def beats_control(self, result: StrategyResult) -> bool:
        """Did this strategy clear the 95th percentile of the random ensemble?"""
        return result.net_pnl > self.control["pnl_p95"]

    # ---- rendering ------------------------------------------------------ #
    def render(self) -> str:
        lines: List[str] = []
        out = lines.append

        out("=" * 78)
        out("  XAUUSD M1 MULTI-STRATEGY RESEARCH PROTOCOL")
        out("=" * 78)
        out("")
        out(f"  Broker cost model     {self.broker.name} "
            f"(${self.broker.round_trip_cost_per_oz:.3f}/oz round trip)")
        out(f"  Strategies evaluated  {self.library_size}")
        out(f"  Train / test bars     {self.train_bars:,} / {self.test_bars:,}"
            f"   (embargo {self.embargo_bars:,} bars)")
        out("")

        out("-" * 78)
        out("  STEP 1 — COST PRE-SCREEN (structural viability at own holding period)")
        out("-" * 78)
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            out(self.screen_frame().to_string(index=False))
        failed = [v.name for v in self.screen if not v.passes]
        out("")
        out(f"  Rejected on cost alone: {len(failed)} of {len(self.screen)}")
        if failed:
            out(f"    {', '.join(failed)}")
        out("")

        out("-" * 78)
        out("  STEP 2 — NULL CONTROL (random entries, identical exits and costs)")
        out("-" * 78)
        c = self.control
        out(f"  Seeds                        {int(c['n_seeds'])}")
        out(f"  Avg trades per control run   {c['avg_trades']:.0f}")
        out(f"  Random net P&L  p05 / p50    {c['pnl_p05']:>12,.0f} / {c['pnl_p50']:>12,.0f}")
        out(f"  Random net P&L  p95 / max    {c['pnl_p95']:>12,.0f} / {c['pnl_max']:>12,.0f}")
        out("")
        out("  A candidate must clear the p95 line to have demonstrated entry edge.")
        out("  Anything below it is the exit engine, not the signal.")
        out("")

        out("-" * 78)
        out("  STEP 3 — IN-SAMPLE RESULTS (selection partition)")
        out("-" * 78)
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            frame = self.in_sample_frame().sort_values("sharpe_tr", ascending=False)
            out(frame.to_string(index=False))
        out("")

        winner = self.winner_in_sample()
        if winner is None:
            out("-" * 78)
            out("  NO CANDIDATE SURVIVED THE SCREEN")
            out("-" * 78)
            out("  No strategy cleared the cost pre-screen with enough trades to")
            out("  evaluate. This is a real result, not a failure of the harness.")
            out("")
            return "\n".join(lines)

        out("-" * 78)
        out(f"  STEP 4 — OUT-OF-SAMPLE CONFIRMATION: {winner.name}")
        out("-" * 78)
        oos = self.out_of_sample_for(winner.name)
        out(f"  Selected in-sample on per-trade Sharpe {winner.per_trade_sharpe:.4f}")
        out(f"  Beats random p95 in-sample?            "
            f"{'yes' if self.beats_control(winner) else 'NO'}")
        out("")
        if oos is None or oos.trades == 0:
            out("  Out-of-sample produced no trades — cannot confirm.")
        else:
            out(f"  {'metric':<28}{'in-sample':>16}{'out-of-sample':>18}")
            for label, a, b in (
                ("trades", winner.trades, oos.trades),
                ("win rate %", winner.win_rate_pct, oos.win_rate_pct),
                ("profit factor (net)", winner.profit_factor_net, oos.profit_factor_net),
                ("net P&L", winner.net_pnl, oos.net_pnl),
                ("per-trade Sharpe", winner.per_trade_sharpe, oos.per_trade_sharpe),
                ("max drawdown %", winner.max_drawdown_pct, oos.max_drawdown_pct),
            ):
                fa = f"{a:,.3f}" if isinstance(a, float) else f"{a:,}"
                fb = f"{b:,.3f}" if isinstance(b, float) else f"{b:,}"
                out(f"  {label:<28}{fa:>16}{fb:>18}")
            decay = (
                oos.per_trade_sharpe / winner.per_trade_sharpe
                if winner.per_trade_sharpe > 0 else float("nan")
            )
            out("")
            out(f"  Out-of-sample Sharpe retention: {decay:.1%}"
                if np.isfinite(decay) else "  Out-of-sample retention: n/a")
            out("  Retention below ~50% is the signature of an in-sample fit.")
        out("")

        out("-" * 78)
        out("  STEP 5 — SELECTION-BIAS ADJUSTMENT")
        out("-" * 78)
        out(self._deflation_block(winner))
        return "\n".join(lines)

    def _deflation_block(self, winner: StrategyResult) -> str:
        sharpes = [
            r.per_trade_sharpe for r in self.in_sample
            if np.isfinite(r.per_trade_sharpe) and r.trades >= 30
        ]
        n_eff = self._effective_trials()
        moments = SharpeMoments.from_returns(winner.trade_returns)
        return selection_bias_report(
            observed_sharpes=sharpes,
            winner_moments=moments,
            n_trials=self.library_size,
            effective_trials=n_eff,
        )

    def _effective_trials(self) -> float:
        """Correlation-adjusted trial count across the evaluated strategies.

        Strategies are compared on their per-bar P&L footprint. Two candidates
        that trade the same bars in the same direction are not two independent
        tests, and counting them as such would over-deflate the winner.
        """
        usable = [r for r in self.in_sample if r.trade_returns.size >= 5]
        if len(usable) < 2:
            return float(max(self.library_size, 1))
        # Align on trade count by truncating to the shortest series; a coarse but
        # unbiased proxy for co-movement of the P&L streams.
        length = min(r.trade_returns.size for r in usable)
        matrix = np.vstack([r.trade_returns[:length] for r in usable])
        if length < 3:
            return float(len(usable))
        corr = np.corrcoef(matrix)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)
        return effective_number_of_trials(corr)
