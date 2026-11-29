"""
Performance analytics for H_GS1.

Definitions used here (stated explicitly, because half the disagreements about
backtest results are really disagreements about definitions):

* **Win rate** is computed on *net* P&L. A trade that made $20 gross and paid
  $35 of friction is a loser.
* **Profit factor** is ``sum(wins) / |sum(losses)|``. It is reported twice:
  gross (pre-friction) and net. The gap between the two is the honest measure
  of how much of the "edge" is really just an un-costed backtest.
* **Max drawdown** is peak-to-trough on the realised equity curve, in percent of
  the running peak.
* **Sharpe / Sortino** are computed on *daily* equity returns and annualised by
  ``sqrt(252)``. Minute-level Sharpe is not reported: serial correlation at the
  1-minute scale makes it an order-of-magnitude overstatement.
* **Churn rate** is the share of trades that armed the trailing stop and still
  closed at a net loss. Reported against both denominators, because the two
  answer different questions:
    - vs. *all* trades: how much of the book is churn?
    - vs. *activated* trades: once the trail arms, how often does it give it all
      back? This is the direct diagnostic for the ``1.5 * ATR(5)`` trail width.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from .engine import BacktestResult


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Ratio that returns ``inf`` for a positive numerator over a zero base."""
    if denominator == 0:
        return float("inf") if numerator > 0 else 0.0
    return numerator / denominator


def _max_drawdown(equity: pd.Series) -> tuple[float, float, pd.Timestamp | None]:
    """Return ``(max_dd_pct, max_dd_usd, trough_timestamp)``.

    Percentage drawdown is measured against the running peak, which is the
    convention that makes drawdowns comparable across account sizes.
    """
    if equity.empty:
        return 0.0, 0.0, None
    running_peak = equity.cummax()
    drawdown_usd = equity - running_peak
    drawdown_pct = drawdown_usd / running_peak.replace(0.0, np.nan)
    trough = drawdown_usd.idxmin()
    return (
        float(abs(drawdown_pct.min(skipna=True) or 0.0) * 100.0),
        float(abs(drawdown_usd.min())),
        trough,
    )


def _max_consecutive(flags: np.ndarray) -> int:
    """Longest run of ``True`` values in a boolean array."""
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


class PerformanceAnalytics:
    """Computes and formats the H_GS1 performance report."""

    def __init__(self, result: "BacktestResult") -> None:
        self.result = result
        self.trades = result.trades_frame
        self.equity = result.equity
        self.strategy = result.config.strategy
        self.costs = result.config.costs

    # ------------------------------------------------------------------ #
    # Metric computation
    # ------------------------------------------------------------------ #
    def compute(self) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}
        metrics.update(self._coverage_metrics())
        metrics.update(self._trade_metrics())
        metrics.update(self._pnl_metrics())
        metrics.update(self._risk_metrics())
        metrics.update(self._behaviour_metrics())
        return metrics

    # ---- Sample coverage ---------------------------------------------- #
    def _coverage_metrics(self) -> Dict[str, Any]:
        m1 = self.result.features.m1
        session_bars = int(m1["in_session"].sum()) if "in_session" in m1 else 0
        days = m1.index.normalize().nunique() if len(m1) else 0
        return {
            "bars_total": int(len(m1)),
            "bars_in_session": session_bars,
            "calendar_days": int(days),
            "sample_start": m1.index[0] if len(m1) else None,
            "sample_end": m1.index[-1] if len(m1) else None,
        }

    # ---- Trade counts and hit rate ------------------------------------ #
    def _trade_metrics(self) -> Dict[str, Any]:
        t = self.trades
        n = len(t)
        if n == 0:
            return {
                "total_trades": 0, "long_trades": 0, "short_trades": 0,
                "win_rate_pct": float("nan"), "gross_win_rate_pct": float("nan"),
                "avg_bars_held": float("nan"), "median_bars_held": float("nan"),
                "avg_holding_minutes": float("nan"),
            }

        wins = int(t["is_winner"].sum())
        gross_wins = int((t["gross_pnl"] > 0).sum())
        return {
            "total_trades": n,
            "long_trades": int((t["direction"] > 0).sum()),
            "short_trades": int((t["direction"] < 0).sum()),
            "win_rate_pct": 100.0 * wins / n,
            "gross_win_rate_pct": 100.0 * gross_wins / n,
            # Holding time is in M1 bars, which for this series equals minutes.
            "avg_bars_held": float(t["bars_held"].mean()),
            "median_bars_held": float(t["bars_held"].median()),
            "avg_holding_minutes": float(t["bars_held"].mean()),
        }

    # ---- P&L, profit factor, expectancy -------------------------------- #
    def _pnl_metrics(self) -> Dict[str, Any]:
        t = self.trades
        capital = self.strategy.initial_capital
        if len(t) == 0:
            return {
                "gross_pnl": 0.0, "net_pnl": 0.0, "total_friction": 0.0,
                "friction_as_pct_of_gross": float("nan"),
                "profit_factor_gross": float("nan"), "profit_factor_net": float("nan"),
                "expectancy_usd": float("nan"), "avg_win_usd": float("nan"),
                "avg_loss_usd": float("nan"), "payoff_ratio": float("nan"),
                "total_return_pct": 0.0, "final_equity": capital,
            }

        gross = t["gross_pnl"].to_numpy()
        net = t["net_pnl"].to_numpy()

        gross_profit = float(gross[gross > 0].sum())
        gross_loss = float(-gross[gross < 0].sum())
        net_profit = float(net[net > 0].sum())
        net_loss = float(-net[net < 0].sum())

        wins, losses = net[net > 0], net[net < 0]
        avg_win = float(wins.mean()) if wins.size else 0.0
        avg_loss = float(losses.mean()) if losses.size else 0.0
        total_friction = float(t["friction"].sum())

        return {
            "gross_pnl": float(gross.sum()),
            "net_pnl": float(net.sum()),
            "total_friction": total_friction,
            # How much of the gross edge friction eats. >100% means the strategy
            # is a cost-transfer machine.
            "friction_as_pct_of_gross": _safe_ratio(total_friction, abs(float(gross.sum()))) * 100.0,
            "profit_factor_gross": _safe_ratio(gross_profit, gross_loss),
            "profit_factor_net": _safe_ratio(net_profit, net_loss),
            "expectancy_usd": float(net.mean()),
            "avg_win_usd": avg_win,
            "avg_loss_usd": avg_loss,
            "payoff_ratio": _safe_ratio(avg_win, abs(avg_loss)),
            "total_return_pct": 100.0 * float(net.sum()) / capital,
            "final_equity": capital + float(net.sum()),
        }

    # ---- Drawdown, Sharpe, Sortino ------------------------------------- #
    def _risk_metrics(self) -> Dict[str, Any]:
        cfg = self.strategy
        dd_pct, dd_usd, dd_time = _max_drawdown(self.equity)

        daily = self._daily_returns()
        ann = math.sqrt(cfg.trading_days_per_year)
        rf_daily = cfg.risk_free_rate / cfg.trading_days_per_year

        sharpe = sortino = float("nan")
        if len(daily) >= 2:
            excess = daily - rf_daily
            sd = float(excess.std(ddof=1))
            sharpe = ann * float(excess.mean()) / sd if sd > 0 else float("nan")

            downside = np.minimum(excess.to_numpy(), 0.0)
            # Downside deviation uses the full sample in the denominator (the
            # Sortino convention), not just the count of negative days.
            dd_dev = float(np.sqrt(np.mean(downside**2)))
            sortino = ann * float(excess.mean()) / dd_dev if dd_dev > 0 else float("inf")

        net = self.trades["net_pnl"].to_numpy() if len(self.trades) else np.array([])
        trade_sd = float(net.std(ddof=1)) if net.size >= 2 else 0.0

        return {
            "max_drawdown_pct": dd_pct,
            "max_drawdown_usd": dd_usd,
            "max_drawdown_time": dd_time,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "sharpe_sample_days": int(len(daily)),
            "return_over_maxdd": _safe_ratio(float(net.sum()) if net.size else 0.0, dd_usd),
            "trade_pnl_stdev_usd": trade_sd,
            # Per-trade "Sharpe": mean/stdev of trade P&L. Unannualised on
            # purpose — it is a signal-quality diagnostic, not a return figure.
            "per_trade_sharpe": _safe_ratio(float(net.mean()) if net.size else 0.0, trade_sd),
            "max_consecutive_losses": (
                _max_consecutive((~self.trades["is_winner"]).to_numpy())
                if len(self.trades) else 0
            ),
        }

    def _daily_returns(self) -> pd.Series:
        """Daily simple returns of the realised equity curve."""
        if self.equity.empty:
            return pd.Series(dtype="float64")
        daily_equity = self.equity.resample("D").last().dropna()
        if daily_equity.empty:
            return pd.Series(dtype="float64")
        # Base the first day's return on starting capital rather than dropping it.
        prior = daily_equity.shift(1).fillna(self.strategy.initial_capital)
        return (daily_equity / prior - 1.0).replace([np.inf, -np.inf], np.nan).dropna()

    # ---- Trailing-engine behaviour ------------------------------------- #
    def _behaviour_metrics(self) -> Dict[str, Any]:
        t = self.trades
        if len(t) == 0:
            return {
                "churn_rate_pct": float("nan"),
                "churn_rate_of_activated_pct": float("nan"),
                "churn_trades": 0, "activated_trades": 0,
                "activation_rate_pct": float("nan"), "churn_cost_usd": 0.0,
                "exit_reason_counts": {}, "exit_reason_net_pnl": {},
                "avg_mae_price": float("nan"), "avg_mfe_price": float("nan"),
                "avg_atr_at_entry": float("nan"),
            }

        activated = t["trail_activated"].to_numpy(dtype=bool)
        churn = t["is_churn"].to_numpy(dtype=bool)
        n_activated = int(activated.sum())
        n_churn = int(churn.sum())

        return {
            # Headline: churn as a share of the whole book.
            "churn_rate_pct": 100.0 * n_churn / len(t),
            # Conditional: given the trail armed, how often did it still lose?
            "churn_rate_of_activated_pct": (
                100.0 * n_churn / n_activated if n_activated else float("nan")
            ),
            "churn_trades": n_churn,
            "activated_trades": n_activated,
            "activation_rate_pct": 100.0 * n_activated / len(t),
            "churn_cost_usd": float(t.loc[churn, "net_pnl"].sum()) if n_churn else 0.0,
            "exit_reason_counts": t["exit_reason"].value_counts().to_dict(),
            "exit_reason_net_pnl": t.groupby("exit_reason")["net_pnl"].sum().round(2).to_dict(),
            "avg_mae_price": float(t["mae_price"].mean()),
            "avg_mfe_price": float(t["mfe_price"].mean()),
            "avg_atr_at_entry": float(t["atr_stop_at_entry"].mean()),
        }

    # ------------------------------------------------------------------ #
    # Formatting
    # ------------------------------------------------------------------ #
    def report(self) -> str:
        m = self.compute()
        costs = self.costs
        lines: List[str] = []

        def header(text: str) -> None:
            lines.append("")
            lines.append(text)
            lines.append("-" * 68)

        def row(label: str, value: Any, suffix: str = "") -> None:
            if isinstance(value, float):
                if math.isnan(value):
                    shown = "n/a"
                elif math.isinf(value):
                    shown = "inf" if value > 0 else "-inf"
                else:
                    shown = f"{value:,.2f}"
            else:
                shown = str(value)
            lines.append(f"  {label:<38} {shown}{suffix}")

        lines.append("=" * 68)
        lines.append("  H_GS1 — XAUUSD M1 TREND SCALPER — BACKTEST REPORT")
        lines.append("=" * 68)

        header("SAMPLE")
        row("Bars (M1)", f"{m['bars_total']:,}")
        row("Bars inside 12:00-17:00 UTC", f"{m['bars_in_session']:,}")
        row("Period", f"{m['sample_start']}  ->  {m['sample_end']}")
        row("Calendar days", m["calendar_days"])

        header("FRICTION MODEL")
        row("Round-trip cost", costs.round_trip_cost_per_oz, " $/oz")
        row("  equivalently", costs.round_trip_cost_pips, " pips")
        row("  equivalently", costs.round_trip_cost_per_lot, " USD / 1.0 lot")
        row("Point value", costs.usd_per_price_point_per_lot, " USD per $1.00 move / lot")

        header("ACTIVITY")
        row("Total trades", m["total_trades"])
        row("  long / short", f"{m['long_trades']} / {m['short_trades']}")
        row("Win rate (net)", m["win_rate_pct"], " %")
        row("Win rate (gross, pre-friction)", m["gross_win_rate_pct"], " %")
        row("Avg holding time", m["avg_bars_held"], " M1 bars")
        row("Median holding time", m["median_bars_held"], " M1 bars")

        header("PROFITABILITY")
        row("Gross P&L", m["gross_pnl"], " USD")
        row("Friction paid", -m["total_friction"], " USD")
        row("Net P&L", m["net_pnl"], " USD")
        row("Friction / |gross P&L|", m["friction_as_pct_of_gross"], " %")
        row("Profit factor (gross)", m["profit_factor_gross"])
        row("Profit factor (net)", m["profit_factor_net"])
        row("Expectancy per trade (net)", m["expectancy_usd"], " USD")
        row("Avg win / avg loss (net)", f"{m['avg_win_usd']:,.2f} / {m['avg_loss_usd']:,.2f}")
        row("Payoff ratio", m["payoff_ratio"])
        row("Total return on capital", m["total_return_pct"], " %")
        row("Final equity", m["final_equity"], " USD")

        header("RISK")
        row("Max drawdown", m["max_drawdown_pct"], " %")
        row("Max drawdown", m["max_drawdown_usd"], " USD")
        row("Net P&L / max drawdown", m["return_over_maxdd"])
        row("Sharpe ratio (daily, annualised)", m["sharpe_ratio"])
        row("Sortino ratio (daily, annualised)", m["sortino_ratio"])
        row("  sample size", f"{m['sharpe_sample_days']} days")
        row("Per-trade Sharpe (unannualised)", m["per_trade_sharpe"])
        row("Max consecutive losses", m["max_consecutive_losses"])

        header("TRAILING-ENGINE BEHAVIOUR")
        row("Trail activation rate", m["activation_rate_pct"], " %")
        row("CHURN RATE (of all trades)", m["churn_rate_pct"], " %")
        row("Churn rate (of activated trades)", m["churn_rate_of_activated_pct"], " %")
        row("Churn trades", f"{m['churn_trades']} of {m['activated_trades']} activated")
        row("P&L given back by churn", m["churn_cost_usd"], " USD")
        row("Avg MAE / MFE", f"{m['avg_mae_price']:,.2f} / {m['avg_mfe_price']:,.2f} $/oz")
        row("Avg ATR(14) at entry", m["avg_atr_at_entry"], " $/oz")

        header("EXIT BREAKDOWN")
        counts = m["exit_reason_counts"]
        pnls = m["exit_reason_net_pnl"]
        if counts:
            total = sum(counts.values())
            for reason, count in sorted(counts.items(), key=lambda kv: -kv[1]):
                share = 100.0 * count / total
                lines.append(
                    f"  {reason:<24} {count:>5}  ({share:5.1f} %)   "
                    f"net {pnls.get(reason, 0.0):>12,.2f} USD"
                )
        else:
            lines.append("  (no trades)")

        if m["sharpe_sample_days"] < 20:
            lines.append("")
            lines.append(
                "  NOTE: Sharpe/Sortino are annualised from "
                f"{m['sharpe_sample_days']} daily observations. Treat them as"
            )
            lines.append(
                "        directional only — this sample is far too short for a "
                "stable estimate."
            )

        lines.append("")
        lines.append("=" * 68)
        return "\n".join(lines)
