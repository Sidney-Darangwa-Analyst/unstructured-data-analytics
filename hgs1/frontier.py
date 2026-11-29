"""
Viability frontier: what a holding period has to deliver to beat its costs.

This module answers a question that has to be settled *before* any strategy is
worth backtesting: given a broker's round-trip cost, how much price movement is
even available over a given holding time, and what directional accuracy would be
needed to extract more than the cost?

The three results below are what make short holding periods hard. None of them
depend on the strategy — they are properties of diffusion plus a fixed toll.

1. Volatility scales with the square root of time; costs do not scale at all
------------------------------------------------------------------------------
Over a horizon ``t``, price travel scales as ``sigma * sqrt(t)``. The spread is
the same whether you hold for an hour or a second. Halving the holding period
cuts the available movement by ~29% and cuts the cost by 0%. The cost-to-travel
ratio therefore grows without bound as ``t -> 0``, and there is a horizon below
which the average move is smaller than the toll.

2. The required edge over a coin flip is ``cost / (2 * target)``
------------------------------------------------------------------------------
For a symmetric bracket (take-profit and stop-loss both ``T`` away), break-even
win rate is ``p* = (T + c) / (2T) = 0.5 + c/(2T)``. As the target shrinks toward
the cost, the required accuracy runs at 100%. This is the exact sense in which
"just capture small profits" is self-defeating: the smaller the profit you
capture, the closer to infallible you have to be.

3. Asymmetric brackets buy a high win rate, not an edge
------------------------------------------------------------------------------
For a general bracket, ``p* = (SL + c) / (TP + SL)``. Widening the stop relative
to the target pushes the break-even win rate toward 100% — which is precisely
what makes such a system *look* extraordinary in a trade blotter while being
negative-expectancy. A 95% win rate is not evidence of an edge if break-even is
96%.

Sizing the sample
-----------------
:func:`trades_to_distinguish` is the companion result: distinguishing a
profitable win rate from a ruinous one, when both are near 95%, takes thousands
of trades. A few hundred green closes carries almost no information.

Nothing here is a claim about any particular strategy. It is the budget
constraint every strategy at a given horizon has to satisfy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

# E[|X|] = sigma * sqrt(2/pi) for a zero-mean Gaussian.
MEAN_ABS_FACTOR = math.sqrt(2.0 / math.pi)          # ~0.7979

# E[range] = 2 * sigma * sqrt(2T/pi) for driftless Brownian motion on [0, T].
# So a bar's average true range over-states its close-to-close sigma by ~1.596.
RANGE_TO_SIGMA = 2.0 * math.sqrt(2.0 / math.pi)     # ~1.5958


# --------------------------------------------------------------------------- #
# Volatility scaling
# --------------------------------------------------------------------------- #
def sigma_from_atr(atr_per_bar: float, bar_seconds: float = 60.0) -> float:
    """Convert an ATR into the per-bar close-to-close sigma implied by diffusion.

    ATR measures a *range*, not a standard deviation. For a driftless Brownian
    path the expected range over a bar is ``1.5958 * sigma``, so dividing is the
    right way to move between the two. Using ATR directly as sigma overstates
    the available movement by ~60% and makes every horizon look more tradeable
    than it is.
    """
    if atr_per_bar < 0:
        raise ValueError("atr_per_bar must be non-negative")
    del bar_seconds  # sigma is expressed per the same bar the ATR was measured on
    return atr_per_bar / RANGE_TO_SIGMA


def sigma_at_horizon(sigma_per_minute: float, horizon_seconds: float) -> float:
    """Scale a per-minute sigma to an arbitrary horizon via ``sqrt(t)``."""
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive")
    return sigma_per_minute * math.sqrt(horizon_seconds / 60.0)


def expected_abs_move(sigma_per_minute: float, horizon_seconds: float) -> float:
    """Expected *absolute* price move over a horizon, in price units."""
    return MEAN_ABS_FACTOR * sigma_at_horizon(sigma_per_minute, horizon_seconds)


# --------------------------------------------------------------------------- #
# Break-even conditions
# --------------------------------------------------------------------------- #
def breakeven_win_rate(
    take_profit: float, stop_loss: float, cost_per_round_trip: float
) -> float:
    """Win rate needed for zero expectancy on a fixed bracket.

    ``E = p*TP - (1-p)*SL - c = 0``  ->  ``p* = (SL + c) / (TP + SL)``

    All arguments are in the same price units ($/oz for gold). A ``stop_loss`` of
    ``inf`` (no stop) returns 1.0: without a stop there is no win rate that makes
    the system safe, only one that defers the loss.
    """
    if take_profit <= 0:
        raise ValueError("take_profit must be positive")
    if stop_loss < 0:
        raise ValueError("stop_loss must be non-negative")
    if math.isinf(stop_loss):
        return 1.0
    return (stop_loss + cost_per_round_trip) / (take_profit + stop_loss)


def required_edge_over_coinflip(target: float, cost_per_round_trip: float) -> float:
    """Accuracy a symmetric bracket needs *above* 50%, i.e. ``c / (2T)``."""
    if target <= 0:
        raise ValueError("target must be positive")
    return cost_per_round_trip / (2.0 * target)


def expectancy(
    win_rate: float, take_profit: float, stop_loss: float, cost_per_round_trip: float
) -> float:
    """Expected P&L per trade in price units, net of the round trip."""
    return (
        win_rate * take_profit
        - (1.0 - win_rate) * stop_loss
        - cost_per_round_trip
    )


def win_rate_for_edge(
    take_profit: float, stop_loss: float, cost_per_round_trip: float, edge: float
) -> float:
    """Win rate that delivers a target net expectancy of ``edge`` per trade.

    Inverts :func:`expectancy`. Anchoring on a dollar edge rather than on
    "break-even plus N percentage points" keeps comparisons across brackets
    meaningful: a fixed percentage-point bump means wildly different money
    depending on the bracket, and saturates against 100% for wide stops.
    """
    return (stop_loss + cost_per_round_trip + edge) / (take_profit + stop_loss)


def bracket_sharpe(
    win_rate: float, take_profit: float, stop_loss: float, cost_per_round_trip: float
) -> float:
    """Per-trade Sharpe of a two-outcome bracket.

    Outcomes are ``+TP - c`` with probability ``p`` and ``-SL - c`` otherwise.
    This is the number that governs how long validation takes: a thin edge on a
    wide-stop bracket has a tiny per-trade Sharpe no matter how green the
    blotter looks, because the rare loss carries all the variance.
    """
    mean = expectancy(win_rate, take_profit, stop_loss, cost_per_round_trip)
    second = (
        win_rate * (take_profit - cost_per_round_trip) ** 2
        + (1.0 - win_rate) * (stop_loss + cost_per_round_trip) ** 2
    )
    variance = second - mean**2
    if variance <= 0:
        return float("inf") if mean > 0 else 0.0
    return mean / math.sqrt(variance)


# --------------------------------------------------------------------------- #
# Statistical power
# --------------------------------------------------------------------------- #
def _z(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def trades_to_distinguish(
    p_true: float, p_breakeven: float, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Trades needed to tell a true win rate apart from break-even.

    One-sample normal approximation for a proportion. The point of this number
    is calibration: near a 95% win rate the variance per trade is small in
    absolute terms but so is the gap being tested, and the required sample runs
    into the thousands. A screenshot of 200 winners is not a sample.
    """
    if p_true == p_breakeven:
        return float("inf")
    z_alpha = _z(1.0 - alpha)
    z_beta = _z(power)
    numerator = (
        z_alpha * math.sqrt(p_breakeven * (1 - p_breakeven))
        + z_beta * math.sqrt(p_true * (1 - p_true))
    ) ** 2
    return numerator / (p_true - p_breakeven) ** 2


def trades_to_confirm_sharpe(per_trade_sharpe: float, confidence: float = 0.95) -> float:
    """Trades needed for a per-trade Sharpe to be statistically distinguishable from 0.

    ``t = S * sqrt(n)``, so ``n = (z / S)^2``. A per-trade Sharpe of 0.05 — which
    is what a thin-edge scalper looks like — needs on the order of 1,500 trades
    before the mean is separable from noise.
    """
    if per_trade_sharpe <= 0:
        return float("inf")
    return (_z(confidence) / per_trade_sharpe) ** 2


# --------------------------------------------------------------------------- #
# Horizon sweep
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HorizonRow:
    """Cost economics at one holding period."""

    horizon_seconds: float
    sigma: float                 # price units, 1 s.d. of move over the horizon
    expected_abs_move: float     # price units, E|move|
    cost: float                  # price units, round trip
    cost_over_move_pct: float    # cost as % of the average absolute move
    breakeven_win_rate_symmetric: float  # bracket set at +/- 1 sigma
    viable: bool                 # is the average move even bigger than the toll?


DEFAULT_HORIZONS: Sequence[float] = (1, 2, 3, 5, 10, 15, 30, 60, 120, 300, 600, 900)


def horizon_sweep(
    sigma_per_minute: float,
    cost_per_round_trip: float,
    horizons_seconds: Optional[Iterable[float]] = None,
) -> List[HorizonRow]:
    """Cost economics across a range of holding periods.

    The ``breakeven_win_rate_symmetric`` column brackets each horizon at
    ``+/- 1 sigma``, which is a generous read: it assumes you can reliably pick
    entries whose target and stop both sit a full standard deviation away.
    """
    rows: List[HorizonRow] = []
    for t in (horizons_seconds if horizons_seconds is not None else DEFAULT_HORIZONS):
        sigma = sigma_at_horizon(sigma_per_minute, t)
        e_abs = MEAN_ABS_FACTOR * sigma
        rows.append(
            HorizonRow(
                horizon_seconds=float(t),
                sigma=sigma,
                expected_abs_move=e_abs,
                cost=cost_per_round_trip,
                cost_over_move_pct=100.0 * cost_per_round_trip / e_abs if e_abs > 0 else float("inf"),
                breakeven_win_rate_symmetric=(
                    breakeven_win_rate(sigma, sigma, cost_per_round_trip)
                    if sigma > 0 else 1.0
                ),
                viable=e_abs > cost_per_round_trip,
            )
        )
    return rows


def minimum_viable_horizon(sigma_per_minute: float, cost_per_round_trip: float) -> float:
    """Holding period at which ``E|move|`` exactly equals the round-trip cost.

    Solves ``0.7979 * sigma_1min * sqrt(t/60) = c`` for ``t`` in seconds. Below
    this horizon the toll exceeds the entire average movement of the market —
    every trade starts underwater by more than the market typically travels, and
    only the tail of the move distribution can pay for it.

    This is a floor, not a target: a strategy needs the move to exceed the cost
    by enough to cover the losing half of the distribution too.
    """
    if sigma_per_minute <= 0:
        return float("inf")
    return 60.0 * (cost_per_round_trip / (MEAN_ABS_FACTOR * sigma_per_minute)) ** 2


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def frontier_report(
    atr_m1: float,
    cost_per_round_trip: float,
    broker_name: str = "custom",
    horizons_seconds: Optional[Iterable[float]] = None,
) -> str:
    """Formatted viability analysis for a given ATR and cost assumption."""
    sigma_1m = sigma_from_atr(atr_m1)
    rows = horizon_sweep(sigma_1m, cost_per_round_trip, horizons_seconds)
    floor = minimum_viable_horizon(sigma_1m, cost_per_round_trip)

    out: List[str] = []
    out.append("=" * 78)
    out.append("  HOLDING-PERIOD VIABILITY FRONTIER — XAUUSD")
    out.append("=" * 78)
    out.append("")
    out.append(f"  Broker cost assumption      {broker_name}")
    out.append(f"  Round-trip cost             ${cost_per_round_trip:.3f} /oz "
               f"(${cost_per_round_trip * 100:.2f} per 1.0 lot)")
    out.append(f"  ATR(14) M1 assumed          ${atr_m1:.2f} /oz")
    out.append(f"  Implied 1-minute sigma      ${sigma_1m:.3f} /oz   "
               f"(ATR / {RANGE_TO_SIGMA:.3f})")
    out.append("")
    out.append(f"  MINIMUM VIABLE HOLD         {floor:.1f} seconds")
    out.append("    Below this, the round trip costs more than the market moves,")
    out.append("    on average, over the whole holding period.")
    out.append("")
    out.append("-" * 78)
    out.append(
        f"  {'hold':>8} {'sigma':>9} {'E|move|':>9} {'cost/move':>11} "
        f"{'break-even':>12}  {'':>8}"
    )
    out.append(
        f"  {'':>8} {'$/oz':>9} {'$/oz':>9} {'%':>11} {'win rate %':>12}  {'':>8}"
    )
    out.append("-" * 78)
    for r in rows:
        label = f"{r.horizon_seconds:.0f}s" if r.horizon_seconds < 60 else (
            f"{r.horizon_seconds / 60:.0f}m"
        )
        verdict = "ok" if r.viable else "UNDERWATER"
        be = r.breakeven_win_rate_symmetric
        be_txt = ">99.9" if be >= 0.999 else f"{100 * be:.1f}"
        out.append(
            f"  {label:>8} {r.sigma:>9.3f} {r.expected_abs_move:>9.3f} "
            f"{r.cost_over_move_pct:>11.0f} {be_txt:>12}  {verdict:>10}"
        )
    out.append("-" * 78)
    out.append("")
    out.append("  'break-even win rate' brackets each horizon at +/- 1 sigma, which is")
    out.append("  generous: it assumes entries can be timed so that target and stop both")
    out.append("  sit a full standard deviation away. Tighter targets need more accuracy.")
    out.append("")
    return "\n".join(out)


def bracket_report(
    cost_per_round_trip: float,
    brackets: Sequence[tuple[float, float]] = (
        (0.30, 0.30), (0.30, 1.00), (0.30, 3.00), (0.30, 10.00),
        (1.00, 1.00), (1.00, 2.00), (2.00, 2.00),
    ),
    target_edge: float = 0.05,
) -> str:
    """Break-even win rate for a set of take-profit / stop-loss brackets.

    The rows with a small target and a wide stop are the "capture small profits"
    profile. They are included so the arithmetic of that design is visible: the
    win rate it produces and the win rate it *needs* move together, and the
    second one wins.
    """
    out: List[str] = []
    out.append("=" * 78)
    out.append("  BREAK-EVEN WIN RATE BY BRACKET")
    out.append("=" * 78)
    out.append("")
    out.append(f"  Round-trip cost: ${cost_per_round_trip:.3f}/oz")
    out.append(f"  Target edge:     ${target_edge:.2f}/oz per trade "
               f"(${target_edge * 100:.0f} per 1.0 lot)")
    out.append("")
    out.append(
        f"  {'take profit':>12} {'stop loss':>10} {'SL:TP':>7} "
        f"{'break-even':>11} {'needed for':>11} {'per-trade':>10} {'trades to':>10}"
    )
    out.append(
        f"  {'$/oz':>12} {'$/oz':>10} {'':>7} "
        f"{'win rate %':>11} {'edge, %':>11} {'Sharpe':>10} {'validate':>10}"
    )
    out.append("-" * 78)
    for tp, sl in brackets:
        p_star = breakeven_win_rate(tp, sl, cost_per_round_trip)
        p_edge = win_rate_for_edge(tp, sl, cost_per_round_trip, target_edge)
        if p_edge >= 1.0:
            out.append(
                f"  {tp:>12.2f} {sl:>10.2f} {sl / tp:>7.1f} "
                f"{100 * p_star:>11.1f} {'impossible':>11} {'-':>10} {'-':>10}"
            )
            continue
        sharpe = bracket_sharpe(p_edge, tp, sl, cost_per_round_trip)
        n = trades_to_distinguish(p_edge, p_star)
        n_txt = "-" if not math.isfinite(n) else f"{n:,.0f}"
        out.append(
            f"  {tp:>12.2f} {sl:>10.2f} {sl / tp:>7.1f} "
            f"{100 * p_star:>11.1f} {100 * p_edge:>11.1f} {sharpe:>10.3f} {n_txt:>10}"
        )
    out.append("-" * 78)
    out.append("")
    out.append("  'trades to validate' = sample needed (alpha=0.05, power=0.80) to")
    out.append("  distinguish a system earning the target edge from one at break-even.")
    out.append("")
    out.append("  Read the last two columns together. The small-target / wide-stop rows")
    out.append("  are the 'capture small profits' profile: they show the highest win")
    out.append("  rates, the thinnest per-trade Sharpe, and need the largest sample to")
    out.append("  tell a real edge from a doomed one. They look convincing soonest and")
    out.append("  can be confirmed last.")
    out.append("")
    return "\n".join(out)
