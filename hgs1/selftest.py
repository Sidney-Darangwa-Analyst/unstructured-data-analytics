"""
Invariant checks for the H_GS1 engine.

These are not unit tests of "did the strategy make money" — they are assertions
that the machinery does what the specification says, so that a P&L number means
something. Run with ``python -m hgs1.selftest`` or via
``python run_hgs1_backtest.py --selftest``.

The checks fall into three groups:

1. **Indicator correctness** — the C-speed ``ewm`` implementations must match a
   literal transcription of the textbook recursion.
2. **Lookahead safety** — the M5 regime value attached to an M1 bar must be
   derivable from M1 bars that had already closed.
3. **Execution integrity** — stops ratchet one way only, exits respect the
   session and the time stop, and friction is charged exactly once per trade.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import BacktestConfig, StrategyConfig
from .data import generate_synthetic_m1
from .engine import EXIT_EOD, EXIT_SESSION, EXIT_STOP, EXIT_TIME, EXIT_TRAIL, HGS1Backtester, LONG
from .features import FeatureEngine
from .indicators import atr, ema, rma, true_range

TOL = 1e-9


class SelfTestError(AssertionError):
    """Raised when an engine invariant is violated."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SelfTestError(message)


# --------------------------------------------------------------------------- #
# 1. Indicators
# --------------------------------------------------------------------------- #
def check_ema_matches_recursion(n: int = 500, period: int = 21, seed: int = 1) -> None:
    """``ema()`` must equal an explicit SMA-seeded recursion, term for term."""
    rng = np.random.default_rng(seed)
    x = pd.Series(2400 + np.cumsum(rng.normal(0, 0.3, n)))

    alpha = 2.0 / (period + 1.0)
    expected = np.full(n, np.nan)
    expected[period - 1] = x.iloc[:period].mean()
    for i in range(period, n):
        expected[i] = alpha * x.iloc[i] + (1 - alpha) * expected[i - 1]

    got = ema(x, period).to_numpy()
    _check(
        np.allclose(got[period - 1:], expected[period - 1:], atol=TOL),
        "ema() diverges from the SMA-seeded exponential recursion",
    )
    _check(np.isnan(got[: period - 1]).all(), "ema() leaked a value during warm-up")


def check_wilder_atr_matches_recursion(n: int = 400, period: int = 14, seed: int = 2) -> None:
    """``atr()`` must equal Wilder's ``alpha = 1/n`` recursion on the True Range."""
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)
    tr = true_range(m1["high"], m1["low"], m1["close"]).to_numpy()

    expected = np.full(n, np.nan)
    expected[period - 1] = tr[:period].mean()
    for i in range(period, n):
        expected[i] = (expected[i - 1] * (period - 1) + tr[i]) / period

    got = atr(m1["high"], m1["low"], m1["close"], period).to_numpy()
    _check(
        np.allclose(got[period - 1:], expected[period - 1:], atol=1e-8),
        "atr() diverges from Wilder's smoothing recursion",
    )
    _check(np.nanmin(got) >= 0.0, "atr() produced a negative value")
    _check(
        np.allclose(rma(pd.Series(tr), period).to_numpy()[period - 1:],
                    expected[period - 1:], atol=1e-8),
        "rma() diverges from Wilder's smoothing recursion",
    )


# --------------------------------------------------------------------------- #
# 2. Lookahead safety
# --------------------------------------------------------------------------- #
def check_ohlc_consistency(n: int = 2_000, seed: int = 3) -> None:
    """The synthetic generator must emit well-formed bars."""
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)
    _check(len(m1) == n, "generator returned the wrong number of bars")
    _check(bool((m1["high"] >= m1["low"]).all()), "found a bar with high < low")
    _check(
        bool((m1["high"] >= m1[["open", "close"]].max(axis=1)).all()),
        "found a bar whose high is below its open/close",
    )
    _check(
        bool((m1["low"] <= m1[["open", "close"]].min(axis=1)).all()),
        "found a bar whose low is above its open/close",
    )
    _check(bool((m1["volume"] > 0).all()), "found a non-positive volume")
    _check(m1.index.tz is not None, "generator emitted a tz-naive index")
    _check(bool((m1.index.dayofweek < 5).all()), "generator emitted weekend bars")


def check_no_m5_lookahead(n: int = 3_000, seed: int = 4) -> None:
    """Every M5 regime value on an M1 bar must come from a *closed* M5 bar.

    We reconstruct, for each M1 bar, the timestamp of the M5 bar it was joined
    to, and assert that bar's *end* is at or before the M1 bar's start.
    """
    cfg = StrategyConfig()
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)
    engine = FeatureEngine(cfg)
    features = engine.build(m1)

    m5 = features.m5
    regime_long = features.m1["regime_long"].to_numpy()

    # Independently recompute what each M1 bar was *allowed* to know: the last
    # M5 bar whose window ended at or before this M1 bar's own start.
    m5_end = m5.index + pd.Timedelta("5min")
    allowed_idx = np.searchsorted(m5_end.to_numpy(), features.m1.index.to_numpy(), side="right") - 1
    expected = np.where(
        allowed_idx >= 0,
        m5["regime_long"].to_numpy()[np.clip(allowed_idx, 0, None)],
        False,
    )
    _check(
        bool(np.array_equal(regime_long, expected.astype(bool))),
        "M5 regime join used a bar that had not finished closing (lookahead)",
    )


def check_signal_inputs_are_backward_looking(n: int = 2_000, seed: int = 5) -> None:
    """Donchian and volume baselines must exclude the bar they are compared to."""
    cfg = StrategyConfig()
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)
    f = FeatureEngine(cfg).build(m1).m1

    k = cfg.donchian_lookback
    manual_upper = m1["high"].rolling(k).max().shift(1)
    _check(
        bool(np.allclose(
            f["donchian_upper"].to_numpy(), manual_upper.to_numpy(), equal_nan=True
        )),
        "donchian_upper includes the current bar",
    )
    v = cfg.volume_lookback
    manual_vol = m1["volume"].rolling(v).mean().shift(1)
    _check(
        bool(np.allclose(f["volume_avg"].to_numpy(), manual_vol.to_numpy(), equal_nan=True)),
        "volume_avg includes the current bar",
    )


# --------------------------------------------------------------------------- #
# 3. Execution integrity
# --------------------------------------------------------------------------- #
def check_engine_invariants(n: int = 10_000, seed: int = 7) -> None:
    """Walk a full backtest and assert every structural property of a trade."""
    config = BacktestConfig()
    cfg = config.strategy
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)
    result = HGS1Backtester(config).run(m1)

    f = result.features.m1
    opens = f["open"].to_numpy()
    highs = f["high"].to_numpy()
    lows = f["low"].to_numpy()
    in_session = f["in_session"].to_numpy()
    atr_stop = f["atr_stop"].to_numpy()

    _check(len(result.trades) > 0, "no trades generated — cannot validate execution")

    previous_exit = -1
    for t in result.trades:
        tag = f"trade {t.trade_id}"

        # -- ordering and overlap ---------------------------------------- #
        _check(t.exit_bar >= t.entry_bar, f"{tag}: exits before it enters")
        _check(t.entry_bar > previous_exit, f"{tag}: overlaps the previous trade")
        previous_exit = t.exit_bar

        # -- session containment ----------------------------------------- #
        _check(in_session[t.entry_bar], f"{tag}: entered outside 12:00-17:00 UTC")
        _check(in_session[t.exit_bar], f"{tag}: exited outside 12:00-17:00 UTC")
        _check(
            t.entry_time.date() == t.exit_time.date(),
            f"{tag}: held a position across a day boundary",
        )

        # -- fill realism ------------------------------------------------- #
        _check(
            abs(t.entry_price - opens[t.entry_bar]) < 1e-9,
            f"{tag}: entry did not fill at the bar open",
        )
        _check(
            lows[t.exit_bar] - 1e-9 <= t.exit_price <= highs[t.exit_bar] + 1e-9,
            f"{tag}: exit price {t.exit_price} lies outside the exit bar's range",
        )

        # -- stop construction -------------------------------------------- #
        expected_atr = atr_stop[t.entry_bar - 1]
        _check(
            abs(t.atr_stop_at_entry - expected_atr) < 1e-9,
            f"{tag}: sized its stop on the wrong ATR bar (lookahead)",
        )
        expected_stop = t.entry_price - t.direction * cfg.stop_atr_mult * expected_atr
        _check(
            abs(t.initial_stop - expected_stop) < 1e-6,
            f"{tag}: initial stop is not entry -/+ {cfg.stop_atr_mult}*ATR(14)",
        )
        expected_activation = (
            t.entry_price + t.direction * cfg.activation_atr_mult * expected_atr
        )
        _check(
            abs(t.activation_price - expected_activation) < 1e-6,
            f"{tag}: activation threshold is not +{cfg.activation_atr_mult}*ATR(14)",
        )

        # -- the trail only ever ratchets --------------------------------- #
        if t.direction == LONG:
            _check(t.final_stop >= t.initial_stop - 1e-9, f"{tag}: long stop moved down")
        else:
            _check(t.final_stop <= t.initial_stop + 1e-9, f"{tag}: short stop moved up")
        if not t.trail_activated:
            _check(
                abs(t.final_stop - t.initial_stop) < 1e-9,
                f"{tag}: stop moved without the trail ever arming",
            )

        # -- time stop ----------------------------------------------------- #
        _check(
            1 <= t.bars_held <= cfg.time_stop_bars,
            f"{tag}: held {t.bars_held} bars, time stop is {cfg.time_stop_bars}",
        )
        if t.exit_reason == EXIT_TIME:
            _check(
                t.bars_held == cfg.time_stop_bars,
                f"{tag}: time-stop exit at {t.bars_held} bars",
            )

        # -- exit taxonomy ------------------------------------------------- #
        _check(
            t.exit_reason in {EXIT_STOP, EXIT_TRAIL, EXIT_TIME, EXIT_SESSION, EXIT_EOD},
            f"{tag}: unknown exit reason {t.exit_reason!r}",
        )
        if t.exit_reason == EXIT_TRAIL:
            _check(t.trail_activated, f"{tag}: trailing-stop exit without activation")
        if t.exit_reason == EXIT_STOP:
            _check(not t.trail_activated, f"{tag}: hard-stop exit after activation")

        # -- excursions --------------------------------------------------- #
        _check(t.mae_price >= -1e-9, f"{tag}: negative MAE")
        _check(t.mfe_price >= -1e-9, f"{tag}: negative MFE")
        if t.trail_activated:
            _check(
                t.mfe_price >= cfg.activation_atr_mult * expected_atr - 1e-6,
                f"{tag}: trail armed without reaching the activation excursion",
            )

        # -- P&L accounting ------------------------------------------------ #
        expected_gross = t.direction * (t.exit_price - t.entry_price)
        _check(
            abs(t.gross_price_move - expected_gross) < 1e-9,
            f"{tag}: gross price move does not match entry/exit",
        )
        expected_gross_usd = expected_gross * config.costs.usd_per_price_point_per_lot * t.lots
        _check(
            abs(t.gross_pnl - expected_gross_usd) < 1e-6,
            f"{tag}: gross P&L does not match the point value",
        )
        expected_friction = config.costs.round_trip_cost_per_oz * 100.0 * t.lots
        _check(
            abs(t.friction - expected_friction) < 1e-6,
            f"{tag}: friction is not $0.35/oz round trip ({t.friction} vs "
            f"{expected_friction})",
        )
        _check(
            abs(t.net_pnl - (t.gross_pnl - t.friction)) < 1e-6,
            f"{tag}: net P&L is not gross minus friction",
        )

    # -- equity curve reconciles with the trade blotter --------------------- #
    booked = sum(t.net_pnl for t in result.trades)
    final = float(result.equity.iloc[-1])
    _check(
        abs(final - (cfg.initial_capital + booked)) < 1e-6,
        "equity curve does not reconcile with the sum of trade P&L",
    )


def check_friction_is_the_only_difference(n: int = 6_000, seed: int = 11) -> None:
    """Zeroing the cost model must change P&L by exactly the friction total."""
    m1 = generate_synthetic_m1(n_bars=n, seed=seed)

    costed = HGS1Backtester(BacktestConfig()).run(m1)
    frictionless_config = BacktestConfig(
        costs=type(BacktestConfig().costs)(round_trip_cost_per_oz=0.0)
    )
    frictionless = HGS1Backtester(frictionless_config).run(m1)

    _check(
        len(costed.trades) == len(frictionless.trades),
        "friction changed the trade set — costs must not feed back into signals",
    )
    if costed.trades:
        delta = sum(t.net_pnl for t in frictionless.trades) - sum(
            t.net_pnl for t in costed.trades
        )
        expected = sum(t.friction for t in costed.trades)
        _check(
            abs(delta - expected) < 1e-6,
            "removing friction did not change P&L by exactly the friction paid",
        )


def check_frontier_maths() -> None:
    """The viability formulas must satisfy their own algebraic identities."""
    from .frontier import (
        MEAN_ABS_FACTOR,
        breakeven_win_rate,
        expectancy,
        minimum_viable_horizon,
        bracket_sharpe,
        required_edge_over_coinflip,
        sigma_at_horizon,
        sigma_from_atr,
        trades_to_distinguish,
        win_rate_for_edge,
    )

    # A break-even win rate must produce exactly zero expectancy.
    for tp, sl, c in ((0.30, 3.00, 0.15), (1.0, 1.0, 0.20), (2.0, 0.5, 0.07)):
        p = breakeven_win_rate(tp, sl, c)
        _check(
            abs(expectancy(p, tp, sl, c)) < 1e-12,
            f"breakeven_win_rate({tp}, {sl}, {c}) does not zero the expectancy",
        )

    # Zero cost on a symmetric bracket must give exactly a coin flip.
    _check(
        abs(breakeven_win_rate(1.0, 1.0, 0.0) - 0.5) < 1e-12,
        "a costless symmetric bracket should break even at exactly 50%",
    )
    # ... and the required edge is c/(2T).
    _check(
        abs(breakeven_win_rate(1.0, 1.0, 0.2) - (0.5 + required_edge_over_coinflip(1.0, 0.2)))
        < 1e-12,
        "required_edge_over_coinflip disagrees with breakeven_win_rate",
    )
    # No stop loss means no win rate is sufficient.
    _check(
        breakeven_win_rate(0.30, float("inf"), 0.15) == 1.0,
        "an unbounded stop should require a 100% win rate",
    )
    # Break-even win rate must rise monotonically as the stop widens.
    rates = [breakeven_win_rate(0.30, sl, 0.15) for sl in (0.3, 1.0, 3.0, 10.0, 30.0)]
    _check(
        all(b > a for a, b in zip(rates, rates[1:])),
        "widening the stop should always raise the break-even win rate",
    )

    # sqrt-of-time scaling: quadrupling the horizon doubles sigma.
    _check(
        abs(sigma_at_horizon(1.0, 240) - 2 * sigma_at_horizon(1.0, 60)) < 1e-12,
        "sigma must scale with the square root of time",
    )
    # ATR -> sigma conversion must invert the Brownian range identity.
    _check(
        abs(sigma_from_atr(1.5958) - 1.0) < 1e-3,
        "sigma_from_atr does not invert E[range] = 1.5958 * sigma",
    )

    # The minimum viable horizon must be exactly where E|move| == cost.
    sigma_1m, cost = 0.50, 0.17
    t_star = minimum_viable_horizon(sigma_1m, cost)
    _check(
        abs(MEAN_ABS_FACTOR * sigma_at_horizon(sigma_1m, t_star) - cost) < 1e-9,
        "minimum_viable_horizon is not the point where E|move| equals the cost",
    )

    # win_rate_for_edge must invert expectancy exactly.
    for tp, sl, c, edge in ((0.30, 3.00, 0.15, 0.05), (1.0, 1.0, 0.21, 0.10)):
        p = win_rate_for_edge(tp, sl, c, edge)
        _check(
            abs(expectancy(p, tp, sl, c) - edge) < 1e-12,
            f"win_rate_for_edge({tp}, {sl}, {c}, {edge}) does not deliver that edge",
        )
    # A break-even bracket has exactly zero Sharpe; a wider stop at the same
    # dollar edge must have a thinner one.
    _check(
        abs(bracket_sharpe(breakeven_win_rate(0.3, 3.0, 0.15), 0.3, 3.0, 0.15)) < 1e-12,
        "a break-even bracket should have zero per-trade Sharpe",
    )
    tight = bracket_sharpe(win_rate_for_edge(0.3, 1.0, 0.15, 0.05), 0.3, 1.0, 0.15)
    wide = bracket_sharpe(win_rate_for_edge(0.3, 10.0, 0.15, 0.05), 0.3, 10.0, 0.15)
    _check(
        tight > wide > 0,
        "at equal dollar edge, a wider stop must give a thinner per-trade Sharpe",
    )

    # Power analysis: a smaller gap must always need a larger sample.
    n_small = trades_to_distinguish(0.960, 0.955)
    n_large = trades_to_distinguish(0.990, 0.955)
    _check(n_small > n_large, "a narrower win-rate gap must require more trades")
    _check(
        math.isinf(trades_to_distinguish(0.95, 0.95)),
        "an unmeasurable zero gap should require an infinite sample",
    )


def check_broker_presets() -> None:
    """Preset arithmetic must reconcile with the published fee schedule."""
    from .broker import EXNESS_RAW_SPREAD, EXNESS_ZERO, OZ_PER_LOT, PRESETS

    # Exness quotes commission per lot PER SIDE, so a round turn is 2x.
    _check(
        abs(EXNESS_RAW_SPREAD.commission_per_oz_round_trip - 2 * 3.50 / OZ_PER_LOT) < 1e-12,
        "Raw Spread commission is not 2 x $3.50/lot spread over 100 oz",
    )
    _check(
        abs(EXNESS_ZERO.commission_per_oz_round_trip - 2 * 5.50 / OZ_PER_LOT) < 1e-12,
        "Zero commission is not 2 x $5.50/lot spread over 100 oz",
    )
    for name, preset in PRESETS.items():
        b = preset.breakdown()
        _check(
            abs(b["total"] - (b["spread"] + b["commission"] + b["slippage"])) < 1e-12,
            f"{name}: components do not sum to the total",
        )
        _check(
            abs(preset.cost_model().round_trip_cost_per_oz - b["total"]) < 1e-12,
            f"{name}: cost_model() disagrees with the preset total",
        )
        _check(
            abs(preset.round_trip_cost_per_lot - b["total"] * OZ_PER_LOT) < 1e-12,
            f"{name}: per-lot cost is not per-oz x 100",
        )


def check_empty_and_degenerate_inputs() -> None:
    """The engine must survive data that produces no trades at all."""
    m1 = generate_synthetic_m1(n_bars=300, seed=13)  # too short to seed EMA200
    result = HGS1Backtester(BacktestConfig()).run(m1)
    _check(len(result.trades) == 0, "EMA200 warm-up did not suppress early trades")
    metrics = result.metrics()
    _check(metrics["total_trades"] == 0, "metrics disagree with an empty blotter")
    _check(isinstance(result.report(), str), "report() failed on an empty blotter")




# --------------------------------------------------------------------------- #
# 4. Research statistics and the strategy library
# --------------------------------------------------------------------------- #
def check_selection_statistics() -> None:
    """Selection-bias machinery must satisfy its own identities."""
    from .statistics import (
        SharpeMoments,
        benjamini_hochberg,
        bonferroni_threshold,
        deflated_sharpe_ratio,
        effective_number_of_trials,
        expected_max_sharpe,
        holdout_split,
        norm_cdf,
        norm_ppf,
        probabilistic_sharpe_ratio,
        walk_forward_splits,
    )

    # Normal helpers must invert each other.
    for p in (0.01, 0.25, 0.5, 0.75, 0.99):
        _check(abs(norm_cdf(norm_ppf(p)) - p) < 1e-6, f"norm_cdf/norm_ppf disagree at {p}")

    # More trials must raise the bar a worthless winner is expected to clear.
    bars = [expected_max_sharpe(0.5, n) for n in (2, 5, 20, 100, 1000)]
    _check(all(b < a for b, a in zip(bars, bars[1:])), "E[max Sharpe] must grow with N")
    _check(expected_max_sharpe(0.5, 1) == 0.0, "a single trial implies no selection bias")
    _check(expected_max_sharpe(0.0, 50) == 0.0, "zero dispersion implies no selection bias")

    # Deflating against a positive bar can only lower the probability.
    rng = np.random.default_rng(0)
    moments = SharpeMoments.from_returns(rng.normal(12.0, 100.0, 800))
    psr = probabilistic_sharpe_ratio(moments, 0.0)
    dsr = deflated_sharpe_ratio(moments, sharpe_stdev=0.4, n_trials=25)
    _check(0.0 <= dsr <= psr <= 1.0, "DSR must be a probability no greater than PSR")

    # A pure-noise winner must not survive its own selection.
    noise = SharpeMoments.from_returns(rng.normal(0.0, 100.0, 500))
    _check(
        deflated_sharpe_ratio(noise, sharpe_stdev=0.5, n_trials=50) < 0.95,
        "a zero-mean strategy must not pass the deflated Sharpe test",
    )

    # Effective trial count: independent -> N, perfectly correlated -> 1.
    _check(
        abs(effective_number_of_trials(np.eye(10)) - 10.0) < 1e-9,
        "independent trials should count as N",
    )
    _check(
        abs(effective_number_of_trials(np.ones((10, 10))) - 1.0) < 1e-6,
        "perfectly correlated trials should count as one",
    )

    # Multiple-testing helpers.
    _check(abs(bonferroni_threshold(0.05, 10) - 0.005) < 1e-12, "Bonferroni threshold wrong")
    _check(
        not any(benjamini_hochberg([0.6, 0.7, 0.8, 0.9], 0.05)),
        "BH must reject nothing when every p-value is large",
    )
    _check(
        all(benjamini_hochberg([1e-9, 2e-9], 0.05)),
        "BH must reject when every p-value is tiny",
    )

    # Splits must be chronological and non-overlapping.
    s = holdout_split(1000, 0.6)
    _check(s.train_end == s.test_start == 600, "holdout split is misaligned")
    for fold in walk_forward_splits(10_000, n_folds=4, embargo=100):
        _check(fold.train_end <= fold.test_start, f"{fold.name}: train overlaps test")
        _check(
            fold.test_start - fold.train_end >= 100,
            f"{fold.name}: embargo was not applied",
        )


def check_strategy_library() -> None:
    """Every strategy must respect the engine's contract."""
    from .strategies import default_library

    cfg = StrategyConfig()
    m1 = generate_synthetic_m1(n_bars=8_000, seed=21)

    seen_names = set()
    for strategy in default_library():
        _check(strategy.name not in seen_names, f"duplicate strategy name {strategy.name!r}")
        seen_names.add(strategy.name)
        _check(bool(strategy.hypothesis), f"{strategy.name}: no stated hypothesis")

        f = FeatureEngine(cfg).build(m1, strategy).m1
        tag = strategy.name

        # No bar may fire both ways, and the conflict flag must be honest.
        _check(
            not bool((f["long_signal"] & f["short_signal"]).any()),
            f"{tag}: fired long and short on the same bar",
        )
        # Signals may only appear where trading is structurally permitted.
        fires = f["long_signal"] | f["short_signal"]
        _check(
            not bool((fires & ~f["tradable"]).any()),
            f"{tag}: signalled on a bar outside the session or during ATR warm-up",
        )
        _check(
            not bool((fires & ~f["in_session"]).any()),
            f"{tag}: signalled outside 12:00-17:00 UTC",
        )

    # The null control must actually vary with its seed, or it is not a null.
    from .strategies import RandomEntry

    a = FeatureEngine(cfg).build(m1, RandomEntry(seed=1)).m1["long_signal"].sum()
    b = FeatureEngine(cfg).build(m1, RandomEntry(seed=2)).m1["long_signal"].sum()
    c = FeatureEngine(cfg).build(m1, RandomEntry(seed=1)).m1["long_signal"].sum()
    _check(a == c, "RandomEntry is not reproducible for a fixed seed")
    _check(a != b, "RandomEntry does not vary across seeds")


def check_pluggable_signals_preserve_engine() -> None:
    """Passing the H_GS1 strategy explicitly must reproduce the default exactly."""
    from .strategies import DonchianTrendRegime

    m1 = generate_synthetic_m1(n_bars=12_000, seed=7)
    default = HGS1Backtester(BacktestConfig()).run(m1)
    explicit = HGS1Backtester(BacktestConfig(), signal_strategy=DonchianTrendRegime()).run(m1)
    _check(
        len(default.trades) == len(explicit.trades),
        "the pluggable H_GS1 strategy produced a different trade count",
    )
    _check(
        abs(sum(t.net_pnl for t in default.trades)
            - sum(t.net_pnl for t in explicit.trades)) < 1e-9,
        "the pluggable H_GS1 strategy produced different P&L",
    )


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
CHECKS = (
    check_ema_matches_recursion,
    check_wilder_atr_matches_recursion,
    check_ohlc_consistency,
    check_no_m5_lookahead,
    check_signal_inputs_are_backward_looking,
    check_engine_invariants,
    check_friction_is_the_only_difference,
    check_frontier_maths,
    check_broker_presets,
    check_selection_statistics,
    check_strategy_library,
    check_pluggable_signals_preserve_engine,
    check_empty_and_degenerate_inputs,
)


def run_all(verbose: bool = True) -> bool:
    """Run every invariant check. Returns ``True`` if all pass."""
    failures = []
    for check in CHECKS:
        name = check.__name__
        try:
            check()
        except SelfTestError as exc:
            failures.append((name, str(exc)))
            if verbose:
                print(f"  FAIL  {name}\n          {exc}")
        else:
            if verbose:
                print(f"  ok    {name}")

    if verbose:
        print()
        if failures:
            print(f"{len(failures)} of {len(CHECKS)} checks FAILED")
        else:
            print(f"all {len(CHECKS)} invariant checks passed")
    return not failures


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(0 if run_all() else 1)
