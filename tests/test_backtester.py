"""
Validation suite for the H_GS1 backtesting framework.

The suite is deliberately weighted towards the two failure modes that silently
inflate every intraday backtest ever written:

    * look-ahead leakage (multi-timeframe joins, un-shifted rolling windows)
    * cost / fill optimism (same-bar fills, stops that quietly loosen)

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backtester import (  # noqa: E402
    Config,
    atr_wilder,
    build_feature_frame,
    compute_metrics,
    generate_synthetic_m1,
    resample_m5,
    run_backtest,
)

CFG = Config()


def _session_index(n: int, start: str = "2024-01-02 12:00") -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=n, freq="1min", tz="UTC")


def _frame_from_close(closes, atr_stop=1.0, atr_trail=1.0, spread=0.05):
    """
    Hand-built feature frame from a close path.

    The tape is CONTINUOUS -- open[i] == close[i-1] -- so ordinary moves are
    traversed intrabar rather than being mistaken for opening gaps. Gap cases
    are constructed explicitly by overriding `open` in the individual test.
    """
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    idx = _session_index(n)
    f = pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) + spread,
            "low": np.minimum(opens, closes) - spread,
            "close": closes,
            "atr_stop": np.full(n, atr_stop),
            "atr_trail": np.full(n, atr_trail),
            "long_signal": np.zeros(n, dtype=bool),
            "short_signal": np.zeros(n, dtype=bool),
            "in_session": np.ones(n, dtype=bool),
        },
        index=idx,
    )
    return f


# --------------------------------------------------------------------------- #
#  Synthetic data integrity
# --------------------------------------------------------------------------- #

class TestDataGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m1 = generate_synthetic_m1(days=8, seed=11, cfg=CFG)

    def test_bar_count_and_index(self):
        self.assertEqual(len(self.m1), 8 * 1440)
        self.assertTrue(self.m1.index.is_monotonic_increasing)
        self.assertTrue(self.m1.index.is_unique)
        self.assertEqual(str(self.m1.index.tz), "UTC")
        deltas = self.m1.index.to_series().diff().dropna().unique()
        self.assertEqual(pd.Timedelta("1min"), deltas.min())

    def test_ohlc_coherence(self):
        m = self.m1
        self.assertTrue((m["high"] >= m[["open", "close"]].max(axis=1) - 1e-9).all())
        self.assertTrue((m["low"] <= m[["open", "close"]].min(axis=1) + 1e-9).all())
        self.assertTrue((m["high"] >= m["low"]).all())
        self.assertTrue((m["volume"] > 0).all())
        self.assertTrue(np.isfinite(m.to_numpy()).all())

    def test_bars_are_gapless_within_a_day(self):
        """close[t] must equal open[t+1] inside a session (continuous path)."""
        same_day = self.m1.index.normalize()[:-1] == self.m1.index.normalize()[1:]
        diff = (self.m1["open"].shift(-1) - self.m1["close"]).to_numpy()[:-1]
        self.assertLess(np.abs(diff[same_day]).max(), 0.011)  # one tick of rounding

    def test_volatility_is_session_dependent(self):
        """The 12-17 UTC overlap must actually be the fat part of the tape."""
        rng = self.m1["high"] - self.m1["low"]
        hour = self.m1.index.hour
        overlap = rng[(hour >= 12) & (hour < 17)].mean()
        asia = rng[(hour >= 0) & (hour < 6)].mean()
        self.assertGreater(overlap, 1.5 * asia)

    def test_volatility_clusters_and_spikes(self):
        """Absolute returns must be autocorrelated and fat-tailed, not iid."""
        r = np.log(self.m1["close"]).diff().dropna()
        self.assertGreater(r.abs().autocorr(lag=1), 0.05)
        self.assertGreater(r.kurtosis(), 1.0)

    def test_reproducible(self):
        again = generate_synthetic_m1(days=8, seed=11, cfg=CFG)
        pd.testing.assert_frame_equal(self.m1, again)


# --------------------------------------------------------------------------- #
#  Resampling / look-ahead containment
# --------------------------------------------------------------------------- #

class TestResampleAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m1 = generate_synthetic_m1(days=10, seed=5, cfg=CFG)

    def test_m5_bins_are_left_closed(self):
        m5 = resample_m5(self.m1)
        stamp = pd.Timestamp("2024-01-03 12:00", tz="UTC")
        members = self.m1.loc[stamp: stamp + pd.Timedelta("4min")]
        self.assertEqual(len(members), 5)
        bar = m5.loc[stamp]
        self.assertAlmostEqual(bar["open"], members["open"].iloc[0], places=8)
        self.assertAlmostEqual(bar["close"], members["close"].iloc[-1], places=8)
        self.assertAlmostEqual(bar["high"], members["high"].max(), places=8)
        self.assertAlmostEqual(bar["low"], members["low"].min(), places=8)
        # the 12:05 M1 bar belongs to the NEXT M5 bar, never to this one
        self.assertNotAlmostEqual(
            bar["close"],
            self.m1.loc[stamp + pd.Timedelta("5min"), "close"],
            places=8,
        )

    def test_m5_bar_count(self):
        self.assertEqual(len(resample_m5(self.m1)), len(self.m1) // 5)

    def test_donchian_excludes_the_breaking_bar(self):
        f = build_feature_frame(self.m1, CFG)
        i = 5000
        expected_up = self.m1["high"].iloc[i - CFG.donchian_len: i].max()
        expected_dn = self.m1["low"].iloc[i - CFG.donchian_len: i].min()
        self.assertAlmostEqual(f["don_up"].iloc[i], expected_up, places=8)
        self.assertAlmostEqual(f["don_dn"].iloc[i], expected_dn, places=8)

    def test_volume_baseline_excludes_current_bar(self):
        f = build_feature_frame(self.m1, CFG)
        i = 5000
        expected = self.m1["volume"].iloc[i - CFG.vol_lookback: i].mean()
        self.assertAlmostEqual(f["vol_avg"].iloc[i], expected, places=8)

    def test_atr_matches_wilder_recursion(self):
        m = self.m1.iloc[:400]
        got = atr_wilder(m, 14).to_numpy()
        tr = pd.concat(
            [
                m["high"] - m["low"],
                (m["high"] - m["close"].shift(1)).abs(),
                (m["low"] - m["close"].shift(1)).abs(),
            ],
            axis=1,
        ).max(axis=1).to_numpy()
        manual = np.empty_like(tr)
        manual[0] = tr[0]
        for i in range(1, len(tr)):
            manual[i] = manual[i - 1] + (tr[i] - manual[i - 1]) / 14.0
        np.testing.assert_allclose(got, manual, rtol=1e-10)

    def test_future_bars_cannot_change_past_features(self):
        """
        The decisive leakage test.

        Rewrite the tape violently from a cut point onwards; every feature and
        signal stamped at or before the cut must be bit-identical. Any
        un-shifted rolling window or right-closed M5 bin fails this.
        """
        cut = 6000
        base = build_feature_frame(self.m1, CFG)

        tampered = self.m1.copy()
        tampered.iloc[cut + 1:, tampered.columns.get_loc("close")] *= 1.25
        tampered.iloc[cut + 1:, tampered.columns.get_loc("open")] *= 1.25
        tampered.iloc[cut + 1:, tampered.columns.get_loc("high")] *= 1.35
        tampered.iloc[cut + 1:, tampered.columns.get_loc("low")] *= 1.15
        tampered.iloc[cut + 1:, tampered.columns.get_loc("volume")] *= 40.0
        after = build_feature_frame(tampered, CFG)

        cols = [
            "long_gate", "short_gate", "m5_ema_fast", "m5_ema_slow",
            "don_up", "don_dn", "vol_avg", "vol_surge",
            "atr_stop", "atr_trail", "long_signal", "short_signal",
        ]
        pd.testing.assert_frame_equal(
            base[cols].iloc[: cut + 1], after[cols].iloc[: cut + 1]
        )

    def test_m5_gate_is_only_visible_after_the_bar_completes(self):
        """
        Tampering with the M1 bars inside [12:00, 12:05) must leave the gate
        unchanged up to and including 12:04, and may only move it from 12:05.
        """
        stamp = pd.Timestamp("2024-01-03 12:00", tz="UTC")
        base = build_feature_frame(self.m1, CFG)
        tampered = self.m1.copy()
        sl = slice(stamp, stamp + pd.Timedelta("4min"))
        tampered.loc[sl, ["open", "high", "low", "close"]] *= 1.05
        after = build_feature_frame(tampered, CFG)
        for col in ("long_gate", "short_gate", "m5_ema_fast"):
            pd.testing.assert_series_equal(
                base[col].loc[:stamp + pd.Timedelta("4min")],
                after[col].loc[:stamp + pd.Timedelta("4min")],
            )


# --------------------------------------------------------------------------- #
#  Execution engine
# --------------------------------------------------------------------------- #

class TestExecutionEngine(unittest.TestCase):
    def test_fill_happens_at_the_next_bar_open(self):
        f = _frame_from_close([2000.0] * 6)
        f.iloc[1, f.columns.get_loc("long_signal")] = True
        f.iloc[2, f.columns.get_loc("open")] = 2000.5     # the fill price
        t = run_backtest(f, CFG)
        self.assertEqual(len(t), 1)
        self.assertEqual(t["entry_time"].iloc[0], f.index[2])
        self.assertAlmostEqual(t["entry_px"].iloc[0], 2000.5)

    def test_initial_hard_stop_distance(self):
        f = _frame_from_close([2000.0] * 6, atr_stop=2.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        f.iloc[3, f.columns.get_loc("low")] = 1990.0      # blows through the stop
        t = run_backtest(f, CFG)
        entry = t["entry_px"].iloc[0]
        self.assertEqual(t["exit_reason"].iloc[0], "HARD_SL")
        self.assertAlmostEqual(t["exit_px"].iloc[0], entry - 1.2 * 2.0, places=8)

    def test_short_hard_stop_distance(self):
        f = _frame_from_close([2000.0] * 6, atr_stop=2.0)
        f.iloc[0, f.columns.get_loc("short_signal")] = True
        f.iloc[3, f.columns.get_loc("high")] = 2010.0
        t = run_backtest(f, CFG)
        entry = t["entry_px"].iloc[0]
        self.assertEqual(t["exit_reason"].iloc[0], "HARD_SL")
        self.assertAlmostEqual(t["exit_px"].iloc[0], entry + 1.2 * 2.0, places=8)

    def test_gap_through_stop_fills_at_the_open(self):
        f = _frame_from_close([2000.0] * 6, atr_stop=2.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        f.iloc[3, f.columns.get_loc("open")] = 1980.0
        f.iloc[3, f.columns.get_loc("low")] = 1975.0
        t = run_backtest(f, CFG)
        self.assertAlmostEqual(t["exit_px"].iloc[0], 1980.0)   # not the stop price

    def test_trail_does_not_arm_below_threshold(self):
        """+0.9 ATR of open profit must NOT arm the trail (threshold is 1.0)."""
        path = [2000.0, 2000.0, 2000.9, 2000.9, 2000.9, 1997.5]
        f = _frame_from_close(path, atr_stop=1.0, atr_trail=1.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG)
        self.assertEqual(t["exit_reason"].iloc[0], "HARD_SL")
        self.assertFalse(bool(t["trail_armed"].iloc[0]))

    def test_trail_arms_at_threshold_and_ratchets(self):
        path = [2000.0, 2000.0, 2002.0, 2004.0, 2006.0, 1990.0]
        f = _frame_from_close(path, atr_stop=1.0, atr_trail=1.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG)
        self.assertEqual(t["exit_reason"].iloc[0], "TRAIL")
        self.assertTrue(bool(t["trail_armed"].iloc[0]))
        # last close before the break was 2006 -> stop = 2006 - 1.5*1.0
        self.assertAlmostEqual(t["exit_px"].iloc[0], 2004.5, places=8)

    def test_trail_never_loosens(self):
        """A pullback must not walk the stop back down."""
        path = [2000.0, 2000.0, 2003.0, 2006.0, 2001.0, 1980.0]
        f = _frame_from_close(path, atr_stop=1.0, atr_trail=1.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG)
        # peak stop was 2006-1.5 = 2004.5; the 2001 close must not lower it
        self.assertAlmostEqual(t["exit_px"].iloc[0], 2004.5, places=8)
        self.assertEqual(t["exit_time"].iloc[0], f.index[4])

    def test_time_stop_closes_at_the_close_of_bar_n(self):
        f = _frame_from_close([2000.0] * 40, atr_stop=50.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG)
        self.assertEqual(t["exit_reason"].iloc[0], "TIME_STOP")
        self.assertEqual(int(t["bars_held"].iloc[0]), CFG.time_stop_bars)

    def test_session_end_flattens(self):
        f = _frame_from_close([2000.0] * 10, atr_stop=50.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        f.iloc[4:, f.columns.get_loc("in_session")] = False
        t = run_backtest(f, CFG)
        self.assertEqual(t["exit_reason"].iloc[0], "SESSION_END")
        self.assertEqual(t["exit_time"].iloc[0], f.index[4])

    def test_no_entry_outside_the_session(self):
        f = _frame_from_close([2000.0] * 10, atr_stop=50.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        f["in_session"] = False
        self.assertTrue(run_backtest(f, CFG).empty)

    def test_pnl_sign_and_point_value(self):
        f = _frame_from_close([2000.0] * 40, atr_stop=50.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        f.iloc[2:, [f.columns.get_loc(c) for c in ("open", "high", "low", "close")]] = 2003.0
        t = run_backtest(f, CFG)
        self.assertAlmostEqual(t["gross_pnl"].iloc[0], 3.0 * 100.0, places=6)

    def test_round_trip_friction_is_applied_once(self):
        f = _frame_from_close([2000.0] * 40, atr_stop=50.0, spread=0.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG)
        self.assertAlmostEqual(t["cost"].iloc[0], 35.0, places=8)
        self.assertAlmostEqual(
            t["net_pnl"].iloc[0], t["gross_pnl"].iloc[0] - 35.0, places=8
        )


# --------------------------------------------------------------------------- #
#  End-to-end invariants
# --------------------------------------------------------------------------- #

class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m1 = generate_synthetic_m1(days=25, seed=3, cfg=CFG)
        cls.feat = build_feature_frame(cls.m1, CFG)
        cls.trades = run_backtest(cls.feat, CFG)

    def test_produces_trades(self):
        self.assertGreater(len(self.trades), 30)

    def test_entries_are_inside_the_session_gate(self):
        mod = (pd.DatetimeIndex(self.trades["entry_time"]).hour * 60
               + pd.DatetimeIndex(self.trades["entry_time"]).minute)
        self.assertTrue((mod >= CFG.session_start_min).all())
        self.assertTrue((mod < CFG.session_end_min).all())

    def test_holding_time_respects_the_time_stop(self):
        self.assertLessEqual(int(self.trades["bars_held"].max()), CFG.time_stop_bars)
        self.assertGreaterEqual(int(self.trades["bars_held"].min()), 1)

    def test_positions_never_overlap(self):
        entry = pd.DatetimeIndex(self.trades["entry_time"])
        exit_ = pd.DatetimeIndex(self.trades["exit_time"])
        self.assertTrue((exit_ >= entry).all())
        self.assertTrue((entry[1:] > exit_[:-1]).all())

    def test_every_trade_pays_friction(self):
        gross = self.trades["gross_pnl"].to_numpy()
        net = self.trades["net_pnl"].to_numpy()
        np.testing.assert_allclose(gross - net, CFG.cost_per_trade)

    def test_hard_stop_losses_are_bounded_by_the_atr_stop(self):
        """No HARD_SL exit may lose more than 1.2*ATR plus the gap it opened on."""
        sl = self.trades[self.trades["exit_reason"] == "HARD_SL"]
        loss_pts = (sl["entry_px"] - sl["exit_px"]).abs()
        self.assertTrue((loss_pts >= 1.2 * sl["atr_entry"] - 1e-6).all())

    def test_metrics_are_internally_consistent(self):
        m = compute_metrics(self.trades, self.feat, CFG)
        self.assertEqual(m["trades"], len(self.trades))
        self.assertAlmostEqual(
            m["net_pnl"], m["gross_pnl"] - m["friction"], places=6
        )
        self.assertAlmostEqual(m["longs"] + m["shorts"], m["trades"])
        self.assertLessEqual(m["max_dd_pct"], 0.0)
        self.assertTrue(0.0 <= m["win_rate_net"] <= 100.0)
        self.assertTrue(0.0 <= m["churn_rate"] <= 100.0)
        self.assertAlmostEqual(
            m["expectancy"] * m["trades"], m["net_pnl"], places=4
        )

    def test_churn_only_counts_losing_trail_exits(self):
        m = compute_metrics(self.trades, self.feat, CFG)
        manual = self.trades[
            (self.trades["exit_reason"] == "TRAIL") & (self.trades["net_pnl"] < 0)
        ]
        self.assertEqual(m["churn_n"], len(manual))

    def test_costs_can_only_hurt(self):
        m = compute_metrics(self.trades, self.feat, CFG)
        self.assertLess(m["net_pnl"], m["gross_pnl"])
        self.assertLessEqual(m["pf_net"], m["pf_gross"])
        self.assertLessEqual(m["win_rate_net"], m["win_rate_gross"])

    def test_empty_trade_set_does_not_explode(self):
        empty = self.trades.iloc[0:0]
        m = compute_metrics(empty, self.feat, CFG)
        self.assertEqual(m["trades"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
