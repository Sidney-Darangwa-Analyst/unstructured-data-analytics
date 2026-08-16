"""
Validation suite for the CRT + TBS research harness.

Same priorities as the H_GS1 suite -- leakage and cost realism first -- plus
pattern-definition tests, because the whole study is only as trustworthy as the
claim that `detect_crt` implements the pattern it says it does.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backtester import Config, generate_synthetic_m1, resample_ohlc  # noqa: E402
from crt_tbs import (  # noqa: E402
    CrtConfig,
    build_features,
    build_grid,
    detect_crt,
    edge_stats,
    expected_max_t,
    null_random_entry,
    null_rotated_crt,
    run_backtest,
    summarise,
)

CFG = Config()
# permissive config for pure pattern-logic tests: no size-band filtering
LOOSE = CrtConfig(min_sweep_atr=0.0, min_range_atr=0.0, max_sweep_atr=1e9)


def _htf(bars) -> pd.DataFrame:
    """Build an HTF frame from (open, high, low, close) tuples."""
    idx = pd.date_range("2024-01-02 00:00", periods=len(bars), freq="1h", tz="UTC")
    return pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)


def _exec_frame(bars, c1_high, c1_low, sweep_low=None, sweep_high=None,
                atr=1.0, hold_h=2):
    """Hand-built LTF execution frame with the CRT context pinned."""
    idx = pd.date_range("2024-01-02 10:00", periods=len(bars), freq="5min", tz="UTC")
    f = pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)
    f["atr"] = atr
    f["sweep_low"] = f["low"] if sweep_low is None else sweep_low
    f["sweep_high"] = f["high"] if sweep_high is None else sweep_high
    f["c1_high"], f["c1_low"] = c1_high, c1_low
    f["c3_end"] = idx[0] + pd.Timedelta(hours=hold_h)
    f["long_signal"] = False
    f["short_signal"] = False
    f["in_session"] = True
    return f


# --------------------------------------------------------------------------- #
#  CRT pattern definition
# --------------------------------------------------------------------------- #

class TestCrtDetection(unittest.TestCase):
    def test_bullish_crt_sweep_low_and_close_back_inside(self):
        # C1 range [100, 110]; C2 pokes to 98 but closes at 105 -> bullish CRT
        h = _htf([(100, 110, 100, 105),
                  (105, 106, 98, 105),
                  (105, 108, 104, 107)])
        c = detect_crt(h, LOOSE)
        self.assertTrue(bool(c["crt_bull"].iloc[1]))
        self.assertFalse(bool(c["crt_bear"].iloc[1]))
        self.assertAlmostEqual(c["c1_high"].iloc[1], 110.0)
        self.assertAlmostEqual(c["c1_low"].iloc[1], 100.0)

    def test_bearish_crt_sweep_high_and_close_back_inside(self):
        h = _htf([(100, 110, 100, 105),
                  (105, 113, 104, 106),
                  (106, 107, 101, 102)])
        c = detect_crt(h, LOOSE)
        self.assertTrue(bool(c["crt_bear"].iloc[1]))
        self.assertFalse(bool(c["crt_bull"].iloc[1]))

    def test_sweep_that_closes_outside_is_not_a_crt(self):
        """A genuine breakout is the opposite of the pattern, not an instance."""
        h = _htf([(100, 110, 100, 105),
                  (105, 106, 96, 97),      # swept low AND closed below it
                  (97, 98, 95, 96)])
        c = detect_crt(h, LOOSE)
        self.assertFalse(bool(c["crt_bull"].iloc[1]))

    def test_no_sweep_is_not_a_crt(self):
        h = _htf([(100, 110, 100, 105),
                  (105, 108, 102, 106),    # entirely inside C1
                  (106, 107, 105, 106)])
        c = detect_crt(h, LOOSE)
        self.assertFalse(bool(c["crt_bull"].iloc[1]))
        self.assertFalse(bool(c["crt_bear"].iloc[1]))

    def test_double_sweep_gives_no_directional_read(self):
        h = _htf([(100, 110, 100, 105),
                  (105, 112, 98, 105),     # took both sides
                  (105, 106, 104, 105)])
        c = detect_crt(h, LOOSE)
        self.assertFalse(bool(c["crt_bull"].iloc[1]))
        self.assertFalse(bool(c["crt_bear"].iloc[1]))

    def test_min_sweep_band_rejects_a_trivial_poke(self):
        h = _htf([(100, 110, 100, 105),
                  (105, 106, 99.999, 105),
                  (105, 108, 104, 107)])
        strict = replace(LOOSE, min_sweep_atr=0.5)
        self.assertFalse(bool(detect_crt(h, strict)["crt_bull"].iloc[1]))

    def test_close_half_filter(self):
        """C2 closing in the near half must fail `require_close_half`."""
        h = _htf([(100, 110, 100, 105),
                  (105, 106, 98, 101),     # closes at 101, below the 105 mid
                  (101, 108, 100, 107)])
        self.assertTrue(bool(detect_crt(h, LOOSE)["crt_bull"].iloc[1]))
        picky = replace(LOOSE, require_close_half=True)
        self.assertFalse(bool(detect_crt(h, picky)["crt_bull"].iloc[1]))

    def test_availability_is_c2_close_not_c2_open(self):
        h = _htf([(100, 110, 100, 105), (105, 106, 98, 105), (105, 108, 104, 107)])
        c = detect_crt(h, LOOSE)
        self.assertEqual(c["avail"].iloc[1], h.index[1] + pd.Timedelta("1h"))
        self.assertEqual(c["avail"].iloc[1], h.index[2])       # == C3's open

    def test_hold_candles_sets_the_expiry(self):
        h = _htf([(100, 110, 100, 105), (105, 106, 98, 105), (105, 108, 104, 107)])
        c1 = detect_crt(h, LOOSE)
        c2 = detect_crt(h, replace(LOOSE, hold_candles=2))
        self.assertEqual(c1["c3_end"].iloc[1], h.index[1] + pd.Timedelta("2h"))
        self.assertEqual(c2["c3_end"].iloc[1], h.index[1] + pd.Timedelta("3h"))


# --------------------------------------------------------------------------- #
#  Leakage containment
# --------------------------------------------------------------------------- #

class TestLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m1 = generate_synthetic_m1(days=12, seed=9, cfg=CFG)
        cls.ccfg = CrtConfig()

    def test_future_bars_cannot_change_past_features(self):
        cut = 1500                                   # index on the LTF clock
        base = build_features(self.m1, self.ccfg)
        cut_ts = base.index[cut]

        # Tamper from the START of the NEXT LTF bar. Anything later inside the
        # cut bar's own [t, t+ltf) window is legitimately part of that bar.
        tampered = self.m1.copy()
        mask = tampered.index >= cut_ts + pd.Timedelta(self.ccfg.ltf)
        for col, mult in (("open", 1.3), ("high", 1.4), ("low", 1.2),
                          ("close", 1.3), ("volume", 25.0)):
            tampered.loc[mask, col] *= mult
        after = build_features(tampered, self.ccfg)

        cols = ["crt_bull", "crt_bear", "c1_high", "c1_low", "tbs_long",
                "tbs_short", "sweep_low", "sweep_high", "atr",
                "long_signal", "short_signal"]
        pd.testing.assert_frame_equal(base[cols].loc[:cut_ts],
                                      after[cols].loc[:cut_ts])

    def test_crt_context_is_invisible_until_c2_closes(self):
        """
        Tamper only with the M1 bars inside one HTF candle. The CRT context on
        the LTF must be unchanged right up to that candle's close.
        """
        ccfg = self.ccfg
        base = build_features(self.m1, ccfg)
        start = pd.Timestamp("2024-01-03 10:00", tz="UTC")
        end = start + ccfg.htf_delta
        tampered = self.m1.copy()
        sl = (tampered.index >= start) & (tampered.index < end)
        tampered.loc[sl, ["open", "high", "low", "close"]] *= 1.04
        after = build_features(tampered, ccfg)
        for col in ("crt_bull", "crt_bear", "c1_high", "c1_low"):
            pd.testing.assert_series_equal(base[col].loc[:end - pd.Timedelta("5min")],
                                           after[col].loc[:end - pd.Timedelta("5min")])

    def test_signals_only_fire_inside_a_live_c3_window(self):
        f = build_features(self.m1, self.ccfg)
        sig = f[f["long_signal"] | f["short_signal"]]
        self.assertGreater(len(sig), 0)
        self.assertTrue((sig.index < pd.DatetimeIndex(sig["c3_end"])).all())

    def test_tbs_uses_only_prior_bars_for_the_reference_extreme(self):
        f = build_features(self.m1, self.ccfg)
        n = self.ccfg.tbs_lookback
        i = 900
        # bar A window ends two bars back (shift(1) twice: sweep bar, reclaim bar)
        ref_low = f["low"].iloc[i - n - 1: i - 1].min()
        swept = f["low"].iloc[i - 1] < ref_low
        reclaimed = f["close"].iloc[i] > ref_low
        body = f["close"].iloc[i] > f["open"].iloc[i]
        self.assertEqual(bool(f["tbs_long"].iloc[i]), bool(swept and reclaimed and body))


# --------------------------------------------------------------------------- #
#  Execution engine
# --------------------------------------------------------------------------- #

class TestExecution(unittest.TestCase):
    def test_entry_at_next_open_with_stop_below_the_sweep(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100)],
            c1_high=110, c1_low=90, sweep_low=98.0, atr=1.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(len(t), 1)
        self.assertAlmostEqual(t["entry_px"].iloc[0], 100.0)
        # stop = sweep_low - 0.25 * ATR
        self.assertAlmostEqual(t["stop_px"].iloc[0], 98.0 - 0.25)
        self.assertAlmostEqual(t["target_px"].iloc[0], 110.0)

    def test_target_is_the_opposite_extreme_of_c1(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 111, 99, 110)],
            c1_high=110, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(t["exit_reason"].iloc[0], "TARGET")
        self.assertAlmostEqual(t["exit_px"].iloc[0], 110.0)

    def test_stop_wins_when_a_bar_spans_both_levels(self):
        """Path within a bar is unknowable, so the pessimistic read must apply."""
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 115, 90, 110)],
            c1_high=110, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(t["exit_reason"].iloc[0], "STOP")

    def test_gap_below_the_stop_fills_at_the_open(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (90, 91, 89, 90)],
            c1_high=110, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertAlmostEqual(t["exit_px"].iloc[0], 90.0)

    def test_thesis_expires_at_c3_close(self):
        bars = [(100, 101, 99, 100)] * 40
        f = _exec_frame(bars, c1_high=110, c1_low=90, sweep_low=98.0, hold_h=1)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(t["exit_reason"].iloc[0], "C3_EXPIRY")
        self.assertEqual(t["exit_time"].iloc[0], f.index[0] + pd.Timedelta(hours=1))

    def test_one_trade_per_thesis(self):
        bars = [(100, 101, 99, 100)] * 30
        f = _exec_frame(bars, c1_high=110, c1_low=90, sweep_low=98.0, hold_h=2)
        # fire the trigger repeatedly inside the same C3 window
        for j in (0, 5, 10, 15):
            f.iloc[j, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(len(t), 1)

    def test_setup_with_target_already_breached_is_skipped(self):
        """If price is already past the C1 extreme there is no thesis left."""
        f = _exec_frame(
            [(112, 113, 111, 112)] * 5, c1_high=110, c1_low=90, sweep_low=108.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        self.assertTrue(run_backtest(f, CFG, CrtConfig()).empty)

    def test_min_rr_filter_rejects_poor_geometry(self):
        # entry 100, stop 98-0.25 => risk 2.25; target 101 => reward 1 => RR 0.44
        f = _exec_frame(
            [(100, 101, 99, 100)] * 5, c1_high=101, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        self.assertTrue(run_backtest(f, CFG, CrtConfig(min_rr=0.5)).empty)
        self.assertFalse(run_backtest(f, CFG, CrtConfig(min_rr=0.1)).empty)

    def test_r_multiple_target_mode(self):
        f = _exec_frame(
            [(100, 101, 99, 100)] * 5, c1_high=200, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        c = CrtConfig(target_mode="r_multiple", target_r=2.0)
        t = run_backtest(f, CFG, c)
        risk = 100.0 - (98.0 - 0.25)
        self.assertAlmostEqual(t["target_px"].iloc[0], 100.0 + 2.0 * risk)

    def test_short_side_mirrors(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 89, 90)],
            c1_high=110, c1_low=90, sweep_high=102.0)
        f.iloc[0, f.columns.get_loc("short_signal")] = True
        t = run_backtest(f, CFG, CrtConfig())
        self.assertEqual(t["side"].iloc[0], "SHORT")
        self.assertAlmostEqual(t["stop_px"].iloc[0], 102.0 + 0.25)
        self.assertEqual(t["exit_reason"].iloc[0], "TARGET")
        self.assertAlmostEqual(t["exit_px"].iloc[0], 90.0)

    def test_r_accounting(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 111, 99, 110)],
            c1_high=110, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig()).iloc[0]
        risk_pts = 100.0 - 97.75
        self.assertAlmostEqual(t["risk_usd"], risk_pts * 100.0, places=6)
        self.assertAlmostEqual(t["gross_pnl"], 10.0 * 100.0, places=6)
        self.assertAlmostEqual(t["net_pnl"], t["gross_pnl"] - 35.0, places=6)
        self.assertAlmostEqual(t["gross_r"], t["gross_pnl"] / t["risk_usd"], places=9)
        self.assertAlmostEqual(t["net_r"], t["net_pnl"] / t["risk_usd"], places=9)

    def test_stop_exit_loses_about_one_r(self):
        f = _exec_frame(
            [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 97, 98)],
            c1_high=110, c1_low=90, sweep_low=98.0)
        f.iloc[0, f.columns.get_loc("long_signal")] = True
        t = run_backtest(f, CFG, CrtConfig()).iloc[0]
        self.assertEqual(t["exit_reason"], "STOP")
        self.assertAlmostEqual(t["gross_r"], -1.0, places=9)
        self.assertLess(t["net_r"], -1.0)          # friction on top of the stop


# --------------------------------------------------------------------------- #
#  Nulls, statistics, end-to-end
# --------------------------------------------------------------------------- #

class TestNullsAndStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m1 = generate_synthetic_m1(days=40, seed=21, cfg=CFG)
        cls.ccfg = CrtConfig()
        cls.f = build_features(cls.m1, cls.ccfg)
        cls.trades = run_backtest(cls.f, CFG, cls.ccfg)

    def test_end_to_end_produces_trades(self):
        self.assertGreater(len(self.trades), 10)

    def test_positions_never_overlap(self):
        e = pd.DatetimeIndex(self.trades["entry_time"])
        x = pd.DatetimeIndex(self.trades["exit_time"])
        self.assertTrue((x >= e).all())
        self.assertTrue((e[1:] > x[:-1]).all())

    def test_every_trade_pays_friction_once(self):
        d = self.trades["gross_pnl"] - self.trades["net_pnl"]
        np.testing.assert_allclose(d.to_numpy(), CFG.cost_per_trade)

    def test_trades_respect_their_expiry(self):
        self.assertTrue((pd.DatetimeIndex(self.trades["entry_time"])
                         < pd.DatetimeIndex(self.trades["exit_time"])
                         + pd.Timedelta("5min")).all())

    def test_random_null_preserves_signal_counts(self):
        n = null_random_entry(self.f, 7)
        self.assertEqual(int(n["long_signal"].sum()), int(self.f["long_signal"].sum()))
        self.assertEqual(int(n["short_signal"].sum()), int(self.f["short_signal"].sum()))

    def test_rotated_null_preserves_crt_frequency(self):
        n = null_rotated_crt(self.f, 500)
        self.assertEqual(int(n["crt_bull"].sum()), int(self.f["crt_bull"].sum()))
        self.assertEqual(int(n["crt_bear"].sum()), int(self.f["crt_bear"].sum()))
        # ... but must not reproduce the same signals
        self.assertNotEqual(int(n["long_signal"].sum()),
                            int(self.f["long_signal"].sum()))

    def test_edge_stats_are_consistent(self):
        s = edge_stats(self.trades, 500, 3)
        r = self.trades["net_r"].dropna()
        self.assertEqual(s["n"], len(r))
        self.assertAlmostEqual(s["mean_r"], r.mean(), places=9)
        self.assertLessEqual(s["ci_lo"], s["mean_r"])
        self.assertGreaterEqual(s["ci_hi"], s["mean_r"])

    def test_bootstrap_ci_is_reproducible(self):
        a = edge_stats(self.trades, 500, 3)
        b = edge_stats(self.trades, 500, 3)
        self.assertEqual(a["ci_lo"], b["ci_lo"])
        self.assertEqual(a["ci_hi"], b["ci_hi"])

    def test_summarise_is_internally_consistent(self):
        s = summarise(self.trades, CFG)
        self.assertAlmostEqual(s["net_pnl"], s["gross_pnl"] - s["friction"], places=6)
        self.assertEqual(s["longs"] + s["shorts"], s["trades"])
        self.assertLessEqual(s["pf_net"], s["pf_gross"])

    def test_expected_max_t_grows_with_the_number_of_tests(self):
        """The selection-bias bar must rise as the grid gets bigger."""
        self.assertLess(expected_max_t(1, 4000, 1), expected_max_t(10, 4000, 1))
        self.assertLess(expected_max_t(10, 4000, 1), expected_max_t(100, 4000, 1))
        self.assertGreater(expected_max_t(24, 8000, 1), 1.5)

    def test_grid_is_well_formed(self):
        g = build_grid(self.ccfg)
        self.assertEqual(len(g), 24)
        self.assertEqual(len({label for label, _ in g}), 24)

    def test_empty_inputs_do_not_explode(self):
        self.assertEqual(edge_stats(self.trades.iloc[0:0], 100, 1)["n"], 0)
        self.assertEqual(summarise(self.trades.iloc[0:0], CFG)["trades"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
