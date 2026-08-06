"""
H_GS1 — Gold (XAUUSD) high-frequency trend-following scalper research engine.

Modules
-------
``config``      Strategy parameters and the execution cost model.
``broker``      Real broker cost presets (Exness Standard / Raw Spread / Zero).
``data``        Synthetic XAUUSD M1 OHLCV generator and CSV loader.
``indicators``  Vectorised EMA / Wilder ATR / Donchian / rolling volume.
``features``    M1 -> M5 resampling, regime gate, entry triggers (lookahead-safe).
``engine``      Bar-by-bar state machine handling trailing stops and time stops.
``metrics``     Performance analytics, including the churn-rate diagnostic.
``frontier``    Holding-period viability maths: cost vs. available price travel.
``selftest``    Invariant checks for the indicators and the execution engine.

Quick start
-----------
::

    from hgs1 import BacktestConfig, HGS1Backtester, generate_synthetic_m1

    m1 = generate_synthetic_m1(n_bars=10_000, seed=7)
    result = HGS1Backtester(BacktestConfig()).run(m1)
    print(result.report())
"""

from .broker import PRESETS, BrokerPreset, comparison_table, get_preset
from .config import BacktestConfig, CostModel, StrategyConfig
from .data import SyntheticDataParams, generate_synthetic_m1, load_m1_csv
from .engine import BacktestResult, HGS1Backtester, Trade
from .features import FeatureEngine, FeatureSet
from .frontier import (
    breakeven_win_rate,
    bracket_report,
    frontier_report,
    minimum_viable_horizon,
    sigma_from_atr,
    trades_to_distinguish,
)
from .metrics import PerformanceAnalytics

__all__ = [
    "PRESETS",
    "BacktestConfig",
    "BacktestResult",
    "BrokerPreset",
    "CostModel",
    "FeatureEngine",
    "FeatureSet",
    "HGS1Backtester",
    "PerformanceAnalytics",
    "StrategyConfig",
    "SyntheticDataParams",
    "Trade",
    "bracket_report",
    "breakeven_win_rate",
    "comparison_table",
    "frontier_report",
    "generate_synthetic_m1",
    "get_preset",
    "load_m1_csv",
    "minimum_viable_horizon",
    "sigma_from_atr",
    "trades_to_distinguish",
]

__version__ = "0.1.0"
