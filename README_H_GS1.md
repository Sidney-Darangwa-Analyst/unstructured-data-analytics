# H_GS1 — XAUUSD M1 Trend-Following Scalper (R&D Backtester)

Vectorised / event-driven hybrid backtesting framework for a high-frequency
spot gold scalper. Indicators and triggers are computed vectorised over the full
history; the position lifecycle (hard stop → trail arming → ratcheting trail →
time stop) is resolved event-driven, bar by bar.

```
src/backtester.py         engine: data generator, indicators, execution, analytics
tests/test_backtester.py  35 tests, weighted towards look-ahead and cost realism
data/                     run artefacts (report + trade blotter; price CSVs gitignored)
```

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python src/backtester.py                        # 90-day run + report
.venv/bin/python src/backtester.py --days 90 --sweep 12   # + robustness sweep
.venv/bin/python -m unittest discover -s tests -v         # validation suite
```

| flag | default | meaning |
|---|---|---|
| `--days` | 90 | synthetic weekdays (129,600 M1 bars) |
| `--seed` | 42 | RNG seed — runs are fully reproducible |
| `--lots` | 1.0 | position size (1.0 lot = 100 oz) |
| `--cost` | 0.35 | round-trip friction per oz |
| `--trend` | 0.06 | per-bar drift in σ units inside a trending regime |
| `--sweep` | 0 | N independent tapes, live vs randomised-entry null |

## Specification

| Block | Rule |
|---|---|
| Session gate | 12:00 ≤ t < 17:00 UTC (London/NY overlap) |
| Regime (M5) | long: EMA21 > EMA200 ∧ slope(EMA21) > 0; short: mirrored |
| Trigger (M1) | close breaks Donchian(10) ∧ volume > 1.5 × SMA_vol(20) |
| Hard SL | entry ± 1.2 × ATR(14) |
| Trail arming | requires +1.0 × ATR(14) of open profit |
| Trail step | close ∓ 1.5 × ATR(5), ratchet only |
| Time stop | flat at market after 15 M1 bars |
| Friction | $0.35/oz round trip = **$35.00 per 1.0 lot** |

## Look-ahead controls

1. **M5 join.** Bars are built `closed='left', label='left'`, then re-stamped to
   their *bin-end* before the M1 join. The bar covering `[12:00, 12:05)` becomes
   visible at 12:05 — the instant it is genuinely complete.
2. **Channels.** Donchian and the volume baseline are `.shift(1)`-ed, so a bar
   can never be part of the channel it must break.
3. **Fills.** A signal formed on the close of bar *t* fills at the **open** of
   bar *t+1*.
4. **Stops.** Levels applied during bar *i* were fixed on the close of bar *i-1*.
5. **Intrabar order.** Stop-out is tested *before* the trail advances, so a bar
   that both stops out and would have extended the trail books as a stop.
   Bars that open beyond the stop fill at the open, not the stop price.

The suite's decisive test rewrites the tape violently from a cut point onward
and asserts every feature at or before the cut is bit-identical.

## Assumptions worth knowing

- **Synthetic data.** No vendor tick history was available, so the tape is
  generated: 3-state Markov drift regimes, AR(1) stochastic vol with Poisson
  news spikes, intraday seasonality, and coherent OHLC walked as 12 sub-ticks
  per bar. `--trend` is the honest knob — it sets how much momentum exists to
  harvest. Results are a property of the generator as much as the strategy.
- Fixed 1.0 lot, no compounding, no position sizing model (unspecified).
- Friction is a single lump round-trip debit; no separate bid/ask book.
- Positions are flattened at 17:00 UTC rather than carried past the gate.
- One position at a time; a bar that carries a position never opens a new one.
