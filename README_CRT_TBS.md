# CRT + TBS — Candle Range Theory / Three Bar Setup (R&D Harness)

Two-timeframe liquidity-sweep model for spot gold. **HTF (H1) Candle Range
Theory** supplies direction and levels; **LTF (M5) Three Bar Setup** supplies
entry timing.

```
src/crt_tbs.py            detection, execution, null models, statistics, sweep
tests/test_crt_tbs.py     37 tests (72 across the repo)
data/crt_tbs_report.txt   last run
```

## Pattern definitions implemented

Every threshold is a `CrtConfig` field — a different house definition is a
parameter change, not a rewrite.

**CRT** — three HTF candles:

| | |
|---|---|
| **C1** | the *range* candle; defines `[C1.low, C1.high]` |
| **C2** | *manipulation* — trades beyond one C1 extreme (sweeping resting liquidity) but **closes back inside** C1 |
| **C3** | *distribution* — the traded window; price is expected to expand toward C1's opposite extreme |

```
bullish : C2.low  < C1.low  ∧ C2.close > C1.low   → long during C3
bearish : C2.high > C1.high ∧ C2.close < C1.high  → short during C3
```

Confirmed at C2's close, which *is* C3's open — nothing about C3 is used to
detect it.

**TBS** — the same sweep-and-reclaim logic on the LTF, used only to time an
entry in the direction CRT already chose: bar A sets the prior
`tbs_lookback`-bar extreme, bar B sweeps it, bar C closes back inside → entry
at the next open.

**Management** — stop beyond the LTF sweep extreme + `0.25 × ATR`; target at
C1's opposite extreme; flat at C3 close (`hold_candles` extends this).

## Quick start

```bash
.venv/bin/python src/crt_tbs.py                      # full run + null models
.venv/bin/python src/crt_tbs.py --sweep              # + 24-config grid
.venv/bin/python src/crt_tbs.py --csv data/real.csv  # real M1 data
.venv/bin/python -m unittest discover -s tests -v
```

| flag | default | meaning |
|---|---|---|
| `--days` / `--seed` | 250 / 42 | synthetic tape size and RNG seed |
| `--csv` | — | real M1 OHLCV; **preferred over synthetic when present** |
| `--htf` / `--ltf` | `1h` / `5min` | CRT and execution timeframes |
| `--target` | `c1_opposite` | or `r_multiple` (`target_r`, default 2.0) |
| `--cost` | 0.35 | round-trip friction per oz |
| `--boot` | 4000 | bootstrap resamples |
| `--sweep` | off | parameter grid + selection-bias check |

## Why this harness leads with statistics, not P&L

The prior study (H_GS1) established that on generated data a headline P&L is
mostly a readout of the generator's drift. So this module is built around
discrimination, not profit:

- **The synthetic tape contains no engineered CRT structure**, making it a true
  null. Any edge measured on it is the pattern reading its own noise.
- **Two matched null models.** `null_random_entry` preserves trade count and
  direction mix but randomises placement. `null_rotated_crt` preserves CRT
  frequency and C3 window length but destroys the *alignment* between the HTF
  thesis and the tape — isolating whether CRT's directional read carries
  information as opposed to the trade geometry doing the work.
- **Selection-bias bar.** `--sweep` reports `E[max t]` over k independent null
  tests alongside the best config's naive t. A grid search that does not clear
  that bar found noise.
- **Everything in R**, not dollars — R-multiples are invariant to position size
  and to the generator's volatility calibration, which dollar P&L is not.

## Look-ahead controls

1. HTF bars are `closed='left', label='left'`, then re-stamped to bin-end
   before joining the LTF clock (`bin_end_stamp`).
2. A CRT becomes visible at C2's close and expires at C3's close; signals are
   masked to that live window.
3. The TBS reference extreme is `rolling(n).min().shift(1).shift(1)` — bar A's
   window excludes both the sweep bar and the reclaim bar.
4. Signals fill at the **next** LTF open.
5. When a bar spans both stop and target, the **stop** books — intrabar path is
   unknowable.

The suite's decisive test rewrites the tape from a cut point and asserts every
prior feature is bit-identical; a second test tampers inside a single HTF candle
and asserts the CRT context does not move until that candle closes.

## Known limitations

- **Synthetic data.** Network policy blocks market-data hosts in this
  environment, so no real gold prices were available. Point `--csv` at a real
  M1 file and every number regenerates.
- One position at a time; one expression per CRT thesis (`max_trades_per_crt`).
- Fixed 1.0 lot, no compounding or sizing model.
- Friction is a lump round-trip debit, not a modelled bid/ask book.
- `expected_max_t` assumes independent tests; real grids are correlated, so the
  bar it reports is conservative.
