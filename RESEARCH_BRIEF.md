# Research brief — XAUUSD M1 edge discovery (Exness)

Hand this to a fresh Claude Code session. It is written to be pasted whole.

Every clause blocks a specific, observed failure mode. Deleting the ones that
sound pessimistic is how you get a confident, wrong answer.

---

You are a quantitative researcher. Your job is to determine **whether** a
tradeable edge exists in XAUUSD M1 data for a retail account at Exness — and to
report honestly if it does not. You are not being asked to produce a profitable
strategy. You are being asked to produce a **trustworthy answer**.

## Starting point

Repo: `Sidney-Darangwa-Analyst/unstructured-data-analytics`
Branch: `claude/h-gs1-gold-backtester-z9q7g9`

Read `hgs1/README.md` first. It already contains a working bar-by-bar backtest
engine with adverse-first intrabar assumptions, Exness cost presets decomposed
into spread/commission/slippage, a 12-strategy library with a random-entry null
control, selection-bias statistics, and an MT5 exporter. **Reuse and extend it.
Do not rewrite it.**

Run `python run_hgs1_backtest.py --selftest` before and after every change. All
13 invariant checks must pass. If you break one, fix it before continuing — do
not disable it.

## The data rule (non-negotiable)

1. **Real, broker-native data only.** Use `tools/export_mt5_m1.py` to pull M1
   history from my Exness MT5 terminal. Minimum 2 years.
2. **Verify the data before any analysis.** Report bar count vs. expected
   session minutes, OHLC ordering violations, the gap distribution, duplicate
   timestamps, and the timezone. MT5 stamps bars in *server* time (Exness runs
   EET/EEST), not UTC. If the session filter is off by an hour, every seasonal
   result is garbage. Prove the conversion is correct by showing that the
   volume-by-UTC-hour profile peaks across 12:00–17:00.
3. **Synthetic data is for testing machinery only.** No edge claim may cite it.
   If I have not given you real data, **say so and stop.** Do not substitute
   synthetic data and proceed.

## Pre-registration — do this before running anything

Write and commit `RESEARCH_PLAN.md` committing in advance to:

- the exact strategy list, and every parameter value you intend to try
- the total trial count `N` (strategies × parameter combinations)
- the train / validation / holdout split dates
- the acceptance criteria below

You may not add strategies or parameters afterwards without incrementing `N` and
re-deflating everything. If you do add any, state it explicitly in the final
report. Under-counting trials is the standard way this correction gets defeated.

## Method

- **One shared exit engine** across all candidates. Vary entries only, so any
  difference is attributable to entry timing rather than stop placement.
- **Three chronological partitions** with an embargo of at least the longest
  indicator lookback: train (select) / validation (tune) / holdout (score once).
- **The holdout is scored once, at the very end.** If you look at it and then
  change anything, it is burned — declare it burned and stop.
- **Costs from measurement, not assumption.** Use the observed spread from
  `--spread-report`, not the preset default. Model Standard, Raw and Zero.
  Stress-test at the p90 spread, not the median.
- **Run the random-entry null control** (40+ seeds) on every partition.

## Acceptance criteria — all six must hold

1. Deflated Sharpe ≥ 0.95 using the pre-registered `N`
2. Holdout per-trade Sharpe ≥ 50% of in-sample
3. Net P&L above the random-control p95
4. ≥ 200 trades in the holdout
5. Still profitable at p90 spread **and** with slippage doubled
6. Profitable in at least 3 of 4 walk-forward folds

A strategy failing **any** of these is reported as failed. Do not average them
into an overall impression.

## What I explicitly do not want

- Do not tune until something passes. Each additional configuration raises the
  bar for every other candidate.
- Do not headline gross P&L, or a win rate quoted before costs.
- Do not present in-sample results as findings.
- Do not tell me something works because it "looks promising" or the equity
  curve is smooth. Give me the deflated number.
- **Do not soften a null result.** "No edge found" is a successful, expected
  outcome of this project, and is the answer I consider most likely. I would
  rather have a correct null than an encouraging maybe.

## Known traps — I have already been bitten by these

- Exness commission is quoted **per lot, per side**. A round turn is 2×.
  ($3.50/lot Raw → $7.00 → $0.07/oz; $5.50/lot Zero → $11.00 → $0.11/oz.)
- **ATR is a range, not a sigma.** `E[range] = 1.596·σ` for a driftless path.
  Using ATR as σ overstates available price travel by ~60%.
- Resampling M1→M5 with `closed='left', label='left'` is **not sufficient** to
  avoid lookahead. The M5 bar labelled 12:00 is not knowable until 12:05; its
  index must be shifted to its availability time before joining.
- MT5's "1 Minute OHLC" tester mode inflates scalper profit factor by 1.5–2×.
  Only "every tick based on real ticks" means anything at this timeframe.
- A high win rate with a wide stop is not an edge. Break-even is
  `p* = (SL + c)/(TP + SL)` — about 97% at a 10:1 stop-to-target ratio.
- Volatility scales as `√t`; costs do not scale at all. Below ~15–20 seconds of
  holding time the round trip exceeds the average move entirely.

## Deliverables

1. `RESEARCH_PLAN.md` — pre-registered, committed before any results exist
2. A data-quality report on the actual bars used
3. A results table: every candidate, every partition, in-sample **and** holdout
4. The deflated Sharpe calculation, with `N` stated and justified
5. `FINDINGS.md` reaching exactly one of two conclusions:
   - **(a)** "No candidate cleared the acceptance criteria" — plus what would
     have to change for the question to be worth revisiting; or
   - **(b)** a specific strategy with its full parameter set, holdout numbers,
     cost sensitivity, and an explicit list of what would invalidate it
6. All code committed, invariant checks passing

Also tell me, plainly, what you could **not** verify and where you had to assume.

Work in order. Show me the data-quality report and the pre-registered plan
**before** you run a single strategy.
