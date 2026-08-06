# H_GS1 — XAUUSD M1 Trend-Following Scalper (Backtest Engine)

R&D backtesting engine for the `H_GS1` gold scalper. Runs out of the box on a
synthetic bar generator; point it at a CSV when real M1 data is available.

```bash
python run_hgs1_backtest.py                    # synthetic 10k bars + full report
python run_hgs1_backtest.py --selftest         # invariant checks only
python run_hgs1_backtest.py --csv XAUUSD_M1.csv
python run_hgs1_backtest.py --sweep --bars 60000
python run_hgs1_backtest.py --frontier --broker exness-zero   # horizon viability
python run_hgs1_backtest.py --compare-brokers  # same signals, every cost preset
```

Requires only `pandas` and `numpy`.

## Layout

| Module | Responsibility |
|---|---|
| `config.py` | `StrategyConfig` (alpha parameters) and `CostModel` (friction/contract spec), kept separate so costs can be re-run without touching signals |
| `broker.py` | Real broker cost presets, decomposed into spread + commission + slippage |
| `frontier.py` | Holding-period viability maths — cost vs. available price travel |
| `data.py` | Synthetic XAUUSD M1 OHLCV generator (GARCH variance, OU drift, session vol profile) and a CSV loader |
| `indicators.py` | SMA-seeded EMA, Wilder ATR, prior-window Donchian, rolling volume |
| `features.py` | M1→M5 resampling, regime gate, entry triggers — the lookahead-critical layer |
| `engine.py` | Bar-by-bar state machine: stops, trail activation, trail ratchet, time stop |
| `metrics.py` | Performance analytics including the churn diagnostic |
| `selftest.py` | Eight invariant checks; the runner refuses to print P&L if any fail |

## Strategy specification as implemented

**Session** — entries only inside `[12:00, 17:00)` UTC. The bar stamped 16:59 is
the last tradable bar; any open position is flattened at its close, so nothing
is carried across the session boundary or the weekend.

**Regime gate (M5)** — `EMA(21) > EMA(200)` and `slope(EMA21) > 0` for longs,
mirrored for shorts. EMAs are SMA-seeded and return `NaN` until fully warmed, so
no trade fires during the 200-bar warm-up.

**Entry trigger (M1)** — close beyond the *prior* 10-bar Donchian extreme, with
volume above `1.5×` the *prior* 20-bar average. Both windows exclude the bar
being tested; otherwise the comparison is partly tautological.

**Execution** — initial hard stop at `entry ∓ 1.2 × ATR(14)`; the trail arms once
price has travelled `+1.0 × ATR(14)` in favour, after which the stop ratchets to
`close ∓ 1.5 × ATR(5)`; hard exit after 15 M1 bars.

**Friction** — `$0.35/oz` round trip (`3.5` pips, `$35` per 1.0 lot) covering
spread, commission and a tick of slippage, charged once per trade. Point value:
a `$1.00` move is `$100` per 1.0 lot (100 oz contract).

## The assumptions that decide the P&L

Three conventions do more to the result than any parameter, so they are stated
here rather than buried:

1. **Fills lag signals by one bar.** A signal is evaluated on bar *i*'s close and
   filled at bar *i+1*'s open. There are no same-bar fills.

2. **M5 values are joined at their availability time.** An M5 bar labelled 12:00
   aggregates 12:00–12:04 and is only knowable at 12:05. `features.py` shifts the
   M5 index forward one period before the `merge_asof`, so an M1 bar can never
   read an M5 bar that has not closed. `check_no_m5_lookahead` reconstructs this
   independently and asserts equality.

3. **The intrabar path is assumed adverse-first.** OHLC does not record whether
   the high or the low printed first. This engine tests the stop *before* the
   trail arms or advances, tests activation against the bar extreme but anchors
   the trail on the bar **close**, and fills a gapped stop at the open rather
   than the stop price. Where the ordering is ambiguous, the unfavourable
   reading wins — reported P&L is a lower bound, not a best case.

Also worth knowing: the equity curve is **realised** (it steps at exits, not
mark-to-market). With a 15-bar cap that shifts drawdown timing by minutes, but
it does mean drawdown is measured on booked P&L only.

## Reading the report

`profit_factor_gross` vs `profit_factor_net` is the headline pair — the gap is
how much of the apparent edge is really an un-costed backtest. On a scalper with
~1 ATR of expected travel and a `$0.35` round trip, friction typically consumes
30–50% of gross P&L, and win rate must be quoted **net**: a trade that made $20
gross and paid $35 is a loser.

`churn_rate_pct` is the trailing engine's specific failure mode — trades that
armed the trail and still closed red, giving back open profit plus a full round
trip. It is reported against two denominators: against all trades (how much of
the book is churn) and against activated trades (once the trail arms, how often
it gives it all back). The second is the direct diagnostic for the `1.5 × ATR(5)`
trail width — `--sweep` walks trail width against the time stop so the trade-off
is visible.

Sharpe and Sortino are computed on **daily** equity returns annualised by
`√252`. Minute-level Sharpe is not reported: serial correlation at the 1-minute
scale inflates it by an order of magnitude. On a 10k-bar sample that is only ~7
daily observations, and the report says so — treat those two numbers as
directional until the sample is months, not days.

## Broker costs (Exness XAUUSD)

Published contract specs as of August 2026, normalised to `$/oz` of price so
they compare directly against ATR and against a take-profit distance. Commission
is quoted **per lot per side**, so a round turn is `2×` the headline number.

| Preset | Spread | Commission | Slippage | **Total** |
|---|---|---|---|---|
| `exness-standard` | 0.250 | — | 0.040 | **0.290** |
| `exness-raw` | 0.100 | 0.070 (`2 × $3.50/lot`) | 0.040 | **0.210** |
| `exness-zero` | 0.020 | 0.110 (`2 × $5.50/lot`) | 0.040 | **0.170** |
| `spec` | 0.350 | — | — | **0.350** |

Spread figures are realistic overlap values, not the advertised "from 0.0"
minimum, and the 0.02/side slippage is an assumption worth stress-testing rather
than a measurement. Re-measure against your own account: spreads are account-,
server- and jurisdiction-dependent and widen hard around data releases.

`--compare-brokers` re-runs identical signals under each preset. Because costs
never feed back into signal generation the trade set is constant, so the spread
of outcomes is a clean read on cost sensitivity.

## Holding-period viability (`frontier.py`)

Three results that constrain any strategy at a given horizon, independent of the
signal:

1. **Volatility scales as `√t`; costs don't scale at all.** Halving the holding
   period cuts available price travel by ~29% and cuts the toll by 0%. There is
   a horizon below which the round trip costs more than the market moves on
   average — `minimum_viable_horizon()` solves for it.
2. **A symmetric bracket's required edge over a coin flip is `c / (2·TP)`.** The
   smaller the profit target, the closer to infallible you have to be.
3. **Asymmetric brackets buy a high win rate, not an edge.**
   `p* = (SL + c) / (TP + SL)`. A 10:1 stop-to-target ratio needs ~97% just to
   break even — which is exactly why such a system *looks* extraordinary in a
   blotter while being negative-expectancy.

`bracket_report()` pairs each bracket's break-even win rate with its per-trade
Sharpe and the sample size needed to confirm it. The small-target/wide-stop
profile is the one that looks convincing soonest and can be validated last: it
needs thousands of trades to distinguish a real edge from a doomed one.

One conversion matters and is easy to get wrong: **ATR is a range, not a sigma.**
For a driftless Brownian path `E[range] = 1.5958·σ`, so using ATR directly as σ
overstates available movement by ~60% and makes every horizon look more
tradeable than it is. `sigma_from_atr()` does the division.

## Multi-strategy research protocol (`research.py`, `strategies.py`, `statistics.py`)

```bash
python run_hgs1_backtest.py --research --broker exness-zero --bars 60000
```

Twelve entry hypotheses across five families (trend, reversion, volatility,
seasonal, control) share **one exit engine** — ATR stop, activation-gated trail,
time stop, session flat. That is deliberate: if each candidate brought its own
risk model you could not tell an entry edge from lucky stop placement.

The protocol runs in five steps, and is built so that "nothing here beats noise"
is a first-class outcome rather than a failure mode:

1. **Cost pre-screen.** Each strategy's measured holding period is compared
   against the price travel available over that period. Anything whose cost eats
   >50% of available travel is rejected structurally, before its P&L is discussed.
2. **Null control.** `RandomEntry` fires at a matched frequency through the
   identical exit engine and costs, across many seeds. Its **p95** is the bar. A
   candidate below it has no entry edge — it inherited whatever the trailing stop
   and session filter were going to do anyway. This is the most important entry
   in `strategies.py` and the one most research programs omit.
3. **Select in-sample only**, with an embargo between partitions (the M5 EMA200
   spans 1,000 M1 bars, so adjacent partitions share indicator state).
4. **Confirm out-of-sample**, scored once. Sharpe retention below ~50% is the
   signature of an in-sample fit.
5. **Deflate.** The best of `N` searches is inflated by a knowable amount.

### Why step 5 is the one that matters

With 12 candidates whose Sharpes have cross-sectional s.d. `σ`, the expected
maximum under the null is `σ·[(1−γ)·Z⁻¹(1−1/N) + γ·Z⁻¹(1−1/(N·e))]`. A winner
that posts less than that has *underperformed pure noise*. The Deflated Sharpe
Ratio (Bailey & López de Prado 2014) evaluates the winner against that bar,
correcting for sample length and for skew/kurtosis — which matters because
stop-loss strategies produce exactly the negatively-skewed, fat-tailed profile
for which the Gaussian Sharpe t-test overstates significance.

`n_trials` must count **every variant ever evaluated**, including parameters
discarded along the way — not just the rows left in the final table.
Under-counting trials is the standard way this correction gets quietly defeated.
`effective_number_of_trials()` applies a correlation haircut so that twelve
disguised moving-average crossovers don't count as twelve independent tests.

## Before any of this means anything

The synthetic generator produces bars with the *properties* H_GS1 interacts with
(trends, volatility clustering, session seasonality, volume that co-moves with
range). It is not calibrated gold. Numbers from a synthetic run validate the
machinery, not the edge. The engine also assumes constant friction and unlimited
fill capacity at the stop price — both optimistic for a strategy whose whole
premise is trading breakouts during the busiest hours of the session.
