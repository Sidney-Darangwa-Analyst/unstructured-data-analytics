# 01 — Hypotheses & Assumptions

BTMM is usually taught as a set of chart recipes. It is more useful — and far more honest —
to state it as a **hypothesis set**. Each hypothesis below is written in the form an analyst
can attack: *claim → proposed mechanism → observable prediction → what would falsify it →
current evidence status*.

Evidence status uses three grades:

| Grade | Meaning |
|-------|---------|
| 🟢 **Supported** | Documented in peer-reviewed microstructure literature or trivially verifiable from public data |
| 🟡 **Plausible / untested** | Mechanically coherent, consistent with anecdote, but no rigorous public test |
| 🔴 **Weak / narrative** | Either unfalsifiable as stated, or contradicted by the structure of the market it describes |

---

## 1. The eight core hypotheses

### H1 — Dealer-intermediation hypothesis 🟢

**Claim.** Retail FX/CFD prices are not produced by an anonymous auction; they are quoted by
a small number of dealers and liquidity providers who intermediate nearly all flow.

**Mechanism.** Spot FX is an OTC, tiered market. Retail brokers internalise flow or route it
to a handful of prime-of-prime liquidity providers. Those counterparties observe aggregated
client positioning that individual participants cannot see.

**Predicts.** Price formation should show dealer-inventory footprints: quote skewing,
asymmetric spread widening around events, and short-horizon reversion after one-sided flow.

**Falsified if.** Retail FX turned out to be a centralised, fully anonymous order book with
symmetric information — it is not.

**Status.** The *structure* claim is simply true. What BTMM adds on top (intent, coordination)
is a separate claim — see H3 and Chapter 06.

---

### H2 — Stop-cluster / liquidity-pool hypothesis 🟢

**Claim.** Stop-loss and pending orders cluster at visually obvious price levels: prior swing
highs/lows, session range boundaries, round numbers, and the previous day's high/low.

**Mechanism.** Most retail (and much institutional) risk management uses the same reference
points, so the resulting order book has *lumps*, not a smooth distribution.

**Predicts.**
- Elevated frequency of price penetrating an obvious level by a small margin and reversing.
- Local acceleration of price *through* clusters (cascade), followed by reversion.
- Round numbers (00 / 50 pip levels) show disproportionate order density.

**Falsified if.** Penetration-then-reversal at obvious levels occurred no more often than at
random price levels matched for volatility and time of day.

**Status.** Order-book studies of FX dealer books (most famously Osler's work on stop-loss and
take-profit order clustering) document exactly this clustering and the resulting price
cascades. **This is the single most defensible pillar of BTMM.**

---

### H3 — Intentional-manipulation hypothesis 🔴 / 🟡

**Claim.** The move into those liquidity pools is *deliberately engineered* by "the market
maker" to trap retail traders.

**Mechanism (as taught).** A quasi-unified actor pushes price to the pool, fills its own
opposing orders against the resulting flow, then releases price in the intended direction.

**Predicts.** Nothing that H2 does not already predict.

**Falsified if.** — This is the problem. As stated, the hypothesis is **not falsifiable**:
any sweep is "manipulation", any failure to sweep is "the cycle was extended". Reformulated
as *"liquidity-seeking algorithms route toward order clusters"* it becomes 🟡 and testable.

**Status.** The *behaviour* (price seeks liquidity) is supported. The *intent and coordination*
framing is narrative. Practically it makes no difference to the trade — but it makes a large
difference to how you reason when the setup fails. Treat the market maker as a **metaphor for
aggregate liquidity demand**, not a villain with a plan.

---

### H4 — Intraday seasonality hypothesis 🟢

**Claim.** Volatility, volume and directional-change probability are strongly conditional on
**time of day**, anchored to the Tokyo / London / New York session boundaries.

**Mechanism.** Overlapping business hours, fixing windows, scheduled data releases and
option-expiry conventions concentrate flow into repeating clock windows.

**Predicts.** A stable, sharply peaked intraday volatility curve — high at the London open,
a second peak at the London/NY overlap, a trough during the late Asian session.

**Falsified if.** Realised volatility per 15-minute bucket were statistically flat across the day.

**Status.** The intraday volatility "double hump" in FX is one of the most replicated facts in
empirical finance (Andersen & Bollerslev's work on FX intraday periodicity). BTMM's *timing*
emphasis is its second defensible pillar. See Chapter 05 for the test that reproduces it.

---

### H5 — AMD sequencing hypothesis 🟡

**Claim.** Within a trading day, price passes through three phases in order:
**Accumulation** (a quiet range), **Manipulation** (a false break of that range), then
**Distribution** (the real, extended move).

**Mechanism.** The range builds the order cluster; the false break harvests it; the resulting
inventory is worked off in the trending phase.

**Predicts.** Conditional on a tight Asian range, the *first* break of that range in the
London window reverses more often than it continues.

**Falsified if.** First-break continuation and reversal rates were equal after controlling for
range width and volatility.

**Status.** Directly testable, rarely tested honestly. The failure mode is **selection bias**:
days that do this are shown in courses; days that trend cleanly from the Asian session are not.
Chapter 05 gives the unbiased estimator.

---

### H6 — Three-day cycle hypothesis 🔴

**Claim.** The AMD structure repeats on a ~3-day rhythm: Day 1 accumulation, Day 2 manipulation
and trend, Day 3 distribution / completion and reversal.

**Mechanism (as taught).** Institutional position-building takes multiple sessions to complete.

**Predicts.** A detectable ~3-day periodicity in the sign or magnitude of daily returns, or a
Markov structure over "day types" with above-chance transition regularity.

**Falsified if.** Spectral analysis of daily FX returns shows no 3-day component and day-type
transitions are indistinguishable from a first-order-independent process. **This is largely
what the data shows.** Daily FX returns are close to serially uncorrelated; a fixed 3-day
periodicity is not visible in the spectrum.

**Status.** Weak. In practice the "cycle" is counted *after the fact* — practitioners decide
which day was Day 1 once the move is over, which guarantees the pattern appears. Use the cycle
as a **loose narrative for where you are in a swing**, never as a timing rule, and never let it
override H4's clock.

---

### H7 — EMA-structure hypothesis 🟡

**Claim.** A fixed EMA stack (5, 13, 50, 200, 800) on the 15m/60m chart classifies trend state,
and the 13 EMA acts as a meaningful confirmation threshold ("ketchup").

**Mechanism.** Moving averages are just smoothed price; the claim is really that *many
participants watch similar smoothing*, making the levels weakly self-fulfilling.

**Predicts.** Post-signal returns conditional on a 13-EMA close-through should beat the
unconditional baseline; the specific periods 5/13/50/200/800 should outperform neighbouring
parameter choices.

**Falsified if.** A parameter sweep shows the chosen periods sit on a flat or noisy performance
surface — i.e. 12 or 14 works as well as 13. **This is the usual result for MA numerology.**

**Status.** The stack is useful as a *shared visual language for trend state*. The specific
numbers carry no demonstrated edge. Do not defend them; defend the *state classification*
(stacked / compressed / crossed) which is robust to the exact periods.

---

### H8 — Bounded daily range (ADR) hypothesis 🟢

**Claim.** The daily high–low range is statistically bounded around a slowly varying mean, so
after ~80% of the ADR has been travelled, the remaining expected extension is small.

**Mechanism.** Volatility clusters and mean-reverts (GARCH-type behaviour); range is a
volatility proxy, and extreme-range days are rare.

**Predicts.** Expected additional range, conditional on range-so-far, is a decreasing function —
so late-in-range continuation entries have systematically worse reward-to-risk.

**Falsified if.** Conditional expected remaining range were flat in range-so-far.

**Status.** Supported as a *distributional* fact. The common misuse is treating ADR as a hard
wall ("it can't go further"), which fails badly on trend/news days. It is a **prior**, not a
constraint. Chapter 05 shows how to estimate the conditional curve rather than assume 80%.

---

### Hypothesis map

```mermaid
graph LR
    H1["H1 Dealer<br/>intermediation 🟢"] --> H3["H3 Intentional<br/>manipulation 🔴"]
    H2["H2 Stop<br/>clustering 🟢"] --> H3
    H2 --> H5["H5 AMD<br/>sequencing 🟡"]
    H4["H4 Intraday<br/>seasonality 🟢"] --> H5
    H5 --> H6["H6 Three-day<br/>cycle 🔴"]
    H5 --> SET["Trade setups<br/>Chapter 03"]
    H4 --> SET
    H7["H7 EMA<br/>structure 🟡"] --> SET
    H8["H8 Bounded<br/>range 🟢"] --> SET
    SET --> RISK["Rule book<br/>Chapter 04"]
```

Read the map this way: **the setups survive even if H3 and H6 are deleted.** H2 + H4 + H8 —
the three green nodes — carry almost all of the practical weight. That is the most important
structural insight in this document.

---

## 2. The hidden assumptions

Hypotheses are the claims BTMM *makes*. Assumptions are the claims it *needs but never states*.
Every one of these can silently invalidate a setup.

| # | Assumption | Why it matters | How it breaks |
|---|-----------|----------------|---------------|
| **A1** | Your chart's daily candle closes at **17:00 New York time** | Every session, ADR and "previous day high/low" reference depends on it | A broker on GMT or UTC+0 shifts every level; two traders "see" different setups |
| **A2** | Session times track **New York DST**, not fixed UTC | London-open windows drift by an hour twice a year, and the US/UK switch dates differ | Two to three weeks per year of misaligned windows |
| **A3** | The instrument is **liquid and 24-hour** | Cycle logic assumes continuous auction across sessions | Exotics, single-stock CFDs, crypto weekends, low-liquidity crosses |
| **A4** | **Spread and commission are small** relative to the target | Setups risk 15–30 pips for 30–60 | A 3-pip spread on a 15-pip stop destroys the edge; spreads widen exactly at session opens |
| **A5** | Stop clusters are **still where they were** | The edge assumes crowded, visible levels | If a level is too obvious for too long, flow front-runs it and the sweep never reaches |
| **A6** | **No scheduled catalyst** dominates the window | Cycle timing assumes flow-driven, not news-driven, price | NFP, CPI, central bank days routinely void the pattern |
| **A7** | The trader executes **identically** each time | Backtested rules assume no discretion | Discretionary "filters" applied in the moment make results unreproducible |
| **A8** | Patterns are labelled **without hindsight** | PFH/PFL, M/W and cycle-day labels are trivially clear afterwards | Retrospective labelling inflates apparent hit rate enormously |
| **A9** | Sample size is **sufficient** for the claimed win rate | A 65%-win-rate claim needs hundreds of trades to distinguish from 50% | 30-trade "proof" is noise |
| **A10** | Correlated pairs are **not double-counted** | EUR/USD, GBP/USD, EUR/GBP, DXY share one factor | Four "independent" setups can be one bet at 4× risk |
| **A11** | Sizing is **survivable** through the losing streak | Any positive-expectancy system has long drawdowns | A 55%-win system has a >10-loss streak in ~1000 trades with near-certainty |
| **A12** | The regime **persists** | All rules were induced from a past volatility regime | Post-2020 volatility regimes broke many fixed-pip rules |

### Assumption-failure triage

```mermaid
flowchart TD
    S["Setup failed"] --> Q1{"Was there a scheduled<br/>high-impact release<br/>in the window?"}
    Q1 -->|Yes| A6["A6 broke —<br/>not a strategy failure.<br/>Log as excluded."]
    Q1 -->|No| Q2{"Was the level swept<br/>but reversal never came?"}
    Q2 -->|Yes| Q3{"Was ADR already<br/>&gt; 80% used?"}
    Q3 -->|Yes| A8h["H8 misapplied —<br/>entry taken with no room"]
    Q3 -->|No| A5["A5 suspect —<br/>level may be exhausted<br/>or flow one-sided"]
    Q2 -->|No| Q4{"Did you label the level<br/>before or after the move?"}
    Q4 -->|After| A8["A8 broke —<br/>hindsight labelling.<br/>Does not count as a signal."]
    Q4 -->|Before| GEN["Genuine negative sample.<br/>Keep it: this is the<br/>data that tests H5."]
```

Most "BTMM doesn't work" and "BTMM always works" claims are both artefacts of this diagram
never being applied. The only cell that produces knowledge is the bottom-right one.

---

## 3. Stating BTMM as one sentence

> *Conditional on time of day (H4), price tends to move toward clustered resting orders (H2)
> before extending (H5), and that extension is bounded by the prevailing daily range (H8);
> the remaining apparatus (H3, H6, H7) is interpretive scaffolding that helps a discretionary
> trader see (H2) and (H4), but carries no independent evidential weight.*

Everything in Chapters 02–04 is an elaboration of that sentence. Chapter 06 defends it.

---

**Next:** [02 — The Market Maker Cycle →](02-market-maker-cycle.md)
