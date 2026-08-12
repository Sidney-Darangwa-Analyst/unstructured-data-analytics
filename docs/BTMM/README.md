# BTMM — "Beat the Market Maker": A Complete Analyst's Guideline

> **What this is.** A structured, source-critical write-up of the BTMM (Beat the Market
> Maker) trading framework popularised by Steve Mauro: every hypothesis it rests on, the
> mechanics of its market-maker cycle, its indicator toolkit, its trade setups, its rule
> book, and — because this is an analytics repository — a chapter on how to turn the whole
> thing into falsifiable statistics instead of chart folklore.
>
> **What this is not.** Financial advice, a signal service, or an endorsement. Several BTMM
> claims are well supported by microstructure research; several others are narrative
> scaffolding that has never been tested properly. Chapter 06 separates the two explicitly.

---

## Table of contents

| # | Chapter | What it covers |
|---|---------|----------------|
| 00 | **This page** | Orientation, TL;DR, how the pieces fit, reading order |
| 01 | [Hypotheses & Assumptions](01-hypotheses-and-assumptions.md) | The 8 core hypotheses (H1–H8) stated falsifiably, plus the 12 hidden assumptions (A1–A12) |
| 02 | [The Market Maker Cycle](02-market-maker-cycle.md) | 3-day cycle, Levels 1/2/3, AMD, sessions & clock times, peak formations |
| 03 | [Toolkit & Setups](03-toolkit-and-setups.md) | EMA stack ("condiments"), TDI, ADR, the reversal patterns, the 7 named setups |
| 04 | [Rules & Risk](04-rules-and-risk.md) | The rule book R1–R30, confirmation scorecard, position sizing, expectancy maths |
| 05 | [Testing BTMM with Data](05-testing-btmm-with-data.md) | Turning H1–H8 into null hypotheses, feature engineering code, backtest protocol |
| 06 | [Evidence & Critique](06-evidence-and-critique.md) | What the literature supports, what it doesn't, and where BTMM becomes unfalsifiable |
| 07 | [Glossary, Checklists & Templates](07-glossary-checklists-templates.md) | A–Z glossary, daily prep checklist, pre-trade scorecard, journal schema |

### Figures

All five are schematics generated from deterministic synthetic data by
[`scripts/btmm_figures.py`](scripts/btmm_figures.py) (`python docs/BTMM/scripts/btmm_figures.py`,
needs `numpy` + `matplotlib`). They illustrate the concepts; they are **not** empirical results —
Chapter 05 gives the estimators that produce the real versions from market data.

| Figure | Shows | Chapter |
|---|---|---|
| [`btmm_day_cycle.png`](figures/btmm_day_cycle.png) | The full idealised day: box, sweep, entry, targets, exit | 02 |
| [`intraday_volatility_profile.png`](figures/intraday_volatility_profile.png) | Why the clock matters — the FX double hump | 02 |
| [`peak_formations.png`](figures/peak_formations.png) | M and W anatomy, entries and targets | 02 |
| [`adr_conditional_range.png`](figures/adr_conditional_range.png) | ADR as a prior, not a wall | 03 |
| [`expectancy_math.png`](figures/expectancy_math.png) | Break-even win rate and the cost of a losing streak | 04 |

---

## TL;DR — BTMM in ten sentences

1. Retail FX and index CFDs are **dealer-intermediated OTC markets**, not central limit
   order books, so a handful of large liquidity providers see order flow that you cannot.
2. Those dealers need **resting liquidity** to fill size, and the densest pools of resting
   liquidity are retail stop-loss orders.
3. Stops cluster in predictable places: **above obvious highs, below obvious lows**, around
   round numbers, and outside the Asian-session range.
4. Therefore price is expected to **trade into those pools first**, then reverse — the
   "stop hunt" — rather than move cleanly in the direction the chart suggests.
5. This behaviour repeats on a clock: **Accumulation → Manipulation → Distribution (AMD)**,
   anchored to the Asian, London and New York sessions.
6. The same three-phase shape repeats over roughly **three trading days** (the "3-day
   cycle"), producing the signature **M and W** patterns at cycle extremes.
7. Structure is read with a fixed **EMA stack (5 / 13 / 50 / 200 / 800)** on the 15-minute
   and 60-minute charts; the **13 EMA ("ketchup")** is the confirmation trigger.
8. Daily movement is treated as **bounded by the ADR** (average daily range), which sets
   targets and forbids late-in-range entries.
9. A trade is only taken when **several independent confirmations stack** in the correct
   time window — never on a single signal.
10. Everything above is a **hypothesis set**, not a law; Chapter 05 shows how to test each
    one on your own data before risking capital.

---

## How the pieces fit together

```mermaid
flowchart TD
    subgraph WHY["WHY price moves — Chapter 01"]
        H1["H1 Dealer inventory<br/>H2 Stop clustering<br/>H3 Cyclicality"]
    end
    subgraph WHEN["WHEN it moves — Chapter 02"]
        C1["Sessions &amp; clock times<br/>AMD phases<br/>Levels 1 → 2 → 3<br/>3-day cycle"]
    end
    subgraph WHERE["WHERE to act — Chapter 03"]
        T1["EMA stack + 13 EMA trigger<br/>Peak formations PFH/PFL<br/>Reversal candle patterns<br/>ADR room"]
    end
    subgraph HOWMUCH["HOW MUCH to risk — Chapter 04"]
        R1["Confirmation scorecard<br/>Stop placement<br/>Position sizing<br/>Daily loss limits"]
    end
    subgraph PROOF["DOES IT HOLD — Chapters 05–06"]
        V1["Null hypotheses<br/>Walk-forward backtest<br/>Multiple-testing control<br/>Evidence review"]
    end
    WHY --> WHEN --> WHERE --> HOWMUCH --> PROOF
    PROOF -. "falsified rules are deleted, not rationalised" .-> WHY
```

The arrow back from **PROOF** to **WHY** is the part most BTMM material omits and the part
this write-up insists on: a rule that fails out-of-sample gets removed from the playbook.

---

## Reading order

- **First pass (understand the model):** 01 → 02 → 03.
- **Second pass (trade it on paper):** 04 → 07, running the daily checklist for 20 sessions.
- **Third pass (validate it):** 05 → 06, then delete whatever does not survive.

An honest reader should finish Chapter 06 with a *smaller* rule set than they started with.

---

## Provenance & terminology note

BTMM is taught orally through courses, webinars and communities rather than through a
canonical text, so terminology drifts between teachers — level numbering, "Brinks" times,
pattern names and even the EMA colour-code vary. Where a convention is contested, this
guideline states the most common version and flags the disagreement inline with
**⚠ Convention varies**. BTMM itself descends from **Wyckoff** (accumulation/distribution
schematics, composite operator) and is a sibling of **ICT / Smart Money Concepts**; where a
BTMM term has an older name, the older name is given in the glossary.

**Risk disclaimer.** Leveraged FX and CFD trading loses money for the majority of retail
accounts. Nothing here is a recommendation to trade any instrument. Treat every numbered
rule as a hypothesis to be tested at zero size before it is tested at real size.
