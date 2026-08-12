# 06 — Evidence & Critique

A guideline that only explains a framework is marketing. This chapter separates what the
microstructure literature actually supports from what BTMM asserts, names the epistemic
failure modes, and places BTMM in its intellectual lineage.

---

## 1. Scorecard: claim vs. evidence

| BTMM claim | Verdict | What the evidence actually says |
|---|---|---|
| FX is dealer-intermediated and information is asymmetric | ✅ **Supported** | Spot FX is an OTC, tiered market. Dealer order flow carries private information about future prices — one of the most replicated findings in FX microstructure (the Evans–Lyons order-flow literature). |
| Stop-loss orders cluster at round numbers and prior extremes | ✅ **Supported** | Studies of actual dealer order books (Osler, *Currency Orders and Exchange Rate Dynamics*, and related work) document heavy clustering of stop-loss orders just beyond round numbers and take-profit orders at them. |
| Price cascades when it reaches those clusters, then often reverts | ✅ **Supported** | The same literature shows stop-loss executions propagate price trends, producing rapid moves that frequently retrace — the mechanical core of the "stop hunt". |
| Volatility and directional activity are strongly time-of-day dependent | ✅ **Supported** | FX intraday periodicity — the London/NY double hump — is textbook (Andersen & Bollerslev's intraday volatility work). |
| Daily ranges are bounded and volatility mean-reverts | ✅ **Supported** | Standard volatility clustering / GARCH behaviour; extreme-range days are rare and range is strongly autocorrelated. |
| Retail traders are systematically positioned on the losing side | ⚠️ **Partly** | Broker disclosures (majority of retail CFD accounts lose money) and retail-positioning studies support poor aggregate outcomes, driven largely by costs, leverage, and asymmetric win/loss sizing — not necessarily by targeting. |
| A single "market maker" deliberately engineers moves to trap retail | ❌ **Not supported** | No evidence of coordinated intent; the observed behaviour is fully explained by liquidity-seeking execution algorithms and inventory management. The narrative adds no predictive content beyond H2. |
| Price follows a repeating **3-day** cycle | ❌ **Not supported** | Daily FX returns are close to serially uncorrelated; no stable 3-day spectral component. The pattern appears because the cycle is counted retrospectively. |
| The specific EMA periods 5/13/50/200/800 matter | ❌ **Not supported** | Moving-average parameter surfaces in FX are famously flat and unstable; neighbouring periods perform indistinguishably. The *state* (trend vs. compression) carries the information, not the numbers. |
| "Brinks" times mark reliable reversal windows | ❓ **Untested** | No public evidence; conventions differ between teachers. Test before allocating (Ch. 05 §4.1 finds the real windows for your instrument). |

**Net:** roughly half the framework rests on solid microstructure, and that half — liquidity
pools plus intraday seasonality plus bounded range — is exactly the half that generates the
tradeable setups. The unsupported half is *interpretive*: it makes the supported half feel
explicable and memorable.

---

## 2. Where BTMM stops being falsifiable

Three specific mechanisms make the framework hard to test as normally taught. Each has a fix.

### 2.1 Elastic cycle counting

> "We're on day 3 of the cycle." → price keeps trending → "It's an extended cycle, day 4."

Any observation is absorbed. **Fix:** commit the cycle-day label in writing *before* the
session and score it afterwards. If your pre-registered labels are no better than chance,
delete cycle counting from the playbook (it costs nothing — no setup in Chapter 03 requires it).

### 2.2 Post-hoc level marking

Levels are infinite: every prior swing, round number, session extreme, EMA and Fibonacci ratio
is a candidate. After a reversal, *some* level is always nearby.

**Fix:** the level set must be finite, ranked and timestamped before the session (R2). The
backtest must use only levels a causal algorithm could have marked (Ch. 05 §3).

### 2.3 The unfalsifiable agent

"The market maker did it" explains both the sweep and the failure to sweep. An explanation
that fits every outcome constrains none.

**Fix:** restate as a mechanism — *"execution algorithms route toward clustered resting
orders"* — which predicts specific, measurable things (where, when, how large the penetration,
how fast the reversion) and can be wrong.

---

## 3. Failure modes in practice

| Failure mode | What it looks like | Countermeasure |
|---|---|---|
| **Cost blindness** | Small stops at session opens where spreads double | Chapter 04 §4 net-expectancy formula; measure your broker's spread curve |
| **Over-trading the narrative** | Every session "has" a cycle, so every session gets a trade | R18 trade caps; the scorecard's ≥4 threshold |
| **Correlated stacking** | Long EUR/USD + short USD/CHF + long GBP/USD = one leveraged USD short | R12/R26; treat correlated positions as one |
| **Regime drift** | Rules tuned in a low-vol regime fail when ATR doubles | ATR-scaled stops (R20), quarterly re-validation |
| **Confirmation inflation** | Adding confirmations until every past loss is excluded | Fixed 6-item scorecard; regress realised R on each item to see which pay |
| **Screenshot survivorship** | Learning only from the clean examples in course material | Log *every* qualifying signal, including skipped ones |
| **Sample-size delusion** | "40 trades, 65% win rate, it works" | Binomial CI on 40 trades at 65% spans roughly 48–79% |

---

## 4. Intellectual lineage

```mermaid
flowchart TD
    W["<b>Wyckoff</b> 1930s<br/>Composite operator<br/>Accumulation / distribution<br/>Springs &amp; upthrusts"]
    A["<b>Auction market theory</b><br/>Market Profile, value areas"]
    M["<b>FX microstructure</b> 1990s–2000s<br/>Order flow, stop clustering,<br/>intraday periodicity"]
    B["<b>BTMM</b><br/>Mauro<br/>AMD + session clock<br/>+ EMA stack + peak formations"]
    I["<b>ICT / Smart Money Concepts</b><br/>Liquidity, FVG, order blocks,<br/>killzones"]
    W --> B
    M --> B
    A --> I
    W --> I
    B <-.->|"convergent vocabulary"| I
```

Concept mapping across traditions — useful when reading material from any of them:

| BTMM term | Wyckoff | ICT / SMC | Plain description |
|---|---|---|---|
| Accumulation / Level 1 | Accumulation phase | Consolidation | Low-volatility range |
| Stop hunt / Level 2 | Spring / upthrust | Liquidity sweep, "judas swing" | False break of a range |
| Distribution / Level 3 | Markup / markdown | Expansion / displacement | Trend leg |
| Peak formation (PFH/PFL) | Buying/selling climax | Market structure shift | Reversal structure |
| "Market maker" | Composite operator | "Smart money" | Aggregate informed flow |
| Session windows | — | Killzones | Intraday seasonality |
| Ketchup (13 EMA) | — | — | Trend confirmation threshold |

The convergence is informative: three independent traditions, decades apart, describe the same
two observations — **ranges get falsely broken before real moves, and this happens on a clock.**
That convergence is evidence for H2 and H4, and *not* evidence for the agent narrative each
tradition wraps around them.

---

## 5. What a fair verdict looks like

**BTMM is a well-organised heuristic for two real market properties, packaged with a
motivational story and some numerology.**

Keep:
- The session clock and the discipline of trading only in specific windows (H4 ✅)
- Liquidity-level mapping and the sweep-then-reject entry (H2 ✅)
- ADR-based target and no-trade discipline (H8 ✅)
- The rule book and risk framework of Chapter 04 — which is generic good practice and does the
  majority of the real work
- The scorecard, because it forces consistency (A7)

Discard or demote:
- The literal 3-day cycle as a timing input (H6 ❌)
- Any defence of the specific EMA periods (H7 ❌)
- The intentional-manipulation narrative as an explanatory device (H3 ❌) — keep the mechanism,
  drop the agent
- "Brinks" times until you have tested them on your own data (❓)

**Expected outcome, stated plainly.** A disciplined trader executing S1 and S7 with 1% risk,
1:2 minimum R:R and strict cost control has a plausible small positive edge in some regimes —
and that edge is fragile, cost-sensitive, and can disappear for months. Most of the difference
between traders using this framework comes from **Chapter 04, not Chapters 02–03.** The
framework's real contribution is that it makes a beginner wait for a specific time, a specific
level, and a specific confirmation — three behaviours that improve outcomes regardless of
whether the market-maker story is true.

---

**Next:** [07 — Glossary, Checklists & Templates →](07-glossary-checklists-templates.md)
