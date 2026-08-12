# 07 — Glossary, Checklists & Templates

Working material: the vocabulary, the two checklists that run the day, the journal schema
that produces your own dataset, and the review cadence that keeps the rule book honest.

---

## 1. Glossary

| Term | Definition | Ch. |
|---|---|---|
| **Accumulation** | Low-volatility range in which resting orders build on both sides. Phase A of AMD. | 02 |
| **ADR** | Average Daily Range — mean of the last *n* daily high–low ranges; the day's movement budget. | 03 |
| **ADR used / room** | Fraction of ADR already travelled today / the remainder. | 03 |
| **AMD** | Accumulation → Manipulation → Distribution; the three-phase structure at every scale. | 02 |
| **Asian box** | High and low of the Asian session (≈19:00–02:00 ET); the primary sweep target. | 02 |
| **B-grade setup** | Valid setup that opposes higher-timeframe structure; taken at half size, first target only. | 03 |
| **Brinks trade** ⚠ | Reversal setup in the 15 minutes before a major session anchor. Convention disputed. | 03 |
| **Compression** | EMA stack contained within ~0.5 × ATR; the codifiable definition of accumulation. | 03 |
| **Distribution** | The extended directional leg after the sweep. Phase D. | 02 |
| **Deflated Sharpe** | Sharpe ratio adjusted for the number of strategy variants tested; guards against selection bias. | 05 |
| **Divergence** | Price extreme not confirmed by the momentum oscillator; supports a peak formation. | 03 |
| **EMA stack** | The 5/13/50/200/800 exponential moving averages; read as a *state*, not as levels. | 03 |
| **Expectancy E[R]** | `W × R_win − (1 − W)`; average R per trade. The number that decides everything. | 04 |
| **Ketchup** | Nickname for the 13 EMA; the confirmation line that must be reclaimed before entry. | 03 |
| **Level 1 / 2 / 3 / 4** | Accumulation / manipulation / distribution / completion zones. | 02 |
| **Liquidity pool** | A price area with dense resting stop orders — above highs, below lows, at round numbers. | 01 |
| **Manipulation** | The false break that harvests the pool. Phase M. The trade lives here. | 02 |
| **Mayo / Water / Mustard** ⚠ | Nicknames for the 200 / 50 / 800 EMA. Naming varies by teacher. | 03 |
| **M pattern / W pattern** | Two-push reversal structures marking cycle tops (M) and bottoms (W). | 02 |
| **PFH / PFL** | Peak Formation High / Low — the confirmed structural extreme of a cycle. | 02 |
| **R (R multiple)** | Profit or loss expressed as a multiple of the initial risk. | 04 |
| **Railroad tracks** | Two adjacent opposite full-body candles; a strong reversal confirmation. | 03 |
| **Safety trade** | Re-entry after a failed break, targeting a full traverse of the range. | 03 |
| **Second leg out** | The continuation move after the first pullback following an impulse. | 03 |
| **Shift candle** | Candle closing decisively through the 13 EMA after a sweep; the core trigger. | 03 |
| **Stop hunt** | Penetration of a liquidity pool followed by rejection; BTMM's flagship event. | 02 |
| **Sweep** | Operational definition of a stop hunt: penetration ≥ 0.1 × ATR, reclaimed within 3 bars. | 05 |
| **Trading day (BTMM)** | 17:00 ET to 17:00 ET — the boundary all daily statistics use. | 02 |
| **Walk-forward** | Backtest design that fits on a rolling training window and evaluates only on the unseen window that follows. | 05 |

---

## 2. Daily preparation checklist

Run before 02:00 ET. Ten minutes. No exceptions.

```
DATE: ____________   INSTRUMENT: ____________   ACCOUNT EQUITY: ____________

PLATFORM
  ▢ Chart daily close confirmed at 17:00 New York                    (R1, A1)
  ▢ New York DST offset checked against UTC                          (A2)
  ▢ Current spread recorded: ______ pips                             (R9, A4)

LEVELS  (mark on chart, do not adjust later)
  ▢ Previous day  high ______  low ______  close ______
  ▢ Asian box     high ______  low ______  width ______
  ▢ Week          high ______  low ______
  ▢ Round numbers in range: ______________________
  ▢ 200 EMA (15m) at ______   800 EMA (15m) at ______

BUDGET
  ▢ ADR5 ______  ADR10 ______  ADR20 ______  →  ADR used today: ______   (R3)
  ▢ ADR already consumed: ______%
  ▢ Risk per trade at 1%: $______        Daily stop −2R: $______        (R19, R25)

CONTEXT
  ▢ EMA stack state:  ▢ bull  ▢ bear  ▢ compressed  ▢ crossing         (R5)
  ▢ 1H / 4H structure direction: ______________
  ▢ High-impact releases today at: ____________  → no-trade windows blocked  (R4, R7)

PLAN  (written before the session — if blank, no trading today)          (R6)
  Setup I am waiting for: ________________________________
  Level: ______  Direction: ______  Invalidation: ______  T1: ______  T2: ______
```

---

## 3. Pre-trade scorecard

Complete **before** the order is placed. Screenshot the chart at this moment, not after.

```
TIME (ET): ______   SETUP: S__   DIRECTION: ______

  1 ▢ Valid time window            (02:00–04:00 / 08:00–09:00 / 10:00–11:30)
  2 ▢ Marked level swept and reclaimed
  3 ▢ Named reversal pattern present: ________________
  4 ▢ 13 EMA reclaimed on a CLOSED candle
  5 ▢ EMA stack / higher timeframe agrees
  6 ▢ ADR room ≥ distance to T1, and T1 ≥ 2R

  TOTAL: ___ / 6      ≥5 full size   |   4 half size   |   ≤3 NO TRADE      (R13)

ORDER
  Entry ______  Stop ______  (= wick + spread + 0.1×ATR)                    (R20)
  Stop distance ______ pips     Position size ______ lots                   (§4.3)
  T1 ______ (___ R)   T2 ______ (___ R)      R:R to T1 ≥ 2.0 ▢              (R21)

OVERRIDES CHECKED
  ▢ No release within 30 min      ▢ Spread < 1/5 of stop
  ▢ Daily loss limit not hit      ▢ No correlated position already open
```

---

## 4. Trade journal schema

Log every trade **and every skipped qualifying signal** — the skipped ones are what let you
measure whether your filters help. This schema is deliberately a flat table so it loads
straight into `pandas` and answers the questions in Chapter 05.

| Field | Type | Notes |
|---|---|---|
| `trade_id` | int | Sequential |
| `datetime_entry` / `datetime_exit` | datetime (ET) | Timezone-aware |
| `instrument` | str | |
| `setup` | categorical | S1–S7 |
| `direction` | categorical | long / short |
| `session_window` | categorical | london_hunt / ny_hunt / ny_dist / other |
| `score_time` … `score_room` | bool ×6 | The six scorecard items, stored **separately** |
| `score_total` | int | 0–6 |
| `grade` | categorical | A (with structure) / B (counter) |
| `level_type` | categorical | asian_box / prev_day / round / week / ema |
| `level_marked_before` | bool | **Critical (A8)** — was the level marked pre-session? |
| `stack_state` | categorical | bull / bear / compressed / mixed |
| `adr_used_at_entry` | float | 0–1+ |
| `entry` / `stop` / `t1` / `t2` / `exit` | float | Prices |
| `risk_pips` / `risk_currency` | float | |
| `spread_at_entry` | float | For the cost model |
| `result_R` | float | Net of costs |
| `exit_reason` | categorical | t1 / t2 / stop / time / discretionary |
| `rule_broken` | str | Empty if clean; else the rule numbers (R__) |
| `news_in_window` | bool | A6 |
| `screenshot_entry` | path | Taken at entry |
| `note` | str | One line, factual, no self-narration |

### Queries this schema answers

```python
j = pd.read_csv("journal.csv", parse_dates=["datetime_entry", "datetime_exit"])

# Which confirmations actually pay? (drop the ones with no effect)
j.groupby("score_time")["result_R"].agg(["mean", "count"])

# Does discipline show up in the numbers?
j.assign(clean=j.rule_broken.isna()).groupby("clean")["result_R"].mean()

# Is the hindsight-labelling assumption (A8) leaking?
j.groupby("level_marked_before")["result_R"].agg(["mean", "count"])

# Which sessions carry the edge? (this is your personal H4 test)
j.groupby("session_window")["result_R"].agg(["mean", "sum", "count"])

# Expectancy by setup, with counts — never read a mean without its n
j.groupby("setup")["result_R"].agg(n="count", ER="mean", sd="std")
```

The third query is usually the most uncomfortable and the most valuable: if trades on levels
marked *after* the move began perform like trades on pre-marked levels, your pre-marking is not
doing what you think it is.

---

## 5. Review cadence

```mermaid
flowchart LR
    D["<b>Daily</b> — 10 min<br/>Log trades + skipped signals<br/>Tag rule breaks<br/>No strategy changes"]
    W["<b>Weekly</b> — 45 min<br/>Expectancy by setup and window<br/>Separate rule-following from<br/>rule-breaking losses (R29)<br/>Propose changes — do not adopt"]
    M["<b>Monthly</b> — 2 h<br/>Re-estimate ADR and spread curves<br/>Check regime drift (ATR quartiles)<br/>Adopt or discard proposals after<br/>30 test trades (R30)"]
    Q["<b>Quarterly</b> — half day<br/>Re-run Ch. 05 backtest on new data<br/>Re-validate every setup<br/>Delete what no longer works"]
    D --> W --> M --> Q
```

### Weekly review questions

1. What was **E[R] net of costs**, and how many trades produced it?
2. How many losses were rule-following? (Only these inform strategy — the rest inform discipline.)
3. Which scorecard items appeared in winners but not losers?
4. Did any trade violate R7, R9, R12 or R25? What was the cost in R?
5. Was any level marked after the fact? (A8)
6. Is the sample large enough to justify the conclusion I want to draw? (Usually: no.)

---

## 6. One-page summary

```
 BTMM AT A GLANCE
 ──────────────────────────────────────────────────────────────────────────────
 WHY   Liquidity rests above highs / below lows.        H2 ✅
       Flow seeks it on a clock.                        H4 ✅
       Daily movement is bounded.                       H8 ✅
       (The "market maker" is a metaphor.               H3 ❌
        The 3-day cycle is not a timing rule.           H6 ❌)

 WHEN  17:00 ET new day · 19:00–02:00 accumulate
       02:00–04:00 London hunt  ← primary
       08:00–09:00 NY hunt      ← secondary
       10:00–11:30 distribute · 11:30 London-close reversal
       12:00–16:00 do not trade

 WHAT  Sweep a marked level → reject → close through the 13 EMA → enter
       Stop beyond the wick + spread + 0.1 ATR
       T1 opposite range edge · T2 prior-day extreme or 60–70% ADR

 GATE  Scorecard ≥ 4 of 6   ·   R:R to T1 ≥ 2.0   ·   no news in window

 RISK  1% per trade · −2R daily stop · −4R weekly stop
       Break-even at 1:2 is a 33% win rate — you may be wrong most of the time

 PROVE Backtest walk-forward, costs in, ≥200 signals, deflated Sharpe
       Delete what fails. Do not re-tune on the same data.
 ──────────────────────────────────────────────────────────────────────────────
```

---

[← Back to index](README.md)
