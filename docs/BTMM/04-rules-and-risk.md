# 04 — Rules & Risk

A framework becomes a *system* only when every discretionary judgement has been converted into
a written rule with a numeric threshold. This chapter is the rule book (R1–R30), the
confirmation scorecard that gates every entry, and the arithmetic that decides whether the
whole thing is worth doing.

> **Sizing rules are the only part of trading with a guaranteed effect.** Edge is uncertain;
> ruin is arithmetic. Rules R19–R26 matter more than every setup in Chapter 03 combined.

---

## 1. The rule book

### A. Pre-session (R1–R6)

| # | Rule |
|---|------|
| **R1** | Verify the chart's daily close is **17:00 New York** before anything else (A1). |
| **R2** | Mark levels *before* the session: previous day H/L/C, Asian box H/L, week H/L, round numbers. |
| **R3** | Compute ADR(5), ADR(10), ADR(20). Use the **smallest** of the three as the day's budget. |
| **R4** | Check the economic calendar. Flag every high-impact release in your trading window. |
| **R5** | Classify the EMA stack state (stacked bull / stacked bear / compressed / crossing) and write it down. |
| **R6** | Write the day's plan *in advance*: which setup, which level, which direction, which invalidation. If you cannot write it, you may not trade it. |

### B. No-trade rules (R7–R12) — these override everything

| # | Rule |
|---|------|
| **R7** | **No trade** in the 30 minutes before or 15 minutes after a high-impact release (A6). |
| **R8** | **No trade** when the level was identified *after* the move began (A8). |
| **R9** | **No trade** when the spread exceeds 1/5 of the intended stop distance (A4). |
| **R10** | **No trade** after the daily loss limit is hit (R25) — the terminal closes for the day. |
| **R11** | **No trade** in the 12:00–16:00 ET drift window unless the setup is S5/S6 and half-sized. |
| **R12** | **No trade** on a second correlated instrument if it expresses the same directional bet (A10). |

### C. Entry rules (R13–R18)

| # | Rule |
|---|------|
| **R13** | The scorecard (§2) must total **≥ 4 of 6** before an order is placed. |
| **R14** | Entry requires a **closed** candle through the 13 EMA on the trigger timeframe — never an intrabar touch. |
| **R15** | The sweep must be of a level marked under R2, in a window listed in Chapter 02 §2. |
| **R16** | Direction must not oppose the 1H/4H structure unless the trade is explicitly half-sized (B-grade). |
| **R17** | Only **one entry per setup**. No averaging down, no "second chance" re-entry unless the original invalidation was never hit. |
| **R18** | Maximum **2 new trades per session**, **4 per week** in the validation phase. |

### D. Risk & sizing (R19–R26)

| # | Rule |
|---|------|
| **R19** | Risk per trade ≤ **1%** of account equity (≤ 0.5% while a setup is unvalidated). |
| **R20** | Stop = beyond the sweep wick **+ spread + buffer**, where buffer ≈ 10% of the recent 15m ATR. Never a fixed pip count across instruments. |
| **R21** | Minimum acceptable **R:R at entry is 1:2**, computed to T1 — not to the dream target. |
| **R22** | If the required stop makes 1% risk impossible at minimum position size, **skip the trade**. Never widen the stop to fit the size. |
| **R23** | Move stop to break-even only after **+1R** is realised, never before. |
| **R24** | Scale out at most twice: 50% at T1, trail the rest to T2 behind the 13 EMA. |
| **R25** | **Daily stop: −2R.** **Weekly stop: −4R.** Both are hard shutoffs. |
| **R26** | Total open risk across all positions ≤ **2%**, treating correlated pairs as one position. |

### E. Management & review (R27–R30)

| # | Rule |
|---|------|
| **R27** | Close all intraday positions by 16:00 ET unless the plan explicitly carried a swing thesis. |
| **R28** | Every trade is journalled within 30 minutes of exit using the Chapter 07 schema — including screenshots taken *at entry*, not after. |
| **R29** | Weekly review: tag each loss as *rule-following* or *rule-breaking*. Only rule-following losses inform strategy changes. |
| **R30** | No rule in this document may be changed mid-week. Changes are proposed at the weekly review, tested on the next 30 trades, then adopted or discarded. |

---

## 2. The confirmation scorecard

Score every candidate setup out of 6. **Entry requires ≥ 4** (R13); **5–6 = full size, 4 = half
size, ≤ 3 = no trade.**

| # | Confirmation | Scores 1 point when... |
|---|---|---|
| 1 | **Time** | Entry falls inside a designated window (02:00–04:00, 08:00–09:00, 10:00–11:30 ET) |
| 2 | **Liquidity** | A marked level was swept — wicked through and closed back inside |
| 3 | **Pattern** | A named reversal pattern printed at the level (Ch. 03 §3) |
| 4 | **Ketchup** | A candle closed through the 13 EMA in the trade direction |
| 5 | **Structure** | EMA stack state agrees, or the higher timeframe supports the direction |
| 6 | **Room** | `ADR_room` ≥ distance to T1, and T1 gives ≥ 2R |

```
   SCORECARD                            EXAMPLE — long S1, 02:45 ET
   ┌───────────────────────┬───┐        ┌───────────────────────┬───┐
   │ 1 Time window         │ ▢ │        │ 1 Time window         │ ▣ │
   │ 2 Liquidity swept     │ ▢ │        │ 2 Liquidity swept     │ ▣ │  box low swept 8 pips
   │ 3 Reversal pattern    │ ▢ │        │ 3 Reversal pattern    │ ▣ │  railroad tracks
   │ 4 13 EMA reclaimed    │ ▢ │        │ 4 13 EMA reclaimed    │ ▣ │  5m close above
   │ 5 Structure agrees    │ ▢ │        │ 5 Structure agrees    │ ▢ │  1H still bearish
   │ 6 ADR room ≥ target   │ ▢ │        │ 6 ADR room ≥ target   │ ▣ │  ADR 22% used
   ├───────────────────────┼───┤        ├───────────────────────┼───┤
   │ TOTAL                 │ / │        │ TOTAL             5/6 │ ✔ │ → full size,
   └───────────────────────┴───┘        └───────────────────────┴───┘   but B-grade on #5
```

The scorecard exists to defeat A7 (execution inconsistency). Logging the score on every trade
also produces the dataset that tells you **which confirmations actually pay** — regress
realised R on the six indicator variables after 100 trades and delete the ones with no
coefficient.

---

## 3. Position sizing

### General formula

```
                     equity × risk_fraction
position_size = ─────────────────────────────────
                 stop_distance × value_per_point
```

### FX-specific

```
lots = (equity × risk%) / (stop_pips × pip_value_per_lot)
```

**Worked example.** Equity $25,000; risk 1% = $250. EUR/USD, entry 1.08420, stop 1.08240 →
stop = 18 pips. Standard-lot pip value = $10.

```
lots = 250 / (18 × 10) = 1.39 standard lots
```

Now apply R21: T1 at 1.08780 = 36 pips = **2.0 R** ✔ — the trade qualifies. Had T1 been only 30
pips (1.67 R), the trade is rejected regardless of how good the pattern looked.

### Why stop-first sizing matters

```
   FIXED-SIZE (wrong)                 FIXED-RISK (right)
   ────────────────────                ──────────────────
   1 lot every trade                   size varies, risk constant
   10-pip stop  →  $100 risk           10-pip stop  →  2.50 lots  → $250
   50-pip stop  →  $500 risk           50-pip stop  →  0.50 lots  → $250
   Risk varies 5×; one wide-stop       Every loss is identical; the
   trade wipes out five wins.          equity curve reflects edge, not
                                       stop-width luck.
```

---

## 4. Expectancy — does the system make money?

Using **R multiples** (profit ÷ initial risk), expectancy per trade is:

```
E[R] = W × R_win − (1 − W) × R_loss        with R_loss = 1 by construction
     = W × R_win − (1 − W)
```

**Break-even win rate** for a given payoff:

```
W* = 1 / (1 + R_win)
```

| Average winner | Break-even win rate | Win rate needed for E[R] = +0.3 |
|---|---|---|
| 1.0 R | 50.0% | 65.0% |
| 1.5 R | 40.0% | 52.0% |
| **2.0 R** | **33.3%** | **43.3%** |
| 3.0 R | 25.0% | 32.5% |
| 4.0 R | 20.0% | 26.0% |

![Expectancy and drawdown arithmetic](figures/expectancy_math.png)

This table is the argument for R21. A 1:2 minimum means you can be **wrong 56% of the time** and
still compound. It also means a claimed "85% win rate" system with 0.3 R winners
(E[R] = 0.85 × 0.3 − 0.15 = **+0.105**) is worse than a 45% system at 2 R
(E[R] = 0.45 × 2 − 0.55 = **+0.35**).

### Costs are not optional in this calculation

```
E_net[R] = E[R] − (spread + commission + expected_slippage) / stop_distance
```

With an 18-pip stop and 1.2 pips of round-trip cost, you lose **0.067 R per trade** — roughly
20% of a +0.35 R edge. At session opens, spreads on major pairs commonly double. This is
Assumption A4 turned into a number, and it is why S1 (small stop, session open) is more
cost-sensitive than S7 (wider stop, mid-session).

---

## 5. Drawdown reality

For a system with win rate `W`, the probability of at least one losing streak of length `k`
in `n` trades is approximately `1 − (1 − (1−W)^k)^(n−k+1)`.

| Win rate | Expected longest losing streak in 200 trades | In 1,000 trades |
|---|---|---|
| 40% | ~9 | ~12 |
| 50% | ~7 | ~9 |
| 60% | ~5 | ~7 |

At 1% risk, a 9-trade losing streak is a **~9% drawdown** — normal, survivable, and
psychologically brutal. At 3% risk it is ~24%, requiring a 32% gain to recover. **R19 is not
conservatism; it is the condition under which the streak stays survivable.** (A11)

```
  Equity impact of a 9-loss streak, by risk-per-trade

  1%  ███░░░░░░░░░░░░░░░░░  −8.6%    recover with +9.4%
  2%  ██████░░░░░░░░░░░░░░  −16.6%   recover with +19.9%
  3%  █████████░░░░░░░░░░░  −24.0%   recover with +31.6%
  5%  ████████████████░░░░  −37.0%   recover with +58.7%
  10% ████████████████████  −61.3%   recover with +158.6%
```

---

## 6. The validation ladder

No rule set earns real size until it has climbed all four rungs. R19's tighter 0.5% applies
until rung 4.

```mermaid
flowchart LR
    R1["<b>1. Codify</b><br/>Every rule numeric<br/>Scorecard printed<br/><i>no market contact</i>"]
    R2["<b>2. Backtest</b><br/>Ch. 05 protocol<br/>≥ 200 signals<br/>costs included"]
    R3["<b>3. Forward paper</b><br/>40 sessions<br/>logged in real time<br/>screenshots at entry"]
    R4["<b>4. Micro live</b><br/>0.25% risk, 50 trades<br/>compare to paper stats"]
    R5["<b>5. Full size</b><br/>1% risk<br/>quarterly re-validation"]
    R1 --> R2 --> R3 --> R4 --> R5
    R2 -.->|"expectancy ≤ 0 after costs"| KILL["Delete the setup.<br/>Do not re-optimise<br/>on the same data."]
    R3 -.->|"paper ≠ backtest"| KILL2["A7/A8 leak —<br/>rules are not<br/>as objective as you thought"]
```

The dashed arrows are the ones that get skipped, and skipping them is the single most common
reason a well-taught framework loses money in practice.

---

**Next:** [05 — Testing BTMM with Data →](05-testing-btmm-with-data.md)
