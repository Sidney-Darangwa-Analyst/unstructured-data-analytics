# 03 — Toolkit & Setups

Chapter 02 said *where and when* to look. This chapter says *what to look at* and *what to
trade*. Three parts: the indicator stack, the confirmation patterns, and the seven named setups.

---

## 1. The EMA stack ("the condiments")

BTMM charts carry five exponential moving averages. The food nicknames are how the community
talks, so they are given here — but the analytical content is the **state** of the stack, not
the specific periods (H7 🟡).

| EMA | Nickname ⚠ | Applied to | Role |
|-----|-----------|-----------|------|
| **5** | — (fast line) | 5m / 15m | Momentum tracker; not a signal on its own |
| **13** | **"Ketchup"** | all | **The confirmation line.** "No trade without ketchup" — price must close through it in the trade direction |
| **50** | **"Water"** | 15m / 1H | Intraday trend; healthy trends pull back to it and continue |
| **200** | **"Mayo"** | 15m / 1H / 4H | Major intraday bias line; a strong magnet and a strong barrier |
| **800** | **"Mustard"** | 15m / 1H | Long-horizon anchor; roughly the 200 EMA of the next timeframe up |

**⚠ Convention varies.** Colour codes and even which line is "mayo" versus "mustard" differ
between teachers. Fix your own convention once and never change it mid-study.

### Stack states — the only thing you actually read

```
BULL STACK (trend up)      COMPRESSED (no trade)       BEAR STACK (trend down)

  ─────────  5              ≡≡≡≡≡≡≡≡≡  all             ─────────  800
  ─────────  13             ≡≡≡≡≡≡≡≡≡  periods         ─────────  200
  ─────────  50             ≡≡≡≡≡≡≡≡≡  within a        ─────────  50
  ─────────  200            ≡≡≡≡≡≡≡≡≡  few pips        ─────────  13
  ─────────  800                                       ─────────  5

  price above all           price weaving              price below all
  → longs only              → accumulation; wait       → shorts only
```

| State | Definition (codifiable) | Action |
|---|---|---|
| **Stacked bull** | `EMA5 > EMA13 > EMA50 > EMA200 > EMA800` | Take longs only; fade nothing |
| **Stacked bear** | reverse inequality | Take shorts only |
| **Compressed** | `(max(EMAs) − min(EMAs)) < k × ATR(14)`, typically `k ≈ 0.5` | Accumulation — no directional trade; mark the range |
| **Crossing** | 13 crosses 50, or price closes through 200 | Transition; wait for the first pullback to confirm |

That `k × ATR` definition is the version you can actually put in code — see Chapter 05.

---

## 2. Supporting indicators

### ADR — Average Daily Range

```
ADR(n) = mean over the last n complete days of (High_d − Low_d)      typically n ∈ {5, 10, 20}

ADR_used(t) = (High_today(t) − Low_today(t)) / ADR(n)
ADR_room(t) = max(0, ADR(n) − (High_today(t) − Low_today(t)))
```

| `ADR_used` | Interpretation | Rule |
|---|---|---|
| < 0.30 | Day barely started; range still building | Full-size setups allowed |
| 0.30 – 0.60 | Expansion phase | Best continuation window |
| 0.60 – 0.80 | Late in range | Targets only; no new continuation entries |
| > 0.80 | Range likely exhausted | Reversal setups only, or stand down |

![ADR conditional remaining range](figures/adr_conditional_range.png)

⚠ ADR is a *prior*, not a wall (H8). On news and trend days, ranges routinely reach 150–200%
of the 20-day ADR. The correct use is *reward-to-risk sizing*, not prediction.

### TDI / momentum divergence

The Traders Dynamic Index (an RSI with a signal line and volatility bands) is the conventional
BTMM oscillator, but any bounded momentum oscillator works. Its only job:

- **Regular divergence** — price makes a higher high, oscillator makes a lower high → the
  second push is weak → supports a PFH.
- **Hidden divergence** — price makes a higher low, oscillator makes a lower low → continuation.

Divergence is a **confirmation, never a trigger.** It has no timing content on its own.

### Previous-day and session reference levels

Mark these before every session; they are the liquidity map (H2):

- Previous day high / low / close
- Asian session (box) high / low
- London session high / low
- Current-week high / low
- Round numbers (`x.x000` and `x.x050`)

---

## 3. Reversal confirmation patterns

These are the candlestick signatures BTMM uses to confirm that a sweep has been rejected. All
are standard price-action patterns under BTMM naming.

| Pattern | Shape | Definition | Strength |
|---|---|---|---|
| **Railroad tracks** | `█ ▐` | Two adjacent near-full-body candles of opposite colour and similar size | High |
| **Tweezer top/bottom** | `┬┬` | Two or more candles with near-identical highs (or lows), long wicks | High at a swept level |
| **Shift candle** | `▌→` | A candle that closes decisively through the 13 EMA after a sweep | **The core trigger** |
| **Morning / evening star** | `█ ▪ █` | Three-candle reversal: impulse, small indecision body, opposite impulse | Medium-high |
| **Head & shoulders (M/W)** | see Ch. 02 | Three-push variant of the peak formation | High, slow |
| **Engulfing / outside bar** | `▐█▌` | Candle body fully engulfs the prior body against the sweep | Medium |

**Codifiable trigger (use this, not the vibes version):**

```
LONG TRIGGER at a swept level, all on the 5m or 15m chart:
  1. low[t]  <  level              (the sweep happened)
  2. close[t] > level              (it was rejected)
  3. close[t] > EMA13[t]           (ketchup confirmation)
  4. close[t] > open[t]            (bullish body)
  5. (close[t] − low[t]) / (high[t] − low[t]) > 0.6     (rejection wick)
```

Short trigger is the mirror. Everything is measurable — which means it is backtestable, which
is the entire point of Chapter 05.

---

## 4. The seven setups

### S1 — Stop Hunt at Level 2 *(the flagship)*

| | |
|---|---|
| **Thesis** | The first break of the accumulation range in the London window is the trap (H5). |
| **Context** | Asian box formed and marked; EMAs compressed; 02:00–04:00 ET. |
| **Trigger** | Sweep of `box_low` (long) or `box_high` (short) + rejection candle + 13 EMA reclaim. |
| **Stop** | Beyond the sweep wick + spread + 2–3 pip buffer. |
| **Target** | T1 = opposite side of the box; T2 = prior-day extreme or 60–70% ADR. |
| **Invalidation** | Close beyond the sweep wick; or 03:30 passes with no reclaim. |
| **Typical R** | 1:2 to 1:4 — the stop sits just past the wick, so on a full trend day T2 can run further (see the Ch. 02 §7 schematic). The same small stop makes the setup the most spread-sensitive in the book. |

```
        box high ═══════════════════════════════ ← T1
                  ▪ ▪ ▪ ▪ ▪ ▪ ▪ ▪
        box low  ══════════╤════════════  ▲ entry on 13 EMA reclaim
                            ╲            ╱
                             ╲__▼__     ╱   ← sweep + rejection
                             stop ──────
```

### S2 — Second Leg Out of Consolidation

| | |
|---|---|
| **Thesis** | After the first impulse out of a range, price retraces to the 13/50 EMA and delivers a second, equal-or-larger leg. |
| **Context** | Stack already fanned; first leg complete; pullback holds above the 50 EMA. |
| **Trigger** | Rejection candle at the 13 or 50 EMA + close back in trend direction. |
| **Stop** | Below the pullback low (long). |
| **Target** | Measured move — projection of leg 1 length from the pullback low. |
| **Note** | The most *reliable* setup in a trending regime, and the one most dependent on H4 timing (works best 08:00–11:00 ET). |

### S3 — Brinks Trade ⚠

| | |
|---|---|
| **Thesis** | A short reversal window immediately preceding a major session open. |
| **Context** | The 15 minutes before the session anchor (commonly 03:00 / 10:00 / 16:00 ET). |
| **Trigger** | Sharp spike into a level within that window, reversing on the open. |
| **Stop** | Beyond the spike. |
| **Target** | Session range expansion. |
| **⚠** | Times are the most disputed convention in BTMM. Verify empirically on your instrument before allocating to it. |

### S4 — Safety Trade (failed-break re-entry)

| | |
|---|---|
| **Thesis** | A break of the range that fails to attract follow-through reverts through the whole range. |
| **Context** | Break occurred, but price closed back inside the range within 1–3 candles. |
| **Trigger** | Close back inside + 13 EMA reclaim. |
| **Stop** | Beyond the failed-break extreme. |
| **Target** | The opposite side of the range (a full range traverse). |
| **Note** | This is S1 generalised beyond the London window; lower win rate, larger R. |

### S5 — Peak Formation Reversal (M / W)

| | |
|---|---|
| **Thesis** | A cycle extreme is marked by two pushes, a liquidity sweep on the second, and momentum divergence. |
| **Context** | ADR > 70% used; Level 4; late in the cycle. |
| **Trigger** | Neckline break, or 13 EMA loss after the second push. |
| **Stop** | Beyond the second push wick. |
| **Target** | Neckline ± pattern height; often the previous session's range. |
| **Note** | Highest R:R, lowest hit rate. Requires the pattern to be marked *before* completion (A8). |

### S6 — ADR Exhaustion Fade

| | |
|---|---|
| **Thesis** | Once >80–100% of ADR is consumed with no fresh catalyst, mean reversion is favoured. |
| **Context** | Late NY session; no scheduled release remaining. |
| **Trigger** | Reversal candle at a round number or prior-day extreme, with divergence. |
| **Stop** | Beyond the day's extreme. |
| **Target** | 13/50 EMA on the 15m, or 50% of the day's range. |
| **Warning** | This setup fades a trend. It is the fastest way to lose money on a news day (A6). Never take it without confirming no catalyst remains. |

### S7 — Trend Continuation at the 50 EMA ("water")

| | |
|---|---|
| **Thesis** | In a stacked trend, the 50 EMA is a high-probability continuation zone. |
| **Context** | Full bull or bear stack; ADR < 60% used. |
| **Trigger** | Touch of the 50 EMA + reversal candle + 13 EMA reclaim in trend direction. |
| **Stop** | Beyond the 200 EMA or the pullback extreme, whichever is nearer. |
| **Target** | Prior swing extreme, then ADR completion. |
| **Note** | The lowest-drama setup, and the one that survives best when H3/H6 are deleted. |

---

## 5. Setup selection map

```mermaid
flowchart TD
    START["Session prep done<br/>levels marked, ADR computed"] --> Q1{"EMA stack state?"}
    Q1 -->|Compressed| Q2{"In 02:00–04:00 or<br/>08:00–09:00 ET window?"}
    Q2 -->|Yes| S1["<b>S1 Stop Hunt</b>"]
    Q2 -->|No| Q3{"Range broken<br/>then reclaimed?"}
    Q3 -->|Yes| S4["<b>S4 Safety Trade</b>"]
    Q3 -->|No| WAIT["No trade — wait"]
    Q1 -->|Stacked| Q4{"ADR used?"}
    Q4 -->|"&lt; 60%"| Q5{"Pullback to EMA?"}
    Q5 -->|"13 EMA, first pullback"| S2["<b>S2 Second Leg</b>"]
    Q5 -->|"50 EMA, established trend"| S7["<b>S7 50 EMA Continuation</b>"]
    Q5 -->|No pullback yet| WAIT
    Q4 -->|"60–80%"| MANAGE["Manage open trades only<br/>no new continuation entries"]
    Q4 -->|"&gt; 80%"| Q6{"Peak formation<br/>+ divergence?"}
    Q6 -->|Yes| S5["<b>S5 Peak Reversal</b>"]
    Q6 -->|"No, but at a<br/>major level"| S6["<b>S6 ADR Fade</b><br/>half size, news-checked"]
    Q6 -->|No| WAIT
```

Print this. It converts a discretionary framework into a decision procedure — which is a
precondition for both consistency (A7) and backtesting (Chapter 05).

---

## 6. Setup comparison

| Setup | Regime | Window (ET) | Typical R:R | Hit-rate character | Dependence on 🔴 hypotheses |
|---|---|---|---|---|---|
| S1 Stop hunt | Range → break | 02:00–04:00 | 1:2 – 1:4 | Medium | Low (H2 + H4 only) |
| S2 Second leg | Trending | 03:00–11:00 | 1:2 – 1:3 | Medium-high | Low |
| S3 Brinks ⚠ | Any | Pre-open 15m | 1:2 | Unverified | **High** (contested timing) |
| S4 Safety | Failed break | Any | 1:3 – 1:5 | Low-medium | Low |
| S5 Peak reversal | Exhausted | Late NY | 1:3 – 1:6 | Low | Medium (cycle framing) |
| S6 ADR fade | Exhausted | 11:00–16:00 | 1:2 | Low | Medium (H8 misuse risk) |
| S7 50 EMA | Trending | 03:00–11:00 | 1:2 – 1:3 | High | **Lowest** |

If you keep only two setups, keep **S1 and S7**: they lean on the green-graded hypotheses and
nothing else.

---

**Next:** [04 — Rules & Risk →](04-rules-and-risk.md)
