# 02 — The Market Maker Cycle

This chapter describes the *mechanics* BTMM claims to observe: the intraday AMD sequence, the
three-level model, the session clock, the multi-day cycle, and the peak formations that mark
cycle extremes. Read it as a **map of where to look**, with Chapter 01's evidence grades kept
in mind — the clock (H4) and the liquidity pools (H2) are the load-bearing parts.

---

## 1. AMD — the three phases

Every BTMM structure, on every timeframe, is the same three-act play.

| Phase | Alias | What price does | What it is for | Typical window (NY time) |
|-------|-------|-----------------|----------------|--------------------------|
| **A — Accumulation** | Level 1, "the box", consolidation | Narrow range, low volatility, overlapping bars | Builds the order cluster on both sides of the range | 19:00 – 02:00 (Asian session) |
| **M — Manipulation** | Level 2, "the stop hunt", the trap | Sharp break of the range, then rejection wick | Harvests the cluster; fills size against panicked flow | 02:00 – 04:00 (London open) |
| **D — Distribution** | Level 3, "the real move", the trend leg | Extended directional run, EMAs fan out | Works off inventory into the opposite pool | 08:00 – 12:00 (New York) |

```
PRICE
  ^
  |                                            ┌── D ── target: prior day high / ADR completion
  |                                       ─────┘
  |                                  ─────┘
  |            ┌─── A ───┐      ─────┘
  |      ══════╪═════════╪══════╛           ← range high (buy-side liquidity)
  |            │ ▪ ▪ ▪ ▪ │
  |      ══════╪═════════╪══════════        ← range low  (sell-side liquidity)
  |            └─────────┘  ╲
  |                          ╲___ M ___  ← sweep below the low, then instant rejection
  |                              ▼▲
  +--------------------------------------------------------------> TIME
        Asian session        London open          New York session
        ACCUMULATION         MANIPULATION         DISTRIBUTION
```

The trade is **not** the break. The trade is the *rejection of the break*, entered on
confirmation, targeting the opposite side of the range and beyond.

**⚠ Convention varies.** Some teachers call the sweep "Level 2" and the trend "Level 3"; others
number every consolidation sequentially through the day (Level 1, 2, 3, 4...). The phase names
A/M/D are unambiguous — prefer them.

---

## 2. The session clock

All times are **New York (ET)**, which is the reference frame BTMM assumes (Assumption A1/A2).
GMT/UTC equivalents shift with DST — recompute them, never hard-code.

```
NY time  17:00   19:00        02:00   03:00   05:00   08:00  09:30  11:00  12:00        16:00 17:00
         │        │             │       │       │       │      │      │      │            │     │
NEW DAY ─┤        │             │       │       │       │      │      │      │            │     ├─ DAY CLOSE
         │◄─ Asian accumulation ►│◄─ London ─────────────►│◄──── New York ─────►│◄ drift ►│
         │                       │                        │                     │
Vol.     ░░░░░░░░░░▒▒▒▒▒▒▒▒▒▒▒▒▓▓███████▓▓▓▒▒▒▒▒▒▒▓▓██████████████▓▓▓▒▒▒▒░░░░░░░░░░░░░░░░
                                 ▲                        ▲             ▲
                            1st stop hunt           2nd stop hunt   London close
                            (London open)           (NY open)       reversal window
```

| Window (ET) | Name | What BTMM expects | Practical note |
|---|---|---|---|
| **17:00** | Day close / new day | New daily candle; ADR counter resets | Everything downstream depends on this being your broker's daily close (A1) |
| 19:00 – 02:00 | **Asian range / "the box"** | Accumulation; mark the high and low | Range width is the single best predictor of the day's character |
| **02:00 – 03:00** | **London open stop hunt** | Sweep of the Asian range, most often the *wrong* way first | Highest-probability manipulation window |
| 02:45 / 09:45 / 15:45 | **"Brinks" window** ⚠ | 15-minute pre-session reversal window | Convention varies (some use 03:00/10:00/16:00 as the anchor); test before trusting |
| 03:00 – 05:00 | London expansion | First real directional leg | Frequently the day's high or low is set here |
| **08:00 – 09:00** | **NY open stop hunt** | Second sweep; often takes out the London extreme | The "second leg" trade lives here |
| 09:30 | US equity open | Volatility spike on indices and USD pairs | Index CFDs behave differently from FX here |
| 10:00 – 11:30 | NY distribution | Trend continuation toward ADR completion | Best window for continuation targets |
| **11:30 – 12:00** | **London close** | Reversal / retracement of the day's move | Positions unwound as London desks close |
| 12:00 – 16:00 | Afternoon drift | Range contraction, low conviction | Lowest-quality window; most rule books ban new entries |
| 16:00 – 17:00 | Day wrap | Position squaring into the close | Flatten intraday exposure |

The reason the clock matters is not folklore — it is the shape of the intraday volatility
curve, the most replicated fact behind the whole framework (H4 🟢):

![Intraday volatility profile](figures/intraday_volatility_profile.png)

The two orange blocks are BTMM's manipulation windows. Note where the framework *forbids*
trading: the flat stretch after 12:00, where there is little movement to pay for your spread.

**Weekly overlay (⚠ lower confidence):** Monday is treated as accumulation for the week,
Tuesday/Wednesday as the manipulation-and-trend core, Thursday as completion, and Friday as
profit-taking with a London-close reversal bias. Treat this as folklore until you have tested
it on your own instrument (Chapter 05 shows the day-of-week test).

---

## 3. The three levels

```mermaid
flowchart LR
    L1["<b>LEVEL 1 — Accumulation</b><br/>Tight range, EMAs compressed<br/>Both liquidity pools built<br/>NO TRADE ZONE"]
    L2["<b>LEVEL 2 — Manipulation</b><br/>Range broken, stops taken<br/>Rejection wick + reversal candle<br/>13 EMA reclaimed<br/><b>ENTRY ZONE</b>"]
    L3["<b>LEVEL 3 — Distribution</b><br/>EMAs fan and stack<br/>Trend leg toward ADR / prior-day extreme<br/><b>TARGET ZONE</b>"]
    L4["<b>LEVEL 4 — Completion</b><br/>Peak formation, divergence<br/>ADR &gt; 80% used<br/><b>EXIT / REVERSE ZONE</b>"]
    L1 --> L2 --> L3 --> L4
    L4 -. "new cycle begins" .-> L1
```

Operationally, the levels answer one question each:

| Level | Question | If yes... |
|-------|----------|-----------|
| 1 | Is price *building* a range? | Stand down. Mark the boundaries. |
| 2 | Has an obvious level been swept **and rejected** inside a valid time window? | Look for entry confirmation. |
| 3 | Is structure expanding with room left in ADR? | Hold / trail toward target. |
| 4 | Is a peak formation printing with ADR exhausted? | Take profit; consider the reversal setup. |

---

## 4. Peak formations: PFH and PFL

A **Peak Formation High (PFH)** is the structure that marks a cycle top; a **Peak Formation Low
(PFL)** marks a cycle bottom. They are the anchors for both targets and reversal trades.

A textbook PFH has four components:

1. **Two pushes** into the same area (the M shape) — the second push takes out the first high
   by a small margin (the sweep) and fails to hold.
2. **A break of the neckline** — the swing low between the two pushes.
3. **Momentum divergence** — the second push makes a higher price high on a lower oscillator
   high (TDI / RSI / stochastic).
4. **A reversal candle pattern** at the second push (Chapter 03).

```
   M PATTERN  (PFH — bearish)                W PATTERN  (PFL — bullish)

        ①        ②  ← sweep of ①                  neckline
        /\      /\   (stop hunt)          ─────────┬────────
       /  \    /  \                                │      /
      /    \  /    \                          \    │     /
─────/──────\/──────\──── neckline             \   │    /
    /       ▲        \                          \  │   /
   /   (swing low)    \                          \ │  /
  /                    \                          \│ /
 /                      ▼ target = neckline        ▼▼  ← ② sweeps ① low, fails
                          minus M height          ① ②      (stop hunt)

 Entry: on neckline break OR on the                Entry: mirror image
 13 EMA reclaim after the sweep of ①               Stop: below the ② wick
 Stop: above the ② wick + spread                   Target: neckline + W height
```

![Peak formations: M and W](figures/peak_formations.png)

**⚠ Warning on A8 (hindsight labelling).** An M pattern is only tradeable if you marked push ①
and the neckline *before* push ② completed. Marking both after the fact converts a coin flip
into a "setup". Chapter 07's journal schema has a field for exactly this.

---

## 5. The three-day cycle

The most-quoted and least-supported part of the framework (H6 🔴). Presented here because you
will meet it constantly — and because it is genuinely useful as a *narrative locator* even
though it fails as a *timing rule*.

```mermaid
flowchart LR
    D1["<b>DAY 1 — Accumulation</b><br/>Range-bound, low ADR usage<br/>EMAs compressed<br/><i>PFL forms = cycle low</i>"]
    D2["<b>DAY 2 — Manipulation + trend</b><br/>Prior-day extreme broken and held<br/>EMAs stack and fan<br/><i>the cleanest continuation day</i>"]
    D3["<b>DAY 3 — Distribution</b><br/>Extension into the opposite pool<br/>Divergence, ADR exhausted<br/><i>PFH forms = reversal risk</i>"]
    D1 --> D2 --> D3
    D3 -. "or day 4, or day 2 — the count<br/>is stretched to fit, which is<br/>exactly why H6 is unfalsifiable" .-> D1
```

| Cycle day | Character | What to do |
|---|---|---|
| **Day 1** | Range-bound, low ADR usage, EMAs compressed. Cycle extreme (PFL/PFH) forms. | Trade the *sweep of the extreme*, small size, quick targets. |
| **Day 2** | Expansion. Prior-day extreme is broken and holds. EMAs stack. | The highest-quality continuation day. Trail, don't fade. |
| **Day 3** | Extension into the opposite pool, momentum divergence, ADR exhaustion. | Take profit early; look for the peak formation reversal. |

**How it fails.** Cycles do not obligingly last three days — the count is stretched to four or
five ("extended cycle") or compressed to two whenever price disagrees. That elasticity is what
makes H6 unfalsifiable as normally stated. **Rule of thumb:** never *enter* because of a cycle
count; only ever *reduce size or tighten targets* because of one.

---

## 6. Fractality — the same shape at every scale

BTMM applies AMD identically across timeframes, which is where multi-timeframe alignment comes
from:

| Timeframe | What it defines | Use |
|---|---|---|
| **Daily** | The cycle, the ADR, prior-day high/low | Bias only |
| **4H / 1H** | Level structure, the swing being traded, the major EMA stack | Direction filter |
| **15m** | The primary BTMM chart: EMA stack, peak formations, session ranges | Setup identification |
| **5m** | Entry trigger, 13 EMA reclaim, reversal candle | Execution only |
| **1m** | Stop-loss refinement | Optional; noise-prone |

**Alignment rule.** A setup is only "A-grade" when the 15m manipulation resolves *in the
direction of* the 1H/4H structure. Counter-structure sweeps are B-grade: smaller size, first
target only.

```mermaid
flowchart TD
    D["Daily: bias + ADR budget"] --> H1["1H/4H: is structure expanding or ranging?"]
    H1 --> M15["15m: has a level been swept and rejected in a valid window?"]
    M15 --> M5["5m: reversal candle + 13 EMA reclaim = trigger"]
    M5 --> EX["Execute with Chapter 04 risk rules"]
    H1 -.->|"ranging"| SIZE["Half size, first target only"]
    SIZE --> EX
```

---

## 7. Putting the day together — a worked schematic

The figure below (generated by [`scripts/btmm_figures.py`](scripts/btmm_figures.py)) shows an
idealised bullish BTMM day: the Asian box, the London sweep of the box low, the 13 EMA reclaim,
and distribution into ADR completion during New York.

![Idealised BTMM day](figures/btmm_day_cycle.png)

Reading it left to right:

1. **19:00–02:00** — Asian box forms. Mark `box_high` and `box_low`. EMAs compress. No trade.
2. **02:20** — Price breaks `box_low` by ~7 pips, wicks, and closes back inside. Sell stops
   harvested. This is Level 2 / the manipulation.
3. **03:00** — 5m candle closes back above the 13 EMA → **trigger**. Stop goes below the sweep
   wick plus spread; risk is ~9 pips, so T1 at `box_high` is already 2.4R (clearing R21).
4. **03:00–05:00** — London expansion; first target at `box_high` is reached.
5. **08:00–11:00** — NY distribution; second target at prior-day high / 70% of ADR.
6. **11:00** — ADR ~80% consumed, momentum divergence appears at the PFH → exit.

The large R multiple at T2 is not a promise — it is the arithmetic of a small stop on a day
that trends. The same 9-pip stop is what makes this setup fragile to spread (A4): see
Chapter 04 §4.

Note that steps 1, 2 and 6 are the ones with real evidential support (H2, H4, H8). Steps 3–5
are execution craft.

---

**Next:** [03 — Toolkit & Setups →](03-toolkit-and-setups.md)
