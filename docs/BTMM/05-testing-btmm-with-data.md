# 05 — Testing BTMM with Data

This is the chapter that turns a discretionary framework into an empirical question. Every
hypothesis from Chapter 01 gets a null, a test statistic, and enough code to run it.

> **The governing principle:** you are not trying to prove BTMM works. You are trying to find
> the smallest subset of it that survives an honest attempt to kill it.

---

## 1. From hypothesis to null

| Hyp. | Null hypothesis `H₀` | Test statistic | Test |
|---|---|---|---|
| **H2** Stop clustering | Reversal frequency after penetrating a *marked* level equals that after penetrating a *placebo* level matched on time-of-day and volatility | Difference in reversal rates `Δp` | Two-proportion test + matched-placebo permutation |
| **H4** Seasonality | Mean absolute 15-minute return is constant across the 96 intraday buckets | `F` from bucket dummies | OLS on bucket dummies with HAC (Newey–West) errors; block bootstrap |
| **H5** AMD sequencing | `P(first break of Asian range reverses) = P(it continues)` | Reversal rate vs 0.5 | Binomial test, stratified by range width quintile |
| **H6** 3-day cycle | Daily returns have no 3-day periodic component; day-type transitions are i.i.d. | Spectral density at f = 1/3; χ² on transition matrix | Periodogram + χ² test of independence |
| **H7** EMA structure | Post-trigger returns are equal for period 13 and for neighbouring periods 8–21 | Sharpe of parameter grid | Parameter-surface sweep; deflated Sharpe ratio |
| **H8** Bounded range | `E[remaining range \| range so far]` is constant | Slope of conditional expectation | Quantile regression of remaining range on range-so-far |

---

## 2. Data requirements

| Item | Requirement | Why |
|---|---|---|
| Granularity | **1-minute or 5-minute OHLC**, minimum 3 years | Sweeps are wick-level events; 15m bars hide them |
| Timezone | Timestamps in UTC, converted to `America/New_York` **with DST** | A1/A2 — the whole session framework depends on it |
| Session close | Daily bars aggregated on a **17:00 ET** boundary, not midnight UTC | ADR and prior-day levels change materially otherwise |
| Spread | Bid/ask or at least a time-of-day spread model | Costs concentrate exactly where S1 trades (A4) |
| Calendar | High-impact event timestamps | Required to implement R7 in the backtest, not just live |
| Instruments | ≥ 4 uncorrelated symbols | One-symbol results are not evidence |

**Minimum honest sample:** ≥ 200 independent signals *per setup, per instrument*. Below that,
a 10-percentage-point difference in win rate is inside the noise band.

---

## 3. Feature engineering

The code below is deliberately plain `pandas` so it can be dropped into a notebook alongside
the rest of this repository.

### 3.1 Sessions and the BTMM trading day

```python
import numpy as np
import pandas as pd

NY = "America/New_York"

def add_btmm_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """df: DatetimeIndex in UTC, columns [open, high, low, close]."""
    out = df.copy()
    ny = out.index.tz_convert(NY)
    out["ny_time"] = ny
    out["ny_hour"] = ny.hour + ny.minute / 60.0

    # BTMM trading day rolls at 17:00 ET, so shift 7h and take the date.
    out["btmm_day"] = (ny + pd.Timedelta(hours=7)).normalize().date

    h = out["ny_hour"]
    out["session"] = np.select(
        [(h >= 19) | (h < 2), (h >= 2) & (h < 8), (h >= 8) & (h < 17)],
        ["asia", "london", "newyork"],
        default="wrap",
    )
    out["window_london_hunt"] = (h >= 2) & (h < 4)
    out["window_ny_hunt"] = (h >= 8) & (h < 9)
    out["window_dead"] = (h >= 12) & (h < 16)
    return out
```

### 3.2 The Asian box and ADR

```python
def asian_box(df: pd.DataFrame) -> pd.DataFrame:
    """One row per BTMM day: the accumulation range to be swept."""
    asia = df[df["session"] == "asia"]
    box = asia.groupby("btmm_day").agg(box_high=("high", "max"),
                                       box_low=("low", "min"))
    box["box_width"] = box["box_high"] - box["box_low"]
    return box

def daily_bars(df: pd.DataFrame) -> pd.DataFrame:
    d = df.groupby("btmm_day").agg(d_open=("open", "first"), d_high=("high", "max"),
                                   d_low=("low", "min"), d_close=("close", "last"))
    d["range"] = d["d_high"] - d["d_low"]
    for n in (5, 10, 20):
        # shift(1): today's ADR must use only completed prior days (no look-ahead)
        d[f"adr{n}"] = d["range"].shift(1).rolling(n).mean()
    d["adr"] = d[["adr5", "adr10", "adr20"]].min(axis=1)   # R3
    d["prev_high"], d["prev_low"] = d["d_high"].shift(1), d["d_low"].shift(1)
    return d
```

The `shift(1)` before `rolling` is the single most common source of look-ahead bias in
retail backtests. Without it, every ADR-conditioned result is inflated.

### 3.3 EMA stack state

```python
EMA_PERIODS = (5, 13, 50, 200, 800)

def ema_stack(df: pd.DataFrame, k: float = 0.5) -> pd.DataFrame:
    out = df.copy()
    cols = []
    for p in EMA_PERIODS:
        out[f"ema{p}"] = out["close"].ewm(span=p, adjust=False).mean()
        cols.append(f"ema{p}")

    tr = pd.concat([out["high"] - out["low"],
                    (out["high"] - out["close"].shift()).abs(),
                    (out["low"] - out["close"].shift()).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(span=14, adjust=False).mean()

    e = out[cols]
    bull = (e["ema5"] > e["ema13"]) & (e["ema13"] > e["ema50"]) & \
           (e["ema50"] > e["ema200"]) & (e["ema200"] > e["ema800"])
    bear = (e["ema5"] < e["ema13"]) & (e["ema13"] < e["ema50"]) & \
           (e["ema50"] < e["ema200"]) & (e["ema200"] < e["ema800"])
    compressed = (e.max(axis=1) - e.min(axis=1)) < k * out["atr14"]

    out["stack"] = np.select([compressed, bull, bear],
                             ["compressed", "bull", "bear"], default="mixed")
    return out
```

### 3.4 Sweep detection — the operational definition of a stop hunt

```python
def detect_sweeps(df: pd.DataFrame, level: pd.Series, side: str,
                  min_pen: float = 0.0, max_bars: int = 3) -> pd.Series:
    """
    A sweep is: penetration of `level` by at least `min_pen`, followed within
    `max_bars` by a close back on the original side.

    side='below'  -> hunting sell-stops under a low   (bullish sweep)
    side='above'  -> hunting buy-stops above a high   (bearish sweep)
    """
    if side == "below":
        pen = df["low"] < (level - min_pen)
        reclaim = df["close"] > level
    else:
        pen = df["high"] > (level + min_pen)
        reclaim = df["close"] < level

    # reclaim must occur on the penetration bar or within the next `max_bars`
    reclaim_soon = reclaim.rolling(max_bars + 1, min_periods=1).max().shift(-max_bars).fillna(0).astype(bool)
    return pen & reclaim_soon
```

`min_pen` matters: set it to ~0.1 × ATR so that a one-tick brush of the level is not counted
as a liquidity sweep. Report results for several values — if the conclusion only holds at one
`min_pen`, you have found noise, not an effect.

### 3.5 The S1 trigger, fully specified

```python
def s1_signals(df: pd.DataFrame, box: pd.DataFrame, wick_ratio: float = 0.6) -> pd.DataFrame:
    d = df.join(box, on="btmm_day")
    rng = (d["high"] - d["low"]).replace(0, np.nan)

    swept_low = detect_sweeps(d, d["box_low"], "below", min_pen=0.1 * d["atr14"])
    long_sig = (
        swept_low
        & d["window_london_hunt"]                       # R15 / scorecard #1
        & (d["close"] > d["ema13"])                     # scorecard #4 "ketchup"
        & (d["close"] > d["open"])                      # bullish body
        & (((d["close"] - d["low"]) / rng) > wick_ratio)  # rejection wick
    )
    d["signal"] = np.where(long_sig, 1, 0)
    return d
```

Every clause maps to a numbered rule or a scorecard line. That traceability is what makes the
backtest a test *of BTMM* rather than of some adjacent invention.

---

## 4. The tests

### 4.1 H4 — intraday seasonality (run this first)

It is cheap, it is the strongest claim in the framework, and if it fails on your data your
timestamps are wrong.

```python
def intraday_profile(df: pd.DataFrame) -> pd.DataFrame:
    r = np.log(df["close"]).diff().abs()
    bucket = df["ny_time"].dt.hour * 4 + df["ny_time"].dt.minute // 15
    prof = r.groupby(bucket).agg(["mean", "count"])
    prof["norm"] = prof["mean"] / prof["mean"].mean()
    return prof   # expect peaks at buckets ~8-12 (02:00-03:00) and ~32-40 (08:00-10:00)
```

Test with an OLS of `|r|` on bucket dummies using HAC standard errors; a flat profile means
your data is not in the timezone you think it is. The shape you are looking for is the one
schematised in [Chapter 02](02-market-maker-cycle.md#2-the-session-clock) — if your peaks land
somewhere else, your session windows need to move, not the theory.

### 4.2 H2 / H5 — the sweep-reversal effect vs. a matched placebo

The naive statistic ("70% of sweeps reverse!") is meaningless without a baseline, because
*any* level in a mean-reverting series shows reversals. The correct design:

```python
def matched_placebo_test(df, real_levels, n_draws=1000, rng=np.random.default_rng(0)):
    """
    For each real level event, draw a placebo level at the same time-of-day
    and the same distance-in-ATR from price, but at an arbitrary price offset.
    Compare reversal rates.
    """
    real = reversal_rate(df, real_levels)
    placebo = []
    for _ in range(n_draws):
        fake = perturb_levels(real_levels, rng)   # same timing, shifted price
        placebo.append(reversal_rate(df, fake))
    placebo = np.array(placebo)
    p_value = (placebo >= real).mean()
    return real, placebo.mean(), p_value
```

**Interpretation.** If `real ≈ placebo`, H2 has no content on your instrument and every setup
built on it is trading noise. If `real − placebo` is 5–15 percentage points with `p < 0.01`
across instruments, you have located the framework's actual edge.

### 4.3 H6 — the 3-day cycle

```python
from scipy import signal as sp_signal

def cycle_spectrum(daily_close: pd.Series):
    r = np.log(daily_close).diff().dropna()
    f, pxx = sp_signal.periodogram(r - r.mean())
    # A genuine 3-day cycle => a peak at f ≈ 1/3. Compare against an
    # AR(1)-surrogate null built by phase-randomising the series.
    return f, pxx
```

Build the null by **phase randomisation** (surrogate data preserving the autocorrelation
structure) and check whether the observed power at `f = 1/3` exceeds the 95th percentile of
surrogates. On major FX pairs it typically does not. Report that honestly.

### 4.4 H8 — the conditional remaining-range curve

```python
def remaining_range_curve(intraday: pd.DataFrame, daily: pd.DataFrame, bins=20):
    j = intraday.join(daily[["adr"]], on="btmm_day")
    run_hi = j.groupby("btmm_day")["high"].cummax()
    run_lo = j.groupby("btmm_day")["low"].cummin()
    used = (run_hi - run_lo) / j["adr"]
    final = j.groupby("btmm_day")["high"].transform("max") - \
            j.groupby("btmm_day")["low"].transform("min")
    remaining = (final - (run_hi - run_lo)) / j["adr"]
    return pd.DataFrame({"used": used, "remaining": remaining}) \
             .groupby(pd.cut(used, bins))["remaining"].agg(["mean", "median", "count"])
```

This replaces the folklore "80% rule" with **your instrument's actual curve.** Use the bin
where median remaining range drops below your typical target distance as the true cutoff — it
is rarely exactly 0.8.

---

## 5. Backtest protocol

```mermaid
flowchart TD
    A["Raw 1m data<br/>UTC, bid/ask"] --> B["Timezone + 17:00 ET day roll<br/><i>verify against a known session</i>"]
    B --> C["Feature build<br/>all rolling stats shifted"]
    C --> D["Signal generation<br/>rules only, zero discretion"]
    D --> E["Execution model<br/>next-bar fill, spread, slippage"]
    E --> F["Walk-forward split<br/>train 2y / test 6m, rolled"]
    F --> G["Out-of-sample metrics"]
    G --> H{"Multiple testing<br/>correction applied?"}
    H -->|No| WARN["Any apparent edge<br/>is uninterpretable"]
    H -->|Yes| I["Deflated Sharpe /<br/>White reality check"]
    I --> J{"Expectancy &gt; 0 net of costs<br/>on unseen data?"}
    J -->|Yes| K["Promote to paper trading<br/>Ch. 04 ladder rung 3"]
    J -->|No| L["Delete the setup.<br/>Do NOT re-tune<br/>on the same sample."]
```

### Execution model — the part that decides the result

| Element | Correct treatment | Common error |
|---|---|---|
| Fill price | Next bar's open, or level + slippage | Filling at the signal bar's close (impossible) |
| Spread | Time-of-day dependent, widened at session opens | Constant 1 pip |
| Stop fills | Assume worst-case intrabar path if the bar spans both stop and target | Assuming the target hit first |
| Gaps | Weekend/news gaps fill through the stop | Ignoring gap risk |
| Slippage | ≥ 0.3 pip on stops in fast windows | Zero |

### Metrics to report — all of them, always

| Metric | Why |
|---|---|
| Trade count | Below ~200 nothing is conclusive |
| Win rate, average win/loss in R | Feeds the Chapter 04 expectancy table |
| **E[R] net of costs** | The single number that matters |
| Max drawdown (R and %) | Survivability |
| Sharpe *and* deflated Sharpe | Corrects for the number of configurations tried |
| Longest losing streak | Psychological feasibility |
| Performance by session window | Isolates the H4 contribution |
| Performance by regime (ATR quartile) | Detects A12 regime dependence |

### The five bias traps

1. **Look-ahead** — any statistic that peeks at the current day's completed range. Fix: shift everything.
2. **Survivorship of examples** — courses show winning charts. Your signal generator must emit *every* qualifying instance, including the ugly ones.
3. **Hindsight labelling (A8)** — peak formations must be detected causally, using only bars up to `t`.
4. **Multiple testing** — trying 40 parameter combinations guarantees one with a great Sharpe. Fix: deflated Sharpe ratio, or hold out a final untouched sample.
5. **Discretion leakage (A7)** — if the backtest needs "and it looked clean", the rule is not specified, and live results will not match.

---

## 6. A minimal reproducible study

A defensible BTMM study is roughly 150 lines of code and one table:

```python
results = []
for symbol in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "XAUUSD"]:
    df = add_btmm_calendar(load_1m(symbol))
    df = ema_stack(df)
    daily, box = daily_bars(df), asian_box(df)
    sig = s1_signals(df, box)
    bt = walk_forward_backtest(sig, daily, costs=spread_model(symbol))
    results.append(dict(symbol=symbol, n=bt.n, win=bt.win_rate,
                        ER=bt.expectancy_R, ER_net=bt.expectancy_R_net,
                        dsr=bt.deflated_sharpe))
pd.DataFrame(results)
```

If `ER_net` is positive on **four of five instruments** out-of-sample, with a deflated Sharpe
above zero, BTMM's S1 setup has content on your data. If it is positive on one, you have found
a symbol-specific artefact — and reporting it as validation is how frameworks acquire
undeserved reputations.

---

**Next:** [06 — Evidence & Critique →](06-evidence-and-critique.md)
