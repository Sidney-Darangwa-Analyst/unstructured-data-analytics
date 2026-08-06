"""
Selection-bias statistics for a multi-strategy search.

The request "test many strategies and find one that is really effective" is, in
its naive form, a procedure for manufacturing false positives. If you evaluate
``N`` strategies that all have zero true edge, the *best* of them still posts a
positive Sharpe — and the more you test, the better that best one looks. The
winner's backtest Sharpe is therefore not evidence of anything until it has been
compared against what the best of ``N`` coin flips would have produced.

This module implements the standard correction (Bailey & Lopez de Prado, 2014):

* :func:`probabilistic_sharpe_ratio` — probability the true Sharpe exceeds a
  benchmark, given the observed Sharpe, the sample length, and the *higher
  moments* of the return distribution. Trading returns are skewed and
  fat-tailed; the Gaussian Sharpe t-test overstates significance for exactly the
  negatively-skewed profile that stop-loss strategies produce.
* :func:`expected_max_sharpe` — the Sharpe the best of ``N`` genuinely worthless
  strategies is expected to post, from the expected value of the maximum of ``N``
  draws. This is the bar the winner has to clear.
* :func:`deflated_sharpe_ratio` — the PSR evaluated against that bar. This is the
  number to report as "does this strategy work", and it is usually sobering.

A worked intuition: with 12 candidates whose Sharpes have a cross-sectional
standard deviation of 0.5, the expected maximum under the null is around 0.9.
A winner posting 0.8 has *underperformed* what pure noise would deliver.

Effective vs. nominal trials
----------------------------
``n_trials`` should be the number of *independent* hypotheses, and it must count
every variant ever evaluated — including parameter values discarded along the
way, not just the strategies left in the final table. Highly correlated variants
count for less than one apiece; :func:`effective_number_of_trials` gives a
correlation-based haircut. Under-counting trials is the most common way this
correction is quietly defeated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

EULER_MASCHERONI = 0.5772156649015329


# --------------------------------------------------------------------------- #
# Normal distribution helpers
# --------------------------------------------------------------------------- #
def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# --------------------------------------------------------------------------- #
# Sharpe statistics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SharpeMoments:
    """Observed Sharpe and the higher moments needed to correct it.

    ``sharpe`` is **per observation**, not annualised. Annualising before
    running these tests inflates every result by the annualisation factor and
    makes the output meaningless — deflate first, annualise for presentation.
    """

    sharpe: float
    n_observations: int
    skew: float
    kurtosis: float          # non-excess: a Gaussian has kurtosis 3.0

    @classmethod
    def from_returns(cls, returns: Sequence[float]) -> "SharpeMoments":
        r = np.asarray(returns, dtype="float64")
        r = r[np.isfinite(r)]
        n = r.size
        if n < 3:
            return cls(sharpe=0.0, n_observations=n, skew=0.0, kurtosis=3.0)
        sd = r.std(ddof=1)
        if sd <= 0:
            return cls(sharpe=0.0, n_observations=n, skew=0.0, kurtosis=3.0)
        centred = r - r.mean()
        # Population moments, matching the convention in the source paper.
        m2 = float((centred**2).mean())
        m3 = float((centred**3).mean())
        m4 = float((centred**4).mean())
        return cls(
            sharpe=float(r.mean() / sd),
            n_observations=int(n),
            skew=m3 / m2**1.5 if m2 > 0 else 0.0,
            kurtosis=m4 / m2**2 if m2 > 0 else 3.0,
        )


def probabilistic_sharpe_ratio(
    moments: SharpeMoments, benchmark_sharpe: float = 0.0
) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sharpe``.

    ``PSR = Z[ (SR - SR*) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2) ]``

    The denominator is the point of the whole exercise. Negative skew (large
    rare losses — precisely the shape a wide stop produces) *increases* the
    standard error of the Sharpe estimate, so a strategy with an attractive mean
    and an ugly tail is less significant than its t-statistic suggests.
    """
    sr, t = moments.sharpe, moments.n_observations
    if t < 3:
        return float("nan")
    variance_term = (
        1.0
        - moments.skew * sr
        + ((moments.kurtosis - 1.0) / 4.0) * sr**2
    )
    if variance_term <= 0:
        return float("nan")
    z = (sr - benchmark_sharpe) * math.sqrt(t - 1) / math.sqrt(variance_term)
    return norm_cdf(z)


def expected_max_sharpe(sharpe_stdev: float, n_trials: int) -> float:
    """Expected maximum Sharpe across ``n_trials`` strategies with zero true edge.

    From the expected value of the maximum of ``N`` independent draws:

    ``E[max] ~= sd * [ (1-g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N*e)) ]``

    with ``g`` the Euler-Mascheroni constant. ``sharpe_stdev`` is the
    cross-sectional standard deviation of the Sharpes actually observed across
    the trials — it calibrates how much dispersion the search space generates.

    This grows with ``N``: the more you search, the more impressive a worthless
    winner looks, and this quantifies exactly how much.
    """
    if n_trials < 2:
        return 0.0
    if sharpe_stdev <= 0:
        return 0.0
    return sharpe_stdev * (
        (1.0 - EULER_MASCHERONI) * norm_ppf(1.0 - 1.0 / n_trials)
        + EULER_MASCHERONI * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(
    moments: SharpeMoments, sharpe_stdev: float, n_trials: int
) -> float:
    """Probability the winner's edge is real, given that it won a search of ``N``.

    This is :func:`probabilistic_sharpe_ratio` benchmarked against
    :func:`expected_max_sharpe` rather than against zero. Conventional reading:
    below 0.95 the result is not distinguishable from the best of ``N`` lucky
    draws.
    """
    return probabilistic_sharpe_ratio(
        moments, benchmark_sharpe=expected_max_sharpe(sharpe_stdev, n_trials)
    )


def min_track_record_length(
    moments: SharpeMoments, benchmark_sharpe: float = 0.0, confidence: float = 0.95
) -> float:
    """Observations needed for the Sharpe to clear a benchmark at ``confidence``.

    Answers "how much more data do I need before this means anything?" — the
    right response to a promising but short backtest.
    """
    sr = moments.sharpe
    if sr <= benchmark_sharpe:
        return float("inf")
    variance_term = (
        1.0 - moments.skew * sr + ((moments.kurtosis - 1.0) / 4.0) * sr**2
    )
    if variance_term <= 0:
        return float("inf")
    return 1.0 + variance_term * (norm_ppf(confidence) / (sr - benchmark_sharpe)) ** 2


# --------------------------------------------------------------------------- #
# Trial counting
# --------------------------------------------------------------------------- #
def effective_number_of_trials(correlation_matrix: np.ndarray) -> float:
    """Independent-trial count implied by a correlation matrix of trial returns.

    Uses the eigenvalue-dispersion estimator
    ``N_eff = (sum of eigenvalues)^2 / sum of squared eigenvalues``. Twelve
    strategies that are all disguised moving-average crossovers are nowhere near
    twelve independent tests, and pretending otherwise over-deflates the winner;
    twelve genuinely distinct hypotheses are close to twelve.
    """
    matrix = np.asarray(correlation_matrix, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("correlation_matrix must be square")
    if matrix.shape[0] == 0:
        return 0.0
    eigenvalues = np.linalg.eigvalsh(matrix)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    total = eigenvalues.sum()
    if total <= 0:
        return float(matrix.shape[0])
    return float(total**2 / np.sum(eigenvalues**2))


def bonferroni_threshold(alpha: float, n_trials: int) -> float:
    """Per-test significance level controlling family-wise error at ``alpha``."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    return alpha / n_trials


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Benjamini-Hochberg FDR control. Returns a rejection mask aligned to input.

    Less brutal than Bonferroni: it controls the expected *proportion* of false
    discoveries rather than the probability of any, which suits a screening pass
    whose survivors will face out-of-sample validation anyway.
    """
    p = np.asarray(p_values, dtype="float64")
    n = p.size
    if n == 0:
        return []
    order = np.argsort(p)
    thresholds = alpha * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresholds
    rejected = np.zeros(n, dtype=bool)
    if passed.any():
        cutoff = np.max(np.nonzero(passed)[0])
        rejected[order[: cutoff + 1]] = True
    return rejected.tolist()


# --------------------------------------------------------------------------- #
# Sample splitting
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Split:
    """An in-sample / out-of-sample index range."""

    name: str
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def holdout_split(n: int, train_fraction: float = 0.6) -> Split:
    """A single chronological train/test split.

    Chronological, never random: shuffling time series data leaks the future
    into the training set through overlapping volatility regimes.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    cut = int(n * train_fraction)
    return Split("holdout", 0, cut, cut, n)


def walk_forward_splits(
    n: int, n_folds: int = 4, train_fraction: float = 0.6, embargo: int = 0
) -> List[Split]:
    """Rolling anchored walk-forward splits.

    ``embargo`` drops bars between train and test. With overlapping indicator
    windows (an EMA200 on M5 spans 1000 M1 bars) the last training bars and the
    first test bars share inputs; the embargo removes that leakage. Set it to at
    least the longest lookback in the strategy.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    splits: List[Split] = []
    fold_size = n // (n_folds + 1)
    if fold_size <= embargo:
        return splits
    for k in range(n_folds):
        train_end = fold_size * (k + 1)
        test_start = min(train_end + embargo, n)
        test_end = min(test_start + fold_size, n)
        if test_end <= test_start:
            break
        splits.append(Split(f"fold_{k + 1}", 0, train_end, test_start, test_end))
    return splits


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def selection_bias_report(
    observed_sharpes: Sequence[float],
    winner_moments: SharpeMoments,
    n_trials: Optional[int] = None,
    effective_trials: Optional[float] = None,
) -> str:
    """Formatted verdict on whether the winner of a search survived selection."""
    sharpes = np.asarray([s for s in observed_sharpes if np.isfinite(s)], dtype="float64")
    n = int(n_trials if n_trials is not None else sharpes.size)
    n_eff = float(effective_trials if effective_trials is not None else n)
    sd = float(sharpes.std(ddof=1)) if sharpes.size >= 2 else 0.0

    bar = expected_max_sharpe(sd, max(int(round(n_eff)), 2))
    psr = probabilistic_sharpe_ratio(winner_moments, 0.0)
    dsr = deflated_sharpe_ratio(winner_moments, sd, max(int(round(n_eff)), 2))
    need = min_track_record_length(winner_moments, bar)

    lines = [
        "=" * 78,
        "  SELECTION-BIAS ADJUSTMENT",
        "=" * 78,
        "",
        f"  Strategies evaluated (nominal)      {n}",
        f"  Effective independent trials        {n_eff:.1f}",
        f"  Cross-sectional s.d. of Sharpes     {sd:.4f}",
        "",
        f"  Winner's per-trade Sharpe           {winner_moments.sharpe:.4f}",
        f"  Winner's skew / kurtosis            "
        f"{winner_moments.skew:.2f} / {winner_moments.kurtosis:.2f}",
        f"  Observations                        {winner_moments.n_observations:,}",
        "",
        f"  E[max Sharpe] under the null        {bar:.4f}   <-- the bar to clear",
        f"  Probabilistic Sharpe (vs 0)         {psr:.4f}",
        f"  DEFLATED Sharpe (vs E[max])         {dsr:.4f}",
        "",
    ]
    if not math.isfinite(need):
        lines.append("  Observations needed to clear the bar: unreachable at this Sharpe.")
    else:
        lines.append(
            f"  Observations needed to clear the bar: {need:,.0f} "
            f"({need / max(winner_moments.n_observations, 1):.1f}x current sample)"
        )
    lines.append("")
    if winner_moments.sharpe <= bar:
        lines.append("  VERDICT: the winner did NOT beat what the best of this many")
        lines.append("           worthless strategies would be expected to post.")
        lines.append("           There is no evidence of an edge here.")
    elif dsr >= 0.95:
        lines.append("  VERDICT: survives selection-bias adjustment at the 95% level.")
        lines.append("           Necessary, not sufficient — it still needs out-of-sample")
        lines.append("           confirmation on data never used for selection.")
    else:
        lines.append("  VERDICT: beats the null bar but does NOT reach 95% confidence.")
        lines.append("           Treat as a hypothesis to test on more data, not a result.")
    lines.append("")
    lines.append("=" * 78)
    return "\n".join(lines)
