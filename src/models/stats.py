"""Statistical tools for hypothesis testing and A/B design (lessons 46-48, 78).

- cluster bootstrap by device (daily rows of one switch are correlated, so devices are resampled);
- exact McNemar test for paired classifiers on the same rows;
- Mann-Whitney U test on cross-validation fold scores;
- two-proportion z-test and sample size for an A/B test.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from src.models.metrics import expected_cost, false_positive_rate


def _unit_index(units: np.ndarray) -> dict[Any, np.ndarray]:
    return {u: np.flatnonzero(units == u) for u in np.unique(units)}


def bootstrap_metric_ci(
    y_true,
    y_score,
    units,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Point estimate and percentile CI of `metric(y_true, y_score)` with devices resampled."""
    y_true, y_score, units = map(np.asarray, (y_true, y_score, units))
    index = _unit_index(units)
    keys = list(index)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        rows = np.concatenate([index[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        if y_true[rows].min() == y_true[rows].max():
            continue
        values.append(metric(y_true[rows], y_score[rows]))
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(metric(y_true, y_score)), "ci_low": float(lo), "ci_high": float(hi)}


def bootstrap_diff_ci(
    y_true,
    score_a,
    score_b,
    units,
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap of metric(B) - metric(A) on the same resampled devices."""
    y_true, score_a, score_b, units = map(np.asarray, (y_true, score_a, score_b, units))
    index = _unit_index(units)
    keys = list(index)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        rows = np.concatenate([index[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        if y_true[rows].min() == y_true[rows].max():
            continue
        diffs.append(metric(y_true[rows], score_b[rows]) - metric(y_true[rows], score_a[rows]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {
        "diff": float(metric(y_true, score_b) - metric(y_true, score_a)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value_one_sided": float((diffs <= 0).mean()),
    }


def mcnemar_exact(y_true, pred_a, pred_b) -> dict[str, float]:
    """Exact McNemar test: b = A wrong & B right, c = A right & B wrong."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int((~a_ok & b_ok).sum())
    c = int((a_ok & ~b_ok).sum())
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"b_only_correct": b, "a_only_correct": c, "p_value": p}


def mann_whitney(scores_a, scores_b, alternative: str = "greater") -> dict[str, float]:
    """H1: scores_a are stochastically greater than scores_b (alternative='greater')."""
    res = stats.mannwhitneyu(scores_a, scores_b, alternative=alternative)
    return {"u_statistic": float(res.statistic), "p_value": float(res.pvalue)}


def recall_binomial_test(y_true, y_pred, target: float) -> dict[str, float]:
    """One-sided exact test H0: recall <= target vs H1: recall > target."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    positives = y_true == 1
    k, n = int((y_pred[positives] == 1).sum()), int(positives.sum())
    return {"detected": k, "positives": n, "p_value": float(stats.binomtest(k, n, target, alternative="greater").pvalue)}


def two_proportion_ztest(success_a: int, n_a: int, success_b: int, n_b: int) -> dict[str, float | None]:
    if n_a == 0 or n_b == 0:
        return {"p_a": success_a / n_a if n_a else None, "p_b": success_b / n_b if n_b else None, "z": None, "p_value": None}
    p_a, p_b = success_a / n_a, success_b / n_b
    pooled = (success_a + success_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se if se > 0 else 0.0
    return {"p_a": p_a, "p_b": p_b, "z": float(z), "p_value": float(2 * (1 - stats.norm.cdf(abs(z))))}


def sample_size_two_proportions(p_base: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Observations per arm to detect an absolute change `mde` of a proportion (two-sided)."""
    p_new = min(0.999, p_base + mde)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p_base + p_new) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p_base * (1 - p_base) + p_new * (1 - p_new))) ** 2
    return int(np.ceil(num / mde**2))


def offline_ab_test(frame: pd.DataFrame, pred_a: str, pred_b: str, target: str, unit_col: str = "device_id") -> dict[str, Any]:
    """Offline proxy of the online A/B test: devices are assigned to arms by id parity
    (sticky assignment, same as the planned online split); arm A is served by model A, arm B by B."""
    arm_b = frame[unit_col] % 2 == 1
    a, b = frame[~arm_b], frame[arm_b]

    def arm_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
        pos = df[target] == 1
        return {
            "units": int(df[unit_col].nunique()),
            "positives": int(pos.sum()),
            "detected": int((df.loc[pos, col] == 1).sum()),
            "negatives": int((~pos).sum()),
            "false_alarms": int((df.loc[~pos, col] == 1).sum()),
            "recall": float((df.loc[pos, col] == 1).mean()),
            "fpr": false_positive_rate(df[target], df[col]),
            "cost_per_1000": expected_cost(df[target], df[col]),
        }

    def unit_costs(df: pd.DataFrame, col: str) -> list[float]:
        return [expected_cost(g[target], g[col]) for _, g in df.groupby(unit_col)]

    sa, sb = arm_stats(a, pred_a), arm_stats(b, pred_b)
    return {
        "arm_a": sa,
        "arm_b": sb,
        "cost_test_by_unit": mann_whitney(unit_costs(a, pred_a), unit_costs(b, pred_b), alternative="greater"),
        "recall_test": two_proportion_ztest(sa["detected"], sa["positives"], sb["detected"], sb["positives"]),
        "fpr_test": two_proportion_ztest(sa["false_alarms"], sa["negatives"], sb["false_alarms"], sb["negatives"]),
    }
