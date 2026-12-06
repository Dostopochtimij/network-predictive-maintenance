"""Classification metrics and operating-threshold selection for the PdM business constraints."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET_RECALL = 0.85
MAX_FPR = 0.15
# Business assumption: a missed failure (unplanned downtime, secondary damage) costs about ten
# times more than a false alarm (an unnecessary inspection).
COST_FN = 10.0
COST_FP = 1.0


def expected_cost(y_true, y_pred, per: int = 1000) -> float:
    """Cost of errors per `per` device-days."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / max(1, tn + fp + fn + tp) * per)


def false_positive_rate(y_true, y_pred) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (tn + fp)) if (tn + fp) else 0.0


def classification_report_dict(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": false_positive_rate(y_true, y_pred),
        "cost_per_1000": expected_cost(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        out["pr_auc"] = float(average_precision_score(y_true, y_proba))
        if np.min(y_proba) >= 0 and np.max(y_proba) <= 1:
            out["brier"] = float(brier_score_loss(y_true, y_proba))
    return out


def meets_business_targets(metrics: dict[str, Any]) -> bool:
    return metrics["recall"] >= TARGET_RECALL and metrics["fpr"] < MAX_FPR


def _rates(y_true: np.ndarray, y_proba: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = y_true == 1
    scores_pos, scores_neg = np.sort(y_proba[pos]), np.sort(y_proba[~pos])
    tp = len(scores_pos) - np.searchsorted(scores_pos, thresholds, side="left")
    fp = len(scores_neg) - np.searchsorted(scores_neg, thresholds, side="left")
    recall = tp / max(1, len(scores_pos))
    fpr = fp / max(1, len(scores_neg))
    precision = np.divide(tp, tp + fp, out=np.zeros(len(thresholds)), where=(tp + fp) > 0)
    return recall, fpr, precision


def candidate_thresholds(y_proba: np.ndarray) -> np.ndarray:
    """Fixed grid plus quantiles of the scores: models without class weights put the operating
    point far below 0.005 when positives are 0.4% of the rows."""
    quantiles = np.quantile(y_proba, np.linspace(0.5, 1.0, 1001))
    return np.unique(np.concatenate([np.arange(0.005, 1.0, 0.005), quantiles[quantiles > 0]]))


def select_threshold(
    y_true,
    y_proba,
    folds=None,
    min_recall: float = TARGET_RECALL,
    max_fpr: float = MAX_FPR,
) -> tuple[float, dict[str, Any]]:
    """Operating threshold under the business constraints.

    With `folds` (fold id of every out-of-fold prediction) the constraints must hold in the
    worst fold, not only on average: recall >= min_recall and FPR < max_fpr in every fold.
    Among feasible thresholds the one with the minimal expected error cost (COST_FN * FN +
    COST_FP * FP) is taken. Without a feasible point, the threshold closest to the constraints
    is returned.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    thresholds = candidate_thresholds(y_proba)
    recall, fpr, _ = _rates(y_true, y_proba, thresholds)
    n_pos, n_neg = int((y_true == 1).sum()), int((y_true == 0).sum())
    cost = COST_FN * (1 - recall) * n_pos + COST_FP * fpr * n_neg

    worst_recall, worst_fpr = recall.copy(), fpr.copy()
    if folds is not None:
        folds = np.asarray(folds)
        per_fold = [_rates(y_true[folds == f], y_proba[folds == f], thresholds) for f in np.unique(folds)]
        worst_recall = np.min([r for r, _, _ in per_fold], axis=0)
        worst_fpr = np.max([p for _, p, _ in per_fold], axis=0)

    feasible = (worst_recall >= min_recall) & (worst_fpr < max_fpr)
    if feasible.any():
        idx = int(np.flatnonzero(feasible)[np.argmin(cost[feasible])])
    else:
        dist = np.maximum(0, min_recall - worst_recall) ** 2 + np.maximum(0, worst_fpr - max_fpr) ** 2
        idx = int(np.argmin(dist))

    thr = float(thresholds[idx])
    info = classification_report_dict(y_true, (y_proba >= thr).astype(int), y_proba)
    info.update(threshold=thr, worst_fold_recall=float(worst_recall[idx]), worst_fold_fpr=float(worst_fpr[idx]))
    return thr, info
