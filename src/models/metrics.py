"""Classification metrics tailored to PdM business constraints."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def false_positive_rate(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = tn + fp
    return float(fp / denom) if denom else 0.0


def classification_report_dict(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": false_positive_rate(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_proba is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            out["roc_auc"] = None
    return out


def select_threshold(
    y_true,
    y_proba,
    min_recall: float = 0.85,
    max_fpr: float = 0.15,
) -> tuple[float, dict[str, Any]]:
    """Pick operating threshold satisfying recall/FPR constraints when possible."""
    thresholds = np.linspace(0.01, 0.99, 99)
    candidates = []
    fallback = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        metrics = classification_report_dict(y_true, y_pred, y_proba)
        metrics["threshold"] = float(t)
        fallback.append(metrics)
        if metrics["recall"] >= min_recall and metrics["fpr"] <= max_fpr:
            candidates.append(metrics)

    if candidates:
        # Maximize F1 among feasible points
        best = max(candidates, key=lambda m: m["f1"])
        return best["threshold"], best

    # Pareto-ish fallback: minimize distance to (recall=min_recall, fpr=max_fpr)
    def dist(m: dict[str, Any]) -> float:
        return (max(0.0, min_recall - m["recall"]) ** 2) + (max(0.0, m["fpr"] - max_fpr) ** 2)

    best = min(fallback, key=dist)
    return best["threshold"], best
