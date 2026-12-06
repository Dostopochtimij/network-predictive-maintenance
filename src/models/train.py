"""Model training pipeline (block 3): switch failure within 7 days.

1. Device-based train/test split (80/20 devices) of 2025 with known labels; GroupKFold(5) by device.
2. Baseline (logistic regression) + 3 algorithms (random forest, LightGBM, MLP):
   default parameters and RandomizedSearchCV (PR-AUC) for each of the four.
3. Operating threshold from out-of-fold predictions on train (test is never used for tuning).
4. Final model selection, hypothesis tests H1-H4, offline A/B against rule-based monitoring,
   deep evaluation, out-of-time check on January 2026.
5. Deployment artifacts: model, baseline, training profile (drift), versions, model card.

Run: python -m src.models.train [--n-iter 10]
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.columns import FEATURE_COLUMNS, NO_WEB_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, TARGET_COLUMN
from src.data.features import train_test_device_split
from src.models import stats
from src.models.loader import load_model, validate_artifact
from src.models.metrics import (
    COST_FN,
    COST_FP,
    MAX_FPR,
    TARGET_RECALL,
    classification_report_dict,
    expected_cost,
    false_positive_rate,
    meets_business_targets,
    select_threshold,
)
from src.monitoring.drift import build_profile, save_profile
from src.utils.config import PROJECT_ROOT, settings

logger = logging.getLogger("train")

MODEL_VERSION = "3.0.0"
SEED = 42
CV_FOLDS = 5
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASELINE = "logistic_regression"
GROUP = "device_id"

__all__ = ["run_training", "load_model"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    title: str
    factory: Callable[[], Any]
    space: dict[str, Any]


def model_specs() -> dict[str, ModelSpec]:
    specs = [
        ModelSpec(
            BASELINE,
            "Logistic Regression (baseline)",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
                ]
            ),
            {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": ["balanced", None]},
        ),
        ModelSpec(
            "random_forest",
            "Random Forest",
            lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [8, 12, 16, 24],
                "min_samples_leaf": [5, 20, 50],
                "max_features": ["sqrt", 0.3],
                "class_weight": ["balanced", "balanced_subsample", None],
            },
        ),
        ModelSpec(
            "lightgbm",
            "LightGBM",
            lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbosity=-1, n_jobs=1),
            {
                "n_estimators": randint(100, 600),
                "learning_rate": loguniform(0.01, 0.2),
                "num_leaves": [7, 15, 31, 63],
                "min_child_samples": [20, 50, 100, 200],
                "subsample": [0.7, 0.85, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_lambda": loguniform(1e-3, 10),
                "class_weight": ["balanced", None],
            },
        ),
        ModelSpec(
            "mlp",
            "MLP (neural network)",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=SEED)),
                ]
            ),
            {
                "clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                "clf__alpha": loguniform(1e-5, 1e-2),
                "clf__learning_rate_init": loguniform(1e-4, 1e-2),
                "clf__batch_size": [256, 512],
            },
        ),
    ]
    return {s.name: s for s in specs}


# --------------------------------------------------------------------------- data


def load_dataset(dataset: str = "HIST", known_only: bool = True) -> pd.DataFrame:
    path = PROCESSED_DIR / "device_features.parquet"
    if not path.exists():
        from src.etl_pipeline import run_etl

        run_etl(skip_db=True)
    df = pd.read_parquet(path)
    df = df[df["dataset"] == dataset]
    if known_only:
        df = df[df["label_status"] == "known"].copy()
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df.reset_index(drop=True)


def load_tickets() -> pd.DataFrame:
    path = PROCESSED_DIR / "failure_tickets.csv"
    if not path.exists():
        return pd.DataFrame(columns=["device_id", "failure_date", "failure_mode"])
    tickets = pd.read_csv(path, parse_dates=["failure_date"])
    return tickets[["device_id", "failure_date", "failure_mode"]]


def _xy(df: pd.DataFrame, columns: list[str]):
    return df[columns].astype(float), df[TARGET_COLUMN].astype(int).to_numpy(), df[GROUP].to_numpy()


# --------------------------------------------------------------------------- training core


def oof_predictions(estimator, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Out-of-fold probabilities, fold ids and per-fold PR-AUC with GroupKFold by device."""
    proba = np.zeros(len(y))
    fold_id = np.zeros(len(y), dtype=int)
    fold_scores = []
    for k, (tr, va) in enumerate(GroupKFold(n_splits=CV_FOLDS).split(X, y, groups)):
        model = clone(estimator).fit(X.iloc[tr], y[tr])
        proba[va] = model.predict_proba(X.iloc[va])[:, 1]
        fold_id[va] = k
        fold_scores.append(float(average_precision_score(y[va], proba[va])))
    return proba, fold_id, fold_scores


def run_candidate(name: str, estimator, data: dict, columns: list[str] | None = None) -> dict[str, Any]:
    columns = columns or FEATURE_COLUMNS
    X_tr, y_tr, g_tr = _xy(data["train"], columns)
    X_te, y_te, _ = _xy(data["test"], columns)

    oof, fold_id, folds = oof_predictions(estimator, X_tr, y_tr, g_tr)
    threshold, oof_metrics = select_threshold(y_tr, oof, folds=fold_id)
    started = time.perf_counter()
    fitted = clone(estimator).fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - started
    proba = fitted.predict_proba(X_te)[:, 1]
    test_metrics = classification_report_dict(y_te, (proba >= threshold).astype(int), proba)
    logger.info(
        "%-32s cv_pr_auc=%.3f±%.3f thr=%.4g | test recall=%.3f fpr=%.4f f1=%.3f pr_auc=%.3f",
        name, np.mean(folds), np.std(folds), threshold,
        test_metrics["recall"], test_metrics["fpr"], test_metrics["f1"], test_metrics["pr_auc"],
    )
    return {
        "name": name,
        "estimator": fitted,
        "columns": columns,
        "threshold": threshold,
        "cv_fold_pr_auc": folds,
        "cv_pr_auc_mean": float(np.mean(folds)),
        "cv_pr_auc_std": float(np.std(folds)),
        "oof_proba": oof,
        "oof_metrics": oof_metrics,
        "oof_feasible": oof_metrics["worst_fold_recall"] >= TARGET_RECALL and oof_metrics["worst_fold_fpr"] < MAX_FPR,
        "test_metrics": test_metrics,
        "test_proba": proba,
        "fit_seconds": fit_seconds,
    }


def tune(spec: ModelSpec, data: dict, n_iter: int) -> tuple[Any, dict, float, float]:
    X_tr, y_tr, g_tr = _xy(data["train"], FEATURE_COLUMNS)
    search = RandomizedSearchCV(
        spec.factory(),
        spec.space,
        n_iter=n_iter,
        scoring="average_precision",
        cv=list(GroupKFold(n_splits=CV_FOLDS).split(X_tr, y_tr, g_tr)),
        n_jobs=-1,
        random_state=SEED,
        refit=False,
    )
    started = time.perf_counter()
    search.fit(X_tr, y_tr)
    elapsed = time.perf_counter() - started
    best = clone(spec.factory()).set_params(**search.best_params_)
    logger.info("HPO %s: best cv PR-AUC=%.4f in %.0fs, params=%s", spec.name, search.best_score_, elapsed, search.best_params_)
    return best, search.best_params_, float(search.best_score_), elapsed


def select_final(results: dict[str, dict]) -> str:
    """Business-feasible on OOF first, then the best cross-validated PR-AUC (test is not used)."""
    tuned = {k: v for k, v in results.items() if k.endswith("_hpo")}
    return max(tuned, key=lambda k: (tuned[k]["oof_feasible"], tuned[k]["cv_pr_auc_mean"]))


# --------------------------------------------------------------------------- evaluation


def benchmark_latency(model, X: pd.DataFrame, n: int = 300) -> dict[str, float]:
    rows = X.sample(n=min(n, len(X)), random_state=SEED, replace=len(X) < n)
    model.predict_proba(rows.iloc[[0]])
    timings = []
    for i in range(len(rows)):
        started = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        timings.append((time.perf_counter() - started) * 1000)
    started = time.perf_counter()
    model.predict_proba(X.iloc[:1000])
    batch_ms = (time.perf_counter() - started) * 1000
    return {
        "single_p50_ms": float(np.percentile(timings, 50)),
        "single_p95_ms": float(np.percentile(timings, 95)),
        "single_p99_ms": float(np.percentile(timings, 99)),
        "batch_1000_ms": float(batch_ms),
    }


def failure_events(frame: pd.DataFrame, tickets: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """One row per failure in `frame`: detected within the horizon, lead of the first alert."""
    horizon = horizon or settings.failure_horizon
    near = frame[frame["days_to_failure"].notna() & (frame["days_to_failure"] <= 30)].copy()
    near["failure_date"] = pd.to_datetime(near["obs_date"]) + pd.to_timedelta(near["days_to_failure"].astype(int), unit="D")
    events = []
    for (device, fdate), grp in near.groupby(["device_id", "failure_date"]):
        alerts = grp[grp["pred"] == 1]
        window = grp[grp["days_to_failure"] <= horizon]
        if window.empty:
            continue
        events.append(
            {
                "device_id": int(device),
                "failure_date": fdate,
                "detected_within_horizon": bool((window["pred"] == 1).any()),
                "first_alert_lead_days": int(alerts["days_to_failure"].max()) if not alerts.empty else None,
            }
        )
    out = pd.DataFrame(events, columns=["device_id", "failure_date", "detected_within_horizon", "first_alert_lead_days"])
    if not out.empty and not tickets.empty:
        out = out.merge(tickets, on=["device_id", "failure_date"], how="left")
    return out


def error_analysis(frame: pd.DataFrame, tickets: pd.DataFrame) -> dict[str, Any]:
    fn = frame[(frame[TARGET_COLUMN] == 1) & (frame["pred"] == 0)]
    fp = frame[(frame[TARGET_COLUMN] == 0) & (frame["pred"] == 1)]
    dtf = fp["days_to_failure"].astype(float)
    fp_buckets = pd.cut(dtf, bins=[7, 14, 30, 10_000], labels=["8-14", "15-30", ">30"]).cat.add_categories("no failure").fillna("no failure")
    events = failure_events(frame, tickets)
    by_mode = {}
    if not events.empty and "failure_mode" in events:
        by_mode = {
            str(m): {"failures": int(len(g)), "detected": int(g["detected_within_horizon"].sum())}
            for m, g in events.groupby(events["failure_mode"].fillna("unknown"))
        }
    healthy = frame[frame["days_to_failure"].isna() | (frame["days_to_failure"] > 30)]
    return {
        "false_negatives": int(len(fn)),
        "fn_by_days_to_failure": {int(k): int(v) for k, v in fn["days_to_failure"].value_counts().sort_index().items()},
        "false_positives": int(len(fp)),
        "fp_by_days_to_failure": {str(k): int(v) for k, v in fp_buckets.value_counts().items()},
        "fp_early_warning_share": float((dtf <= 30).mean()) if len(fp) else 0.0,
        "failures_total": int(len(events)),
        "failures_detected_share": float(events["detected_within_horizon"].mean()) if len(events) else 0.0,
        "median_first_alert_lead_days": float(events["first_alert_lead_days"].median()) if len(events) else None,
        "by_failure_mode": by_mode,
        "devices_with_false_alarms": int(healthy.loc[healthy["pred"] == 1, "device_id"].nunique()),
        "devices_total": int(frame["device_id"].nunique()),
        "events": events.assign(failure_date=events["failure_date"].astype(str)).to_dict(orient="records") if len(events) else [],
    }


def reliability_table(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(proba, edges) - 1, 0, bins - 1)
    table = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            table.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(mask.sum()), "mean_proba": float(proba[mask].mean()), "observed_rate": float(y[mask].mean())})
    return table


def recall_metric(y, s, thr):
    return recall_score(y, (s >= thr).astype(int), zero_division=0)


def deep_evaluation(final: dict, data: dict, tickets: pd.DataFrame) -> dict[str, Any]:
    X_te, y_te, devices = _xy(data["test"], final["columns"])
    proba, thr = final["test_proba"], final["threshold"]
    ci = {
        "recall": stats.bootstrap_metric_ci(y_te, proba, devices, lambda y, s: recall_metric(y, s, thr)),
        "fpr": stats.bootstrap_metric_ci(y_te, proba, devices, lambda y, s: false_positive_rate(y, (s >= thr).astype(int))),
        "f1": stats.bootstrap_metric_ci(y_te, proba, devices, lambda y, s: f1_score(y, (s >= thr).astype(int), zero_division=0)),
        "pr_auc": stats.bootstrap_metric_ci(y_te, proba, devices, average_precision_score),
    }
    imp = permutation_importance(final["estimator"], X_te, y_te, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=-1)
    importance = sorted(
        ({"feature": c, "importance": float(m), "std": float(s)} for c, m, s in zip(final["columns"], imp.importances_mean, imp.importances_std)),
        key=lambda r: -r["importance"],
    )
    frame = data["test"][["device_id", "obs_date", "days_to_failure", TARGET_COLUMN]].copy()
    frame["proba"] = proba
    frame["pred"] = (proba >= thr).astype(int)
    return {
        "bootstrap_ci_95": ci,
        "permutation_importance": importance,
        "error_analysis": error_analysis(frame, tickets),
        "reliability": reliability_table(y_te, proba),
        "latency": benchmark_latency(final["estimator"], X_te),
    }


def operating_period_evaluation(final: dict, tickets: pd.DataFrame) -> dict[str, Any] | None:
    """Out-of-time check on January 2026 (the period replayed by Kafka): features of the
    enriched layer are computed with the December history, labels come from January tickets."""
    try:
        ops = load_dataset("OPS", known_only=True)
    except FileNotFoundError:
        return None
    if ops.empty:
        return None
    X, y = ops[final["columns"]].astype(float), ops[TARGET_COLUMN].to_numpy()
    proba = final["estimator"].predict_proba(X)[:, 1]
    pred = (proba >= final["threshold"]).astype(int)
    frame = ops[["device_id", "obs_date", "days_to_failure", TARGET_COLUMN]].assign(proba=proba, pred=pred)
    events = failure_events(frame, tickets)
    healthy = frame[frame["days_to_failure"].isna() | (frame["days_to_failure"] > 30)]
    return {
        "rows": int(len(ops)),
        "devices": int(ops["device_id"].nunique()),
        "positive_rows": int(y.sum()),
        "row_level": _short(classification_report_dict(y, pred, proba)) | {"confusion_matrix": classification_report_dict(y, pred)["confusion_matrix"]},
        "failures": int(len(events)),
        "failures_detected": int(events["detected_within_horizon"].sum()) if len(events) else 0,
        "events": events.assign(failure_date=events["failure_date"].astype(str)).to_dict(orient="records") if len(events) else [],
        "devices_with_false_alarms": int(healthy.loc[healthy["pred"] == 1, "device_id"].nunique()),
    }


def hypothesis_tests(results: dict, final_name: str, data: dict) -> dict[str, Any]:
    final = results[final_name]
    baseline = results[f"{BASELINE}_hpo"]
    test = data["test"]
    y_te, devices = test[TARGET_COLUMN].to_numpy(), test[GROUP].to_numpy()
    out: dict[str, Any] = {}

    # H1: windows, trends, health indices and anomaly counts improve PR-AUC over raw daily metrics.
    raw = run_candidate(f"{final_name}_raw_features", clone(final["estimator"]), data, columns=RAW_FEATURE_COLUMNS)
    diff = stats.bootstrap_diff_ci(y_te, raw["test_proba"], final["test_proba"], devices)
    out["H1"] = {
        "statement": "Инженерные признаки (окна 7/30 суток, тренды, индексы здоровья подсистем, счётчик аномалий) повышают PR-AUC относительно сырых суточных метрик",
        "criterion": "нижняя граница 95% bootstrap-CI для ΔPR-AUC (по устройствам) > 0",
        "raw_features": {"cv_pr_auc": raw["cv_pr_auc_mean"], "test": _short(raw["test_metrics"])},
        "engineered_features": {"cv_pr_auc": final["cv_pr_auc_mean"], "test": _short(final["test_metrics"])},
        "fold_test": stats.mann_whitney(final["cv_fold_pr_auc"], raw["cv_fold_pr_auc"]),
        "delta_pr_auc": diff,
        "confirmed": diff["ci_low"] > 0,
    }

    # H2: gradient boosting (non-linear interactions) beats the linear baseline.
    boost = results["lightgbm_hpo"]
    pred_boost = (boost["test_proba"] >= boost["threshold"]).astype(int)
    pred_base = (baseline["test_proba"] >= baseline["threshold"]).astype(int)
    mcn = stats.mcnemar_exact(y_te, pred_base, pred_boost)
    diff2 = stats.bootstrap_diff_ci(y_te, baseline["test_proba"], boost["test_proba"], devices)
    out["H2"] = {
        "statement": "Градиентный бустинг (LightGBM после HPO) превосходит baseline логистическую регрессию после HPO",
        "criterion": "CI(ΔPR-AUC) > 0 и McNemar p < 0.05 при большем числе исправленных ошибок",
        "baseline": {"cv_pr_auc": baseline["cv_pr_auc_mean"], "test": _short(baseline["test_metrics"])},
        "lightgbm_hpo": {"cv_pr_auc": boost["cv_pr_auc_mean"], "test": _short(boost["test_metrics"])},
        "mcnemar": mcn,
        "delta_pr_auc": diff2,
        "confirmed": diff2["ci_low"] > 0 and mcn["p_value"] < 0.05 and mcn["b_only_correct"] > mcn["a_only_correct"],
    }

    # H3: the OOF threshold chosen under the business constraints meets them on test, 0.5 does not.
    # With 0.4% positives an unconstrained cost minimum (FN:FP = 10:1) would alert almost never,
    # so the constraints come first and the cost only ranks the feasible thresholds.
    pred_final = (final["test_proba"] >= final["threshold"]).astype(int)
    pred_05 = (final["test_proba"] >= 0.5).astype(int)
    metrics_05 = classification_report_dict(y_te, pred_05, final["test_proba"])
    recall_diff = stats.bootstrap_diff_ci(y_te, pred_05, pred_final, devices, metric=lambda y, p: recall_score(y, p, zero_division=0))
    out["H3"] = {
        "statement": f"Порог, выбранный на OOF-предсказаниях train (ограничения Recall ≥ {TARGET_RECALL} и FPR < {MAX_FPR} на худшем фолде, затем минимум стоимости FN:FP = {COST_FN:.0f}:{COST_FP:.0f}), выполняет бизнес-требования на test, а порог 0.5 — нет",
        "criterion": "Recall ≥ 0.85 и FPR < 0.15 на test для выбранного порога; нижняя граница 95% bootstrap-CI для ΔRecall (tuned − 0.5) > 0",
        "threshold_default": {"threshold": 0.5, **_short(metrics_05), "meets_targets": meets_business_targets(metrics_05)},
        "threshold_tuned": {"threshold": final["threshold"], **_short(final["test_metrics"]), "meets_targets": meets_business_targets(final["test_metrics"])},
        "delta_recall": recall_diff,
        "delta_cost_per_1000": stats.bootstrap_diff_ci(y_te, pred_05, pred_final, devices, metric=expected_cost),
        "recall_binomial_vs_0_85": stats.recall_binomial_test(y_te, pred_final, TARGET_RECALL),
        "confirmed": recall_diff["ci_low"] > 0 and meets_business_targets(final["test_metrics"]),
    }

    # H4: web enrichment (vendor datasheets, weather of the region) adds information.
    noweb = run_candidate(f"{final_name}_no_web", clone(final["estimator"]), data, columns=NO_WEB_FEATURE_COLUMNS)
    diff4 = stats.bootstrap_diff_ci(y_te, noweb["test_proba"], final["test_proba"], devices)
    out["H4"] = {
        "statement": "Обогащение из веба (температурный лимит и тип охлаждения из даташитов, жара и грозы из Open-Meteo) повышает PR-AUC",
        "criterion": "нижняя граница 95% bootstrap-CI для ΔPR-AUC (с обогащением − без) > 0",
        "without_web": {"cv_pr_auc": noweb["cv_pr_auc_mean"], "test": _short(noweb["test_metrics"])},
        "with_web": {"cv_pr_auc": final["cv_pr_auc_mean"], "test": _short(final["test_metrics"])},
        "fold_test": stats.mann_whitney(final["cv_fold_pr_auc"], noweb["cv_fold_pr_auc"]),
        "delta_pr_auc": diff4,
        "confirmed": diff4["ci_low"] > 0,
    }
    for key, h in out.items():
        logger.info("%s confirmed=%s", key, h["confirmed"])
    return out


def anomaly_rule(data: dict) -> dict[str, Any]:
    """Status quo: rule-based monitoring "the more anomalies, the higher the risk".
    Alert when anomaly_count_7d reaches k; k is chosen on train with the same fold criterion.
    When no k meets both targets, the recall target wins (a missed failure is the costly error)."""
    train, test = data["train"], data["test"]
    score_tr, score_te = train["anomaly_count_7d"].to_numpy(), test["anomaly_count_7d"].to_numpy()
    fold_id = np.zeros(len(train), dtype=int)
    for k, (_, va) in enumerate(GroupKFold(n_splits=CV_FOLDS).split(train, groups=train[GROUP])):
        fold_id[va] = k
    best = None
    for k in range(1, int(score_tr.max()) + 1):
        pred = (score_tr >= k).astype(int)
        recalls = [recall_score(train[TARGET_COLUMN][fold_id == f], pred[fold_id == f], zero_division=0) for f in range(CV_FOLDS)]
        fprs = [false_positive_rate(train[TARGET_COLUMN][fold_id == f], pred[fold_id == f]) for f in range(CV_FOLDS)]
        cost = expected_cost(train[TARGET_COLUMN], pred)
        recall_ok = min(recalls) >= TARGET_RECALL
        feasible = recall_ok and max(fprs) < MAX_FPR
        key = (feasible, recall_ok, -cost)
        if best is None or key > best[0]:
            best = (key, k)
    (feasible, _, _), k = best
    pred = (score_te >= k).astype(int)
    return {"k": int(k), "feasible_on_train": bool(feasible), "pred": pred, "test_metrics": _short(classification_report_dict(test[TARGET_COLUMN], pred, score_te))}


def ab_test_plan(results: dict, final_name: str, data: dict) -> dict[str, Any]:
    final = results[final_name]
    rule = anomaly_rule(data)
    frame = data["test"][[GROUP, "days_to_failure", TARGET_COLUMN]].copy()
    frame["pred_a"] = rule["pred"]
    frame["pred_b"] = (final["test_proba"] >= final["threshold"]).astype(int)
    offline = stats.offline_ab_test(frame, "pred_a", "pred_b", TARGET_COLUMN, unit_col=GROUP)
    base_recall, base_fpr = rule["test_metrics"]["recall"], rule["test_metrics"]["fpr"]
    positives_per_failure = settings.failure_horizon
    n_recall = stats.sample_size_two_proportions(min(base_recall, 0.9), 0.05)
    fpr_mde = -max(base_fpr, 0.01) / 2
    n_fpr = stats.sample_size_two_proportions(max(base_fpr, 0.01), fpr_mde)
    return {
        "design": {
            "randomization_unit": "site (sticky: site_id % 2), 50/50; the replacement switch stays in the arm of its site",
            "arm_a_control": f"rule-based monitoring: alert when anomaly_count_7d >= {rule['k']} (anomalies vs the model profile)",
            "arm_b_treatment": f"{final_name} (threshold {final['threshold']:.4g})",
            "primary_metric": f"expected error cost per 1000 device-days (FN:FP = {COST_FN:.0f}:{COST_FP:.0f}), compared by device",
            "secondary_metrics": ["recall@7 days", "FPR", "precision (alert fatigue of the NOC)", "share of failures detected >= 3 days ahead"],
            "guardrails": ["p95 latency < 50 ms", "API error rate < 1%", "alerts per day <= NOC capacity"],
            "alpha": 0.05,
            "power": 0.8,
            "data_sources": "Kafka topic switch.telemetry (both arms scored), alerts topic, service desk tickets as ground truth after 7 days",
        },
        "control_rule_k": rule["k"],
        "control_rule_feasible_on_train": rule["feasible_on_train"],
        "control_rule_test_metrics": rule["test_metrics"],
        "sample_size": {
            "recall_mde_abs": 0.05,
            "positive_days_per_arm_recall": n_recall,
            "failures_per_arm_recall": int(np.ceil(n_recall / positives_per_failure)),
            "fpr_mde_abs": fpr_mde,
            "negative_days_per_arm_fpr": n_fpr,
        },
        "offline_proxy": offline,
    }


def _short(m: dict) -> dict:
    keys = ("recall", "fpr", "precision", "f1", "pr_auc", "roc_auc", "cost_per_1000")
    return {k: round(float(m[k]), 4) for k in keys if k in m and m[k] is not None}


# --------------------------------------------------------------------------- artifacts


def write_versions() -> dict[str, str]:
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "joblib"]
    versions = {"python": platform.python_version(), **{p: pkg_version(p) for p in packages}}
    lines = [f"# python=={versions['python']}"] + [f"{p}=={versions[p]}" for p in packages]
    (MODELS_DIR / "requirements-model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return versions


def save_artifacts(results: dict, final_name: str, data: dict, evaluation: dict, hypotheses: dict, ab: dict, n_iter: int) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final, baseline = results[final_name], results[BASELINE]
    trained_at = datetime.now(timezone.utc).isoformat()
    versions = write_versions()

    def artifact(res: dict, name: str) -> dict:
        return {
            "model": res["estimator"],
            "model_name": name,
            "model_version": MODEL_VERSION,
            "feature_columns": res["columns"],
            "threshold": res["threshold"],
            "failure_horizon": settings.failure_horizon,
            "metrics": _short(res["test_metrics"]),
            "trained_at": trained_at,
            "versions": versions,
        }

    final_art = artifact(final, final_name)
    validate_artifact(final_art)
    joblib.dump(final_art, settings.resolve_path(settings.model_path))
    joblib.dump(artifact(baseline, BASELINE), MODELS_DIR / "baseline_model.joblib")
    load_model()  # round-trip check of the saved file

    X_tr, _, _ = _xy(data["train"], FEATURE_COLUMNS)
    save_profile(build_profile(X_tr, FEATURE_COLUMNS), MODELS_DIR / "training_profile.json")

    experiments = {
        name: {
            "cv_pr_auc_mean": r["cv_pr_auc_mean"],
            "cv_pr_auc_std": r["cv_pr_auc_std"],
            "cv_fold_pr_auc": r["cv_fold_pr_auc"],
            "threshold": r["threshold"],
            "oof_feasible": r["oof_feasible"],
            "oof_metrics": {k: v for k, v in r["oof_metrics"].items() if k != "confusion_matrix"},
            "test_metrics": r["test_metrics"],
            "fit_seconds": r["fit_seconds"],
            "best_params": r.get("best_params"),
            "hpo_seconds": r.get("hpo_seconds"),
        }
        for name, r in results.items()
    }
    (MODELS_DIR / "experiment_results.json").write_text(json.dumps(experiments, indent=2, default=str), encoding="utf-8")
    (MODELS_DIR / "hypotheses.json").write_text(json.dumps(hypotheses, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    summary = {
        "model_name": final_name,
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "threshold": final["threshold"],
        "split": {
            "train_devices": int(data["train"][GROUP].nunique()),
            "test_devices": int(data["test"][GROUP].nunique()),
            "train_rows": int(len(data["train"])),
            "test_rows": int(len(data["test"])),
            "train_positive_rows": int(data["train"][TARGET_COLUMN].sum()),
            "test_positive_rows": int(data["test"][TARGET_COLUMN].sum()),
            "test_positive_rate": float(data["test"][TARGET_COLUMN].mean()),
        },
        "hpo": {"method": "RandomizedSearchCV", "n_iter": n_iter, "cv": f"GroupKFold({CV_FOLDS}) by {GROUP}", "scoring": "average_precision"},
        "business_targets": {"recall_min": TARGET_RECALL, "fpr_max": MAX_FPR, "latency_p95_ms_max": 50},
        "test_metrics": final["test_metrics"],
        "meets_business_targets": meets_business_targets(final["test_metrics"]) and evaluation["latency"]["single_p95_ms"] < 50,
        **evaluation,
        "ab_test": ab,
        "versions": versions,
    }
    (MODELS_DIR / "final_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    preds = data["test"][[GROUP, "obs_date", "days_to_failure", TARGET_COLUMN]].copy()
    for name in (BASELINE, f"{BASELINE}_hpo", final_name, "random_forest_hpo", "lightgbm_hpo", "mlp_hpo"):
        if name in results:
            preds[f"proba_{name}"] = results[name]["test_proba"]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)

    m, ci, lat = final["test_metrics"], evaluation["bootstrap_ci_95"], evaluation["latency"]
    ops = evaluation.get("operating_period") or {}
    ops_line = (
        f"- **Январь 2026 (out-of-time):** отказов {ops['failures']}, обнаружено за ≤ 7 суток {ops['failures_detected']}; "
        f"row-level recall {ops['row_level']['recall']:.3f}, FPR {ops['row_level']['fpr']:.4f}\n"
        if ops
        else ""
    )
    (MODELS_DIR / "model_card.md").write_text(
        f"""# Model card: отказ коммутатора доступа в горизонте {settings.failure_horizon} суток

- **Модель:** `{final_name}` v{MODEL_VERSION}, обучена {trained_at[:19]} UTC
- **Данные:** синтетический парк D-Link DES-1100/1210/1228/3052/3200 и TP-Link T2600G/T2700G, суточная телеметрия SNMP/syslog за 2025 год; {summary['split']['train_devices']} устройств train / {summary['split']['test_devices']} test (разбиение по device_id)
- **Признаки:** {len(final['columns'])} (текущие метрики, окна 7/30 суток, атрибуты устройства, обогащение из даташитов и погоды, индексы здоровья подсистем, счётчик аномалий)
- **Порог:** {final['threshold']:.4g} (на out-of-fold предсказаниях train: Recall ≥ {TARGET_RECALL} и FPR < {MAX_FPR} на худшем фолде, среди допустимых — минимум ожидаемой стоимости FN:FP = {COST_FN:.0f}:{COST_FP:.0f})
- **Recall:** {m['recall']:.3f} (95% CI {ci['recall']['ci_low']:.3f}–{ci['recall']['ci_high']:.3f}), цель ≥ {TARGET_RECALL}
- **FPR:** {m['fpr']:.4f} (95% CI {ci['fpr']['ci_low']:.4f}–{ci['fpr']['ci_high']:.4f}), цель < {MAX_FPR}
- **Precision / F1 / PR-AUC / ROC-AUC:** {m['precision']:.3f} / {m['f1']:.3f} / {m['pr_auc']:.3f} / {m['roc_auc']:.4f}
- **Latency (1 запрос):** p50 {lat['single_p50_ms']:.2f} мс, p95 {lat['single_p95_ms']:.2f} мс, цель < 50 мс
{ops_line}- **Ограничения:** данные синтетические (генератор с реальной погодой и характеристиками моделей); внезапные отказы без предвестников не обнаруживаются; при дрейфе (PSI > 0.25) требуется переобучение.
- **Артефакты:** `final_model.joblib`, `baseline_model.joblib`, `training_profile.json`, `reference_stats.json`, `requirements-model.txt`
""",
        encoding="utf-8",
    )
    return summary


# --------------------------------------------------------------------------- entry point


def run_training(n_iter: int = 10) -> dict[str, Any]:
    df = load_dataset("HIST")
    tickets = load_tickets()
    train_df, test_df = train_test_device_split(df, test_ratio=0.2, seed=SEED)
    data = {"train": train_df.reset_index(drop=True), "test": test_df.reset_index(drop=True)}
    logger.info(
        "Train: %s rows / %s devices / %s positive, test: %s rows / %s devices / %s positive",
        len(train_df), train_df[GROUP].nunique(), int(train_df[TARGET_COLUMN].sum()),
        len(test_df), test_df[GROUP].nunique(), int(test_df[TARGET_COLUMN].sum()),
    )

    results: dict[str, dict] = {}
    for spec in model_specs().values():
        results[spec.name] = run_candidate(spec.name, spec.factory(), data)
        tuned, params, best_score, elapsed = tune(spec, data, n_iter)
        res = run_candidate(f"{spec.name}_hpo", tuned, data)
        res.update(best_params=params, hpo_cv_pr_auc=best_score, hpo_seconds=elapsed)
        results[f"{spec.name}_hpo"] = res

    final_name = select_final(results)
    logger.info("Final model: %s", final_name)
    hypotheses = hypothesis_tests(results, final_name, data)
    evaluation = deep_evaluation(results[final_name], data, tickets)
    evaluation["operating_period"] = operating_period_evaluation(results[final_name], tickets)
    ab = ab_test_plan(results, final_name, data)
    return save_artifacts(results, final_name, data, evaluation, hypotheses, ab, n_iter)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train switch failure models")
    parser.add_argument("--n-iter", type=int, default=10, help="RandomizedSearchCV iterations per model")
    args = parser.parse_args()
    summary = run_training(n_iter=args.n_iter)
    print(json.dumps({k: summary[k] for k in ("model_name", "threshold", "meets_business_targets")} | {"test": _short(summary["test_metrics"]), "latency": summary["latency"]}, indent=2))


if __name__ == "__main__":
    main()
