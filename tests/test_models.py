from __future__ import annotations

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data.columns import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, TARGET_COLUMN
from src.models import train
from src.models.loader import ModelValidationError, load_model, load_training_profile, validate_artifact


def test_validate_artifact_ok(artifact):
    validate_artifact(artifact)


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda a: a.pop("threshold"), "missing keys"),
        (lambda a: a.update(threshold=1.5), "Threshold"),
        (lambda a: a.update(feature_columns=["a", "a"]), "duplicated"),
    ],
)
def test_validate_artifact_errors(artifact, mutation, message):
    broken = dict(artifact)
    mutation(broken)
    with pytest.raises(ModelValidationError, match=message):
        validate_artifact(broken)


def test_load_model_roundtrip(artifact, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    loaded = load_model(path)
    assert loaded["model_name"] == "test_lr"
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    joblib.dump(["not", "a", "dict"], tmp_path / "bad.joblib")
    with pytest.raises(ModelValidationError):
        load_model(tmp_path / "bad.joblib")


def test_training_profile_loads(tmp_path, training_profile):
    import json

    path = tmp_path / "profile.json"
    path.write_text(json.dumps(training_profile))
    assert set(load_training_profile(path)) == set(FEATURE_COLUMNS)


def test_model_specs_cover_baseline_and_three_algorithms():
    specs = train.model_specs()
    assert set(specs) == {"logistic_regression", "random_forest", "lightgbm", "mlp"}
    for spec in specs.values():
        assert spec.space and hasattr(spec.factory(), "fit")


def test_run_candidate_and_selection(data_split):
    est = LogisticRegression(max_iter=500, class_weight="balanced")
    res = train.run_candidate("lr", est, data_split)
    assert len(res["cv_fold_pr_auc"]) == train.CV_FOLDS
    assert 0 < res["threshold"] < 1
    assert len(res["test_proba"]) == len(data_split["test"])
    raw = train.run_candidate("lr_raw", est, data_split, columns=RAW_FEATURE_COLUMNS)
    assert raw["columns"] == RAW_FEATURE_COLUMNS
    results = {"a_hpo": dict(res, oof_feasible=True, cv_pr_auc_mean=0.8), "b_hpo": dict(res, oof_feasible=False, cv_pr_auc_mean=0.99), "c": res}
    assert train.select_final(results) == "a_hpo"


def test_tune_returns_unfitted_estimator(data_split):
    spec = train.model_specs()["logistic_regression"]
    est, params, score, elapsed = train.tune(spec, data_split, n_iter=2)
    assert "clf__C" in params and 0 < score <= 1 and elapsed >= 0
    assert not hasattr(est.named_steps["clf"], "coef_")


def test_evaluation_helpers(data_split, layers):
    est = LogisticRegression(max_iter=500, class_weight="balanced")
    res = train.run_candidate("lr", est, data_split)
    frame = data_split["test"][["device_id", "obs_date", "days_to_failure", TARGET_COLUMN]].copy()
    frame["pred"] = (res["test_proba"] >= res["threshold"]).astype(int)
    tickets = layers["tickets"][["device_id", "failure_date", "failure_mode"]].assign(failure_date=lambda t: pd.to_datetime(t["failure_date"]))
    errors = train.error_analysis(frame, tickets)
    assert errors["devices_total"] == data_split["test"]["device_id"].nunique()
    assert 0 <= errors["failures_detected_share"] <= 1
    assert sum(m["failures"] for m in errors["by_failure_mode"].values()) == errors["failures_total"]
    assert errors["false_positives"] == sum(errors["fp_by_days_to_failure"].values())
    table = train.reliability_table(frame[TARGET_COLUMN].to_numpy(), res["test_proba"])
    assert sum(r["n"] for r in table) == len(frame)
    latency = train.benchmark_latency(res["estimator"], data_split["test"][FEATURE_COLUMNS], n=20)
    assert latency["single_p95_ms"] < 50


def test_failure_events():
    frame = pd.DataFrame(
        {
            "device_id": [1] * 10,
            "obs_date": pd.date_range("2025-03-01", periods=10).date,
            "days_to_failure": list(range(10, 0, -1)),
            TARGET_COLUMN: [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            "pred": [0, 0, 0, 0, 0, 1, 1, 0, 1, 1],
        }
    )
    events = train.failure_events(frame, pd.DataFrame({"device_id": [1], "failure_date": [pd.Timestamp("2025-03-11")], "failure_mode": ["psu"]}))
    assert len(events) == 1
    event = events.iloc[0]
    assert event["detected_within_horizon"] and event["first_alert_lead_days"] == 5 and event["failure_mode"] == "psu"


def test_anomaly_rule_and_ab_plan(data_split):
    rule = train.anomaly_rule(data_split)
    assert rule["k"] >= 1 and len(rule["pred"]) == len(data_split["test"]) and "recall" in rule["test_metrics"]
    res = train.run_candidate("lr", LogisticRegression(max_iter=500, class_weight="balanced"), data_split)
    ab = train.ab_test_plan({"lr": res}, "lr", data_split)
    assert "anomaly_count_7d" in ab["design"]["arm_a_control"]
    assert ab["sample_size"]["positive_days_per_arm_recall"] > 0
    assert set(ab["offline_proxy"]) >= {"arm_a", "arm_b"}
