from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.columns import BASE_SENSORS
from src.data.quality import profile_dataframe, validate_reading
from src.models import stats
from src.models.metrics import (
    classification_report_dict,
    expected_cost,
    false_positive_rate,
    meets_business_targets,
    select_threshold,
)
from src.monitoring.drift import build_profile, drift_report, drift_status, psi


def _reading(**overrides):
    base = {"unit_id": 1, "cycle": 10, "entity_id": "FD001_OPS:1"}
    from src.data.quality import SENSOR_RANGES

    base.update({s: (SENSOR_RANGES[s][0] + SENSOR_RANGES[s][1]) / 2 for s in BASE_SENSORS})
    base.update(overrides)
    return base


def test_profile_clean_data_is_perfect(cleaned_df):
    scores = profile_dataframe(cleaned_df)
    assert scores["overall"] == 100.0


def test_profile_detects_problems(cleaned_df):
    broken = cleaned_df.copy()
    broken.loc[0, "sensor_2"] = np.nan
    broken.loc[1, "sensor_3"] = 0.0
    broken = pd.concat([broken, broken.iloc[[5]]])
    scores = profile_dataframe(broken)
    assert scores["completeness"] < 100 and scores["validity"] < 100 and scores["uniqueness"] < 100


def test_validate_reading():
    assert validate_reading(_reading()) == []
    errors = validate_reading(_reading(sensor_2=-1.0, cycle=0, sensor_11=None))
    assert any("sensor_2" in e for e in errors)
    assert any("cycle" in e for e in errors)
    assert any("missing sensor_11" in e for e in errors)
    assert validate_reading(_reading(sensor_3="x")) == ["non-numeric sensor_3"]


def test_classification_metrics_and_cost():
    y = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 1, 0, 1, 0])
    m = classification_report_dict(y, pred, np.array([0.1, 0.6, 0.2, 0.9, 0.4]))
    assert m["recall"] == 0.5 and m["fpr"] == pytest.approx(1 / 3)
    assert {"pr_auc", "roc_auc", "brier"} <= set(m)
    assert expected_cost(y, pred) == pytest.approx((10 * 1 + 1 * 1) / 5 * 1000)
    assert false_positive_rate([1, 1], [1, 0]) == 0.0
    assert not meets_business_targets(m)


def test_select_threshold_respects_worst_fold():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    proba = np.clip(np.r_[rng.normal(0.2, 0.1, 900), rng.normal(0.7, 0.15, 100)], 0, 1)
    folds = np.arange(1000) % 5
    thr, info = select_threshold(y, proba, folds=folds)
    assert info["worst_fold_recall"] >= 0.85 and info["worst_fold_fpr"] < 0.15
    assert info["recall"] >= info["worst_fold_recall"]
    assert 0 < thr < 1


def test_select_threshold_fallback_when_infeasible():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.9, 0.1, 0.8, 0.2])
    thr, info = select_threshold(y, proba)
    assert 0 < thr < 1 and "worst_fold_recall" in info


def test_bootstrap_and_mcnemar():
    rng = np.random.default_rng(1)
    units = np.repeat(np.arange(20), 50)
    y = (rng.random(1000) < 0.2).astype(int)
    good = np.clip(y * 0.6 + rng.random(1000) * 0.4, 0, 1)
    noise = rng.random(1000)
    ci = stats.bootstrap_metric_ci(y, good, units, lambda a, b: float(np.mean(a == (b > 0.5))), n_boot=200)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    diff = stats.bootstrap_diff_ci(y, noise, good, units, n_boot=200)
    assert diff["ci_low"] > 0
    mcn = stats.mcnemar_exact(y, (noise > 0.5).astype(int), (good > 0.5).astype(int))
    assert mcn["p_value"] < 0.05 and mcn["b_only_correct"] > mcn["a_only_correct"]
    assert stats.mcnemar_exact(y, y, y)["p_value"] == 1.0


def test_proportion_tests_and_sample_size():
    assert 380 <= stats.sample_size_two_proportions(0.5, 0.1) <= 400
    z = stats.two_proportion_ztest(50, 100, 70, 100)
    assert z["p_value"] < 0.01 and z["p_b"] == 0.7
    binom = stats.recall_binomial_test([1] * 100, [1] * 95 + [0] * 5, 0.85)
    assert binom["p_value"] < 0.01
    mw = stats.mann_whitney([0.9, 0.91, 0.92], [0.8, 0.81, 0.82])
    assert mw["p_value"] < 0.1


def test_offline_ab_test():
    frame = pd.DataFrame(
        {
            "unit_id": np.repeat([1, 2, 3, 4], 10),
            "y": np.tile([0] * 8 + [1] * 2, 4),
        }
    )
    frame["a"] = frame["y"]
    frame["b"] = 1 - frame["y"]
    res = stats.offline_ab_test(frame, "a", "b", "y")
    assert res["arm_a"]["recall"] == 1.0 and res["arm_b"]["recall"] == 0.0
    assert res["arm_b"]["cost_per_1000"] > res["arm_a"]["cost_per_1000"]
    assert set(res) == {"arm_a", "arm_b", "cost_test_by_unit", "recall_test", "fpr_test"}


def test_psi_and_drift_report():
    rng = np.random.default_rng(2)
    train = pd.DataFrame({"x": rng.normal(0, 1, 5000), "y": rng.normal(0, 1, 5000)})
    profile = build_profile(train, ["x", "y"])
    same = pd.DataFrame({"x": rng.normal(0, 1, 2000), "y": rng.normal(0, 1, 2000)})
    shifted = pd.DataFrame({"x": rng.normal(2, 1, 2000), "y": rng.normal(0, 1, 2000)})
    assert psi(profile["x"]["expected"], profile["x"]["edges"], same["x"]) < 0.1
    report = drift_report(profile, shifted)
    assert report["status"] == "alert" and report["drifted_features"] == ["x"]
    assert drift_report(profile, same)["status"] == "ok"
    assert [drift_status(v) for v in (0.05, 0.2, 0.3)] == ["ok", "warning", "alert"]
