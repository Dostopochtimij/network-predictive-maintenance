from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.columns import (
    BASE_SENSORS,
    FEATURE_COLUMNS,
    HEALTH_INDEX_COLUMNS,
    SENSOR_COLUMNS_USEFUL,
    SENSORS_DROP,
    TARGET_COLUMN,
    feature_description,
)
from src.data.features import (
    CleaningLog,
    add_rul_and_target,
    clean_dataframe,
    compute_features,
    label_operating_fleet,
    load_reference_stats,
    save_reference_stats,
    train_test_unit_split,
)


def test_feature_set_composition():
    assert len(FEATURE_COLUMNS) == 32 == len(set(FEATURE_COLUMNS))
    assert not SENSORS_DROP & set(FEATURE_COLUMNS)
    assert "sensor_14" not in FEATURE_COLUMNS and "op_setting_1" not in FEATURE_COLUMNS
    assert set(HEALTH_INDEX_COLUMNS) <= set(FEATURE_COLUMNS)


@pytest.mark.parametrize("name", ["sensor_2", "sensor_4_roll_mean_5", "sensor_2_roll_std_5", "sensor_11_delta", "speed_health_index", "unknown"])
def test_feature_description(name):
    assert feature_description(name)


def test_cleaning_steps_and_log(raw_df):
    dirty = pd.concat([raw_df, raw_df.iloc[:3]], ignore_index=True)
    dirty.loc[5, "sensor_2"] = np.nan
    dirty.loc[6, "sensor_3"] = 99999.0
    dirty.loc[7, "cycle"] = -1
    log = CleaningLog()
    cleaned = clean_dataframe(dirty, log)
    steps = log.to_frame().set_index("step")
    assert list(steps.index) == ["deduplication", "validation", "missing_values", "standardization", "outliers_flag", "outliers_clip"]
    assert steps.loc["deduplication", "rows_affected"] == 3
    assert steps.loc["validation", "rows_affected"] == 1
    assert steps.loc["missing_values", "rows_affected"] == 1
    assert steps.loc["outliers_clip", "rows_affected"] >= 1
    assert cleaned[SENSOR_COLUMNS_USEFUL].notna().all().all()
    assert cleaned["sensor_3"].max() <= 1700.0
    assert not SENSORS_DROP & set(cleaned.columns)
    assert not cleaned.duplicated(["unit_id", "cycle"]).any()


def test_rul_and_target(cleaned_df):
    out = add_rul_and_target(cleaned_df, horizon=7)
    last = out.loc[out.groupby("unit_id")["cycle"].idxmax()]
    assert (last["rul"] == 0).all()
    assert out.groupby("unit_id")[TARGET_COLUMN].sum().eq(8).all()


def test_features_use_only_past_cycles(cleaned_df, reference):
    """Train/serve consistency: features at cycle t do not depend on cycles after t."""
    full = compute_features(cleaned_df, reference=reference)
    truncated = compute_features(cleaned_df[cleaned_df["cycle"] <= 50], reference=reference)
    merged = truncated.merge(full, on=["unit_id", "cycle"], suffixes=("_t", "_f"))
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(merged[f"{col}_t"], merged[f"{col}_f"], rtol=1e-9, atol=1e-9)


def test_health_index_grows_towards_failure(features_df):
    early = features_df[features_df["rul"] > 150][HEALTH_INDEX_COLUMNS].mean()
    late = features_df[features_df["rul"] <= 7][HEALTH_INDEX_COLUMNS].mean()
    assert (late > early).all()


def test_reference_stats_roundtrip(reference, tmp_path):
    path = str(tmp_path / "ref.json")
    save_reference_stats(reference, path)
    assert load_reference_stats(path) == reference
    assert set(reference) == set(BASE_SENSORS)


def test_label_operating_fleet():
    df = pd.DataFrame({"unit_id": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    truth = pd.DataFrame({"unit_id": [1, 2], "true_rul": [5, 30]})
    out = label_operating_fleet(df, truth, horizon=7)
    assert out["rul"].tolist() == [7, 6, 5, 31, 30]
    assert out[TARGET_COLUMN].tolist() == [1, 1, 1, 0, 0]


def test_unit_split_is_disjoint(features_df):
    train, test = train_test_unit_split(features_df, test_ratio=0.3, seed=3)
    assert set(train["unit_id"]).isdisjoint(test["unit_id"])
    assert len(train) + len(test) == len(features_df)
