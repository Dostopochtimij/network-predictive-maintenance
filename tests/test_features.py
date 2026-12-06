from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data.catalog import MODEL_CATALOG, catalog_frame, load_weather_snapshot
from src.data.columns import (
    ANOMALY_FEATURES,
    FEATURE_COLUMNS,
    HEALTH_INDEX_COLUMNS,
    METRICS,
    NO_WEB_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    SELECTION_DROPPED,
    TARGET_COLUMN,
    WEB_FEATURES,
    entity_id_for,
    feature_description,
)
from src.data.features import (
    CleaningLog,
    add_labels,
    canonical_firmware,
    clean_inventory,
    clean_telemetry,
    compute_features,
    device_attributes,
    latest_device_features,
    load_reference_stats,
    normalize_failure_mode,
    normalize_model,
    normalize_site_type,
    save_reference_stats,
    suspected_subsystem,
    train_test_device_split,
    weather_features,
)


def test_feature_set_composition():
    assert len(FEATURE_COLUMNS) == 41 == len(set(FEATURE_COLUMNS))
    assert not set(SELECTION_DROPPED) & set(FEATURE_COLUMNS)
    assert set(HEALTH_INDEX_COLUMNS) | set(ANOMALY_FEATURES) | set(WEB_FEATURES) <= set(FEATURE_COLUMNS)
    assert set(NO_WEB_FEATURE_COLUMNS) == set(FEATURE_COLUMNS) - set(WEB_FEATURES)
    assert set(METRICS) <= set(RAW_FEATURE_COLUMNS)


@pytest.mark.parametrize("name", [*FEATURE_COLUMNS, *METRICS])
def test_feature_description(name):
    assert feature_description(name)


def test_catalog_covers_requested_models():
    names = set(MODEL_CATALOG)
    for prefix in ("DES-1210", "DES-1100", "DES-1228", "DES-3052", "DES-3200", "T2600G", "T2700G"):
        assert any(m.startswith(prefix) for m in names), prefix
    frame = catalog_frame()
    assert len(frame) == len(MODEL_CATALOG) and frame["spec_temp_max_c"].between(35, 70).all()
    weather = load_weather_snapshot()
    assert weather["thunderstorm"].any() and isinstance(weather["date"].iloc[0], date)


@pytest.mark.parametrize(
    "raw, expected",
    [("des-1210-28/me", "DES-1210-28/ME"), ("D-Link DES3200-28 ", "DES-3200-28"), ("TP-Link T2600G-28TS", "T2600G-28TS"), ("Cisco 2960", None)],
)
def test_normalize_model(raw, expected):
    assert normalize_model(raw) == expected


def test_normalize_categories():
    assert normalize_site_type("Чердак ") == "attic" and normalize_site_type("Node_room") == "node_room"
    assert normalize_site_type("roof") is None
    assert normalize_failure_mode("Гроза") == "port_surge" and normalize_failure_mode("деградация SFP") == "optics"
    assert normalize_failure_mode("что-то сгорело") == "unknown"
    fw = canonical_firmware(pd.Series(["4.39.B008", "4.39.B008", "v4.39.b008", "439B008"]))
    assert fw.nunique() == 1 and fw.iloc[0] == "4.39.B008"


def test_inventory_cleaning(raw):
    log = CleaningLog()
    inv = clean_inventory(raw["inventory"], log)
    steps = log.to_frame().set_index("step")
    assert steps.loc["deduplication", "rows_affected"] == 5
    assert steps.loc["categorical_normalization", "rows_affected"] > 0
    assert inv["device_id"].is_unique and set(inv["model"]) <= set(MODEL_CATALOG)
    assert set(inv["site_type"]) <= {"attic", "stairwell", "basement", "node_room"}


def test_telemetry_cleaning(raw):
    inv = clean_inventory(raw["inventory"])
    dirty = raw["telemetry_HIST"]
    log = CleaningLog()
    cleaned, reference = clean_telemetry(dirty, inv, log)
    steps = log.to_frame()
    assert list(steps["step"]) == ["deduplication", "validation", "categorical_normalization", "invalid_values", "missing_values", "outliers_flag"]
    assert steps.set_index("step").loc["deduplication", "rows_affected"] > 0
    assert not cleaned.duplicated(["device_id", "obs_date"]).any()
    assert cleaned["temp_c"].dropna().between(-30, 95).all() and (cleaned["crc_errors"] >= 0).all()
    # structural NULL: models without a temperature sensor keep NULL in the cleaned layer
    no_sensor = cleaned["device_id"].isin(inv.loc[inv["model"] == "DES-1228/ME", "device_id"])
    if no_sensor.any():
        assert cleaned.loc[no_sensor, "temp_c"].isna().all()
    assert cleaned.loc[~no_sensor & cleaned["device_id"].isin(inv.loc[inv["model"] == "DES-3200-28", "device_id"]), "temp_c"].notna().all()
    assert set(reference) == {"metrics", "metrics_fleet"}


def test_layers_and_labels(layers, features_df):
    assert features_df[FEATURE_COLUMNS].notna().all().all()
    assert set(features_df["dataset"]) == {"HIST", "OPS"}
    censored = features_df[features_df["label_status"] == "censored"]
    assert censored[TARGET_COLUMN].isna().all()
    known = features_df[features_df["label_status"] == "known"]
    positive = known[TARGET_COLUMN] == 1
    assert (known.loc[positive, "days_to_failure"] <= 7).all()
    assert set(layers["quality"]["layer"]) == {"raw_hist", "cleaned_hist", "raw_ops", "cleaned_ops"}
    assert (layers["specs"]["enrichment_source"] != "scraped").all()  # network disabled -> snapshots
    assert features_df["entity_id"].str.match(r"^SW-\d{4}$").all()


def test_add_labels_and_censoring():
    df = pd.DataFrame({"device_id": [1] * 6 + [2] * 3, "obs_date": [date(2025, 12, d) for d in (1, 2, 3, 20, 25, 30)] + [date(2025, 12, d) for d in (20, 25, 30)]})
    tickets = pd.DataFrame({"device_id": [1], "failure_date": [date(2025, 12, 5)]})
    out = add_labels(df, tickets, period_end=date(2025, 12, 31), horizon=7).sort_values(["device_id", "obs_date"])
    d1 = out[out["device_id"] == 1]
    assert d1["days_to_failure"].iloc[:3].tolist() == [4, 3, 2]
    assert d1[TARGET_COLUMN].iloc[:3].tolist() == [1, 1, 1]
    assert d1["label_status"].iloc[-1] == "censored" and pd.isna(d1[TARGET_COLUMN].iloc[-1])
    d2 = out[out["device_id"] == 2]
    assert d2["label_status"].tolist() == ["known", "censored", "censored"]


def test_features_use_only_past_readings(layers, reference):
    cleaned = layers["cleaned"]
    devices = device_attributes(layers["inventory"], layers["specs"])
    cut = date(2025, 6, 30)
    full = compute_features(cleaned, devices, layers["weather"], reference)
    truncated = compute_features(cleaned[cleaned["obs_date"] <= cut], devices, layers["weather"], reference)
    merged = truncated.merge(full, on=["device_id", "obs_date"], suffixes=("_t", "_f"))
    assert len(merged) == len(truncated)
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(merged[f"{col}_t"], merged[f"{col}_f"], rtol=1e-9, atol=1e-9, err_msg=col)


def test_online_features_equal_batch(layers, reference, features_df, online_store):
    """Train/serve consistency: the numpy online path reproduces the batch vectors step by step."""
    cleaned = layers["cleaned"]
    hist = cleaned[cleaned["dataset"] == "HIST"]
    batch = features_df[features_df["dataset"] == "HIST"].set_index(["device_id", "obs_date"])
    devices = hist["device_id"].drop_duplicates().sample(4, random_state=0)
    checked = 0
    for device_id in devices:
        eid = entity_id_for(int(device_id))
        for row in hist[hist["device_id"] == device_id].sort_values("obs_date").to_dict(orient="records"):
            reading = {"obs_date": str(row["obs_date"]), **{m: None if pd.isna(row[m]) else row[m] for m in METRICS}}
            vector = online_store.push_reading(eid, reading)
            expected = batch.loc[(device_id, row["obs_date"])]
            np.testing.assert_allclose([vector[c] for c in FEATURE_COLUMNS], expected[FEATURE_COLUMNS].astype(float), rtol=1e-9, atol=1e-9)
            checked += 1
    assert checked > 100


def test_latest_device_features_imputes_missing(reference, layers):
    attrs = device_attributes(layers["inventory"], layers["specs"]).iloc[0].to_dict()
    history = [{"obs_date": f"2025-03-{d:02d}", **{m: None for m in METRICS}, "poll_success_pct": 100.0} for d in range(1, 4)]
    vector, cleaned = latest_device_features(history, attrs, {}, reference)
    assert all(np.isfinite(vector[c]) for c in FEATURE_COLUMNS if c not in WEB_FEATURES)
    assert cleaned["reboots"] == 0.0 and cleaned["cpu_avg_pct"] is not None


def test_weather_features():
    weather = pd.DataFrame({"date": [date(2025, 7, d) for d in range(1, 6)], "temp_max_c": [20, 30, 31, 25, 22], "thunderstorm": [False, True, False, False, False]})
    wf = weather_features(weather).set_index("obs_date")
    assert wf.loc[date(2025, 7, 3), "thunder_3d"] == 1.0 and wf.loc[date(2025, 7, 5), "thunder_3d"] == 0.0
    assert wf.loc[date(2025, 7, 5), "thunder_days_30d"] == 1.0


def test_suspected_subsystem():
    assert suspected_subsystem({"power_health_index": 0.1, "thermal_health_index": 2.0, "ports_health_index": 1.0, "optics_health_index": -1}) == "thermal"
    overheated = {"power_health_index": 4.0, "thermal_health_index": 1.5, "ports_health_index": 1.0, "optics_health_index": 0.0, "temp_available": 1.0}
    assert suspected_subsystem(dict(overheated, temp_margin_c=-2.0)) == "thermal"
    assert suspected_subsystem(dict(overheated, temp_margin_c=5.0)) == "power"
    assert suspected_subsystem(dict(overheated, temp_margin_c=-2.0, temp_available=0.0)) == "power"


def test_anomalies_precede_failures(known_df):
    pre = known_df.loc[known_df[TARGET_COLUMN] == 1, "anomaly_count_7d"].mean()
    healthy = known_df.loc[known_df["days_to_failure"].isna() | (known_df["days_to_failure"] > 30), "anomaly_count_7d"].mean()
    assert pre > 2 * healthy


def test_reference_stats_roundtrip(reference, tmp_path):
    path = str(tmp_path / "ref.json")
    save_reference_stats(reference, path)
    assert load_reference_stats(path) == reference
    assert {"metrics", "metrics_fleet", "features"} <= set(reference)


def test_device_split_is_disjoint(known_df):
    train, test = train_test_device_split(known_df, test_ratio=0.3, seed=3)
    assert set(train["device_id"]).isdisjoint(test["device_id"])
    assert len(train) + len(test) == len(known_df)
