from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient


def test_health_and_predict(features_df, trained_artifact):
    from api.main import app, _STATE
    from src.models.train import load_model

    _STATE["artifact"] = load_model()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["model_loaded"] is True

    row = features_df.sort_values("rul").iloc[0]
    payload = {
        "features": {
            "sensor_2": float(row["sensor_2"]),
            "sensor_3": float(row["sensor_3"]),
            "sensor_4": float(row["sensor_4"]),
            "sensor_7": float(row["sensor_7"]),
            "sensor_8": float(row["sensor_8"]),
            "sensor_9": float(row["sensor_9"]),
            "sensor_11": float(row["sensor_11"]),
            "sensor_12": float(row["sensor_12"]),
            "sensor_13": float(row["sensor_13"]),
            "sensor_14": float(row["sensor_14"]),
            "sensor_15": float(row["sensor_15"]),
            "sensor_17": float(row["sensor_17"]),
            "sensor_20": float(row["sensor_20"]),
            "sensor_21": float(row["sensor_21"]),
            "op_setting_1": float(row.get("op_setting_1", 0)),
            "op_setting_2": float(row.get("op_setting_2", 0)),
            "sensor_2_roll_mean_5": float(row.get("sensor_2_roll_mean_5", row["sensor_2"])),
            "sensor_3_roll_mean_5": float(row.get("sensor_3_roll_mean_5", row["sensor_3"])),
            "sensor_4_roll_mean_5": float(row.get("sensor_4_roll_mean_5", row["sensor_4"])),
            "sensor_7_roll_mean_5": float(row.get("sensor_7_roll_mean_5", row["sensor_7"])),
            "sensor_11_roll_mean_5": float(row.get("sensor_11_roll_mean_5", row["sensor_11"])),
            "sensor_12_roll_mean_5": float(row.get("sensor_12_roll_mean_5", row["sensor_12"])),
            "sensor_15_roll_mean_5": float(row.get("sensor_15_roll_mean_5", row["sensor_15"])),
            "sensor_17_roll_mean_5": float(row.get("sensor_17_roll_mean_5", row["sensor_17"])),
            "sensor_2_roll_std_5": float(row.get("sensor_2_roll_std_5", 0)),
            "sensor_4_roll_std_5": float(row.get("sensor_4_roll_std_5", 0)),
            "sensor_11_roll_std_5": float(row.get("sensor_11_roll_std_5", 0)),
            "sensor_2_delta": float(row.get("sensor_2_delta", 0)),
            "sensor_4_delta": float(row.get("sensor_4_delta", 0)),
            "sensor_11_delta": float(row.get("sensor_11_delta", 0)),
            "sensor_15_delta": float(row.get("sensor_15_delta", 0)),
        }
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["probability_fail_7d"] <= 1.0
    assert data["will_fail_within_7"] in (0, 1)
    assert data["latency_ms"] < 500  # generous in CI; prod target 50ms

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["request_count"] >= 1


def test_predict_validation_error(trained_artifact):
    from api.main import app, _STATE
    from src.models.train import load_model

    _STATE["artifact"] = load_model()
    client = TestClient(app)
    resp = client.post("/predict", json={})
    assert resp.status_code == 400
