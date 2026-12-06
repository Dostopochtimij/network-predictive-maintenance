from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import main
from src.data.columns import BASE_SENSORS, FEATURE_COLUMNS


@pytest.fixture()
def client(artifact, online_store, training_profile, monkeypatch):
    monkeypatch.setattr(main.ServiceState, "load", lambda self: None)
    main.state = main.ServiceState()
    main.state.artifact = artifact
    main.state.profile = training_profile
    main.state.online = online_store
    with TestClient(main.app) as c:
        yield c


@pytest.fixture()
def vector(features_df):
    return {c: float(features_df.iloc[-1][c]) for c in FEATURE_COLUMNS}


def _reading(cleaned_df, unit=3, cycle=1):
    row = cleaned_df[(cleaned_df["unit_id"] == unit) & (cleaned_df["cycle"] == cycle)].iloc[0]
    return {"dataset": "FD001_OPS", "unit_id": unit, "cycle": cycle, "sensor_1": 518.67, **{s: float(row[s]) for s in BASE_SENSORS}}


def test_health_and_model_info(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "test_lr:0.0.1", "online_store": True}
    info = client.get("/model/info").json()
    assert info["n_features"] == 32 and info["threshold"] == 0.5


def test_predict_by_features(client, vector):
    resp = client.post("/predict", json={"features": vector})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["will_fail_within_horizon"] == (body["failure_probability"] >= 0.5)
    assert body["latency_ms"] < 50 and "X-Process-Time-Ms" in resp.headers


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"entity_id": "FD001:1", "features": None, "extra": 1},
        {"entity_id": "bad id"},
    ],
)
def test_predict_rejects_bad_requests(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_validates_feature_values(client, vector):
    both = {"entity_id": "FD001:1", "features": vector}
    assert client.post("/predict", json=both).status_code == 422
    missing = {k: v for k, v in vector.items() if k != "sensor_2"}
    assert client.post("/predict", json={"features": missing}).status_code == 422
    out_of_range = dict(vector, sensor_2=10.0)
    resp = client.post("/predict", json={"features": out_of_range})
    assert resp.status_code == 422 and "sensor_2" in resp.text
    extra = dict(vector, sensor_1=518.67)
    assert client.post("/predict", json={"features": extra}).status_code == 422
    negative_std = dict(vector, sensor_2_roll_std_5=-1.0)
    assert client.post("/predict", json={"features": negative_std}).status_code == 422


def test_predict_reading_then_by_entity(client, cleaned_df):
    assert client.post("/predict", json={"entity_id": "FD001_OPS:3"}).status_code == 404
    for cycle in (1, 2, 3):
        resp = client.post("/predict/reading", json=_reading(cleaned_df, cycle=cycle))
        assert resp.status_code == 200, resp.text
    assert resp.json()["event_cycle"] == 3
    dup = client.post("/predict/reading", json=_reading(cleaned_df, cycle=2))
    assert dup.status_code == 409
    by_entity = client.post("/predict", json={"entity_id": "FD001_OPS:3"}).json()
    assert by_entity["event_cycle"] == 3
    assert by_entity["failure_probability"] == pytest.approx(resp.json()["failure_probability"])
    feats = client.get("/features/FD001_OPS:3").json()
    assert feats["event_cycle"] == 3 and len(feats["features"]) == 32
    assert client.get("/features/FD001_OPS:999").status_code == 404


def test_predict_reading_validation(client, cleaned_df):
    bad = _reading(cleaned_df)
    bad["sensor_11"] = 1000.0
    assert client.post("/predict/reading", json=bad).status_code == 422
    bad = _reading(cleaned_df)
    bad.pop("sensor_4")
    assert client.post("/predict/reading", json=bad).status_code == 422


def test_batch_prediction(client, vector):
    resp = client.post("/predict/batch", json={"items": [vector, vector]})
    assert resp.status_code == 200 and len(resp.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_monitoring_metrics_and_drift(client, features_df):
    assert client.get("/monitoring/drift").json()["status"] == "insufficient_data"
    rows = features_df.sample(60, random_state=0)
    for _, row in rows.iterrows():
        client.post("/predict", json={"features": {c: float(row[c]) for c in FEATURE_COLUMNS}})
    drift = client.get("/monitoring/drift").json()
    assert drift["status"] in {"ok", "warning", "alert"} and drift["n_observations"] == 60
    assert set(drift["features"]) == set(FEATURE_COLUMNS)
    metrics = client.get("/monitoring/metrics").json()
    assert metrics["predictions"] == 60 and metrics["latency_ms"]["p95"] is not None
    assert metrics["request_count"] >= 61


def test_service_degraded_without_model_and_redis(client, vector, fake_redis):
    main.state.artifact = None
    assert client.get("/health").json()["status"] == "degraded"
    assert client.post("/predict", json={"features": vector}).status_code == 503
    assert client.get("/model/info").status_code == 503
    fake_redis.alive = False
    assert client.get("/features/FD001:1").status_code == 503
