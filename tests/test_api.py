from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from src.data.columns import FEATURE_COLUMNS, METRICS, entity_id_for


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


@pytest.fixture()
def device_rows(layers):
    hist = layers["cleaned"][layers["cleaned"]["dataset"] == "HIST"]
    device_id = int(hist["device_id"].iloc[0])
    return hist[hist["device_id"] == device_id].sort_values("obs_date").head(5)


def _reading(row) -> dict:
    payload = {"device_id": int(row["device_id"]), "obs_date": str(row["obs_date"]), "firmware": "1.0"}
    payload.update({m: None if pd.isna(row[m]) else float(row[m]) for m in METRICS})
    return payload


def test_health_and_model_info(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "test_lr:0.0.1", "online_store": True}
    info = client.get("/model/info").json()
    assert info["n_features"] == len(FEATURE_COLUMNS) and info["threshold"] == 0.5 and info["horizon_days"] == 7


def test_predict_by_features(client, vector):
    resp = client.post("/predict", json={"features": vector})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["suspected_subsystem"] in {"power", "thermal", "ports", "optics"}
    assert body["will_fail_within_horizon"] == (body["failure_probability"] >= 0.5)
    assert body["latency_ms"] < 50 and "X-Process-Time-Ms" in resp.headers


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"entity_id": "SW-0001", "features": None, "extra": 1},
        {"entity_id": "sw-0001"},
        {"entity_id": "SW-1"},
    ],
)
def test_predict_rejects_bad_requests(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_validates_feature_values(client, vector):
    assert client.post("/predict", json={"entity_id": "SW-0001", "features": vector}).status_code == 422
    missing = {k: v for k, v in vector.items() if k != "reboots_7d"}
    assert client.post("/predict", json={"features": missing}).status_code == 422
    resp = client.post("/predict", json={"features": dict(vector, poll_success_pct=150.0)})
    assert resp.status_code == 422 and "poll_success_pct" in resp.text
    assert client.post("/predict", json={"features": dict(vector, site_attic=2.0)}).status_code == 422
    assert client.post("/predict", json={"features": dict(vector, temp_c=40.0)}).status_code == 422  # not a model feature


def test_predict_reading_then_by_entity(client, device_rows):
    eid = entity_id_for(int(device_rows["device_id"].iloc[0]))
    assert client.post("/predict", json={"entity_id": eid}).status_code == 404
    resp = None
    for _, row in device_rows.iterrows():
        resp = client.post("/predict/reading", json=_reading(row))
        assert resp.status_code == 200, resp.text
    last_date = str(device_rows["obs_date"].iloc[-1])
    assert resp.json()["event_date"] == last_date
    dup = client.post("/predict/reading", json=_reading(device_rows.iloc[2]))
    assert dup.status_code == 409
    by_entity = client.post("/predict", json={"entity_id": eid}).json()
    assert by_entity["event_date"] == last_date
    assert by_entity["failure_probability"] == pytest.approx(resp.json()["failure_probability"])
    feats = client.get(f"/features/{eid}").json()
    assert feats["event_date"] == last_date and len(feats["features"]) == len(FEATURE_COLUMNS)
    assert client.get("/features/SW-9998").status_code == 404
    assert client.get("/features/bad-id").status_code == 422


def test_predict_reading_validation(client, device_rows):
    row = device_rows.iloc[0]
    bad = dict(_reading(row), cpu_avg_pct=255.0)
    assert client.post("/predict/reading", json=bad).status_code == 422
    no_poll = _reading(row)
    no_poll.pop("poll_success_pct")
    assert client.post("/predict/reading", json=no_poll).status_code == 422
    assert client.post("/predict/reading", json=dict(_reading(row), unknown_metric=1.0)).status_code == 422
    unknown = dict(_reading(row), device_id=9999)
    assert client.post("/predict/reading", json=unknown).status_code == 404


def test_batch_prediction(client, vector):
    resp = client.post("/predict/batch", json={"items": [vector, vector]})
    assert resp.status_code == 200 and len(resp.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_fleet_top_risk(client, features_df, online_store):
    assert client.get("/fleet/top-risk").json()["devices"] == 0
    latest = features_df[features_df["dataset"] == "HIST"].sort_values("obs_date").groupby("device_id").tail(1)
    for _, row in latest.iterrows():
        online_store.set_features(entity_id_for(int(row["device_id"])), {c: float(row[c]) for c in FEATURE_COLUMNS}, event_date=str(row["obs_date"]))
    body = client.get("/fleet/top-risk", params={"limit": 5}).json()
    silent = (latest["obs_date"].max() - latest["obs_date"]).map(lambda d: d.days) > 2
    assert body["devices"] == int((~silent).sum()) and body["stale"] == int(silent.sum()) > 0 and len(body["items"]) == 5
    assert client.get("/fleet/top-risk", params={"max_age_days": 365}).json()["devices"] == len(latest)
    probas = [item["failure_probability"] for item in body["items"]]
    assert probas == sorted(probas, reverse=True)
    assert client.get("/fleet/top-risk", params={"limit": 0}).status_code == 422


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
    assert client.get("/features/SW-0001").status_code == 503
