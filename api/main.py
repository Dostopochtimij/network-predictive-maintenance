"""FastAPI inference service: probability that an access switch fails within 7 days.

Endpoints:
  GET  /health                 liveness + dependencies
  GET  /model/info             deployed model, threshold, features, offline metrics
  POST /predict                by entity_id (online feature store) or by a feature vector
  POST /predict/reading        daily SNMP reading -> online features (Redis history) -> prediction
  POST /predict/batch          up to 1000 feature vectors
  GET  /fleet/top-risk         the riskiest switches of the fleet (NOC work list)
  GET  /features/{entity_id}   current online feature vector
  GET  /monitoring/metrics     requests, errors, latency percentiles, alert rate, stream stats
  GET  /monitoring/drift       PSI of recent request features vs the training profile
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query, Request

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    DriftResponse,
    FeaturesResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    SwitchReading,
    TopRiskResponse,
)
from src.data.columns import ENTITY_PATTERN, FEATURE_COLUMNS, METRICS
from src.data.features import suspected_subsystem
from src.models.loader import load_model, load_training_profile
from src.monitoring.drift import drift_report
from src.utils.config import settings

logger = logging.getLogger("api")

DRIFT_WINDOW = 1000
DRIFT_MIN_OBSERVATIONS = 50


class ServiceState:
    def __init__(self) -> None:
        self.artifact: dict[str, Any] | None = None
        self.profile: dict | None = None
        self.online = None
        self.started = time.time()
        self.requests = 0
        self.errors = 0
        self.predictions = 0
        self.alerts = 0
        self.latencies: deque[float] = deque(maxlen=5000)
        self.recent: deque[dict[str, float]] = deque(maxlen=DRIFT_WINDOW)

    def load(self) -> None:
        try:
            self.artifact = load_model()
            logger.info("Loaded model %s v%s", self.artifact["model_name"], self.artifact["model_version"])
        except Exception as exc:  # noqa: BLE001 - service starts degraded, /health reports it
            logger.warning("Model not loaded: %s", exc)
            self.artifact = None
        try:
            self.profile = load_training_profile()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Training profile not loaded: %s", exc)

    def online_store(self):
        if self.online is None:
            from src.feature_store.online import OnlineFeatureStore

            self.online = OnlineFeatureStore()
        return self.online


state = ServiceState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="Switch Predictive Maintenance API",
    description="Вероятность отказа коммутатора доступа (D-Link DES-1100/1210/1228/3052/3200, TP-Link T2600G/T2700G) в ближайшие 7 суток",
    version="3.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        state.errors += 1
        raise
    state.requests += 1
    if response.status_code >= 500:
        state.errors += 1
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
    return response


def _artifact() -> dict[str, Any]:
    if state.artifact is None:
        state.load()
    if state.artifact is None:
        raise HTTPException(status_code=503, detail="Model is not available")
    return state.artifact


def _online():
    try:
        store = state.online_store()
        if not store.ping():
            raise ConnectionError("redis ping failed")
        return store
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Online feature store unavailable: {exc}") from exc


def _risk_level(proba: float, threshold: float) -> str:
    if proba >= threshold:
        return "high"
    return "medium" if proba >= threshold / 2 else "low"


def _score(vectors: list[dict[str, float]]) -> np.ndarray:
    art = _artifact()
    cols = art["feature_columns"]
    missing = sorted({c for v in vectors for c in cols if c not in v})
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    frame = pd.DataFrame([[v[c] for c in cols] for v in vectors], columns=cols)
    return art["model"].predict_proba(frame)[:, 1]


def _response(vector: dict[str, float], proba: float, started: float, entity_id: str | None = None, event_date: str | None = None, track: bool = True) -> PredictResponse:
    art = _artifact()
    threshold = float(art["threshold"])
    alert = proba >= threshold
    latency = (time.perf_counter() - started) * 1000
    if track:
        state.predictions += 1
        state.alerts += int(alert)
        state.latencies.append(latency)
        state.recent.append(vector)
    return PredictResponse(
        entity_id=entity_id,
        event_date=event_date,
        failure_probability=round(float(proba), 6),
        will_fail_within_horizon=bool(alert),
        risk_level=_risk_level(proba, threshold),
        suspected_subsystem=suspected_subsystem(vector),
        threshold=threshold,
        horizon_days=int(art.get("failure_horizon", settings.failure_horizon)),
        model_version=f"{art['model_name']}:{art['model_version']}",
        latency_ms=round(latency, 3),
    )


def _vector(record: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in record.items() if k in FEATURE_COLUMNS}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    online_ok = False
    try:
        online_ok = state.online_store().ping()
    except Exception:  # noqa: BLE001
        online_ok = False
    art = state.artifact
    return HealthResponse(
        status="ok" if art is not None else "degraded",
        model_loaded=art is not None,
        model_version=f"{art['model_name']}:{art['model_version']}" if art else None,
        online_store=online_ok,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    art = _artifact()
    return ModelInfoResponse(
        model_name=art["model_name"],
        model_version=art["model_version"],
        threshold=float(art["threshold"]),
        horizon_days=int(art.get("failure_horizon", settings.failure_horizon)),
        trained_at=art.get("trained_at"),
        n_features=len(art["feature_columns"]),
        feature_columns=art["feature_columns"],
        test_metrics=art.get("metrics", {}),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    started = time.perf_counter()
    if req.features is not None:
        vector = req.features.model_dump()
        return _response(vector, float(_score([vector])[0]), started)

    record = _online().get_record(req.entity_id)
    vector = _vector(record)
    if not vector:
        raise HTTPException(status_code=404, detail=f"No online features for {req.entity_id}")
    return _response(vector, float(_score([vector])[0]), started, req.entity_id, record.get("event_date"))


@app.post("/predict/reading", response_model=PredictResponse)
def predict_reading(reading: SwitchReading) -> PredictResponse:
    from src.feature_store.online import UnknownDeviceError

    started = time.perf_counter()
    store = _online()
    payload = {"obs_date": reading.obs_date.isoformat(), **{m: getattr(reading, m) for m in METRICS}}
    try:
        vector = store.push_reading(reading.entity_id, payload)
    except UnknownDeviceError:
        raise HTTPException(status_code=404, detail=f"Unknown device {reading.entity_id}: not in the inventory") from None
    if vector is None:
        raise HTTPException(status_code=409, detail=f"{reading.obs_date} is not newer than the last stored reading of {reading.entity_id}")
    return _response(vector, float(_score([vector])[0]), started, reading.entity_id, reading.obs_date.isoformat())


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    started = time.perf_counter()
    vectors = [item.model_dump() for item in req.items]
    probas = _score(vectors)
    predictions = [_response(v, float(p), started) for v, p in zip(vectors, probas)]
    return BatchPredictResponse(predictions=predictions, latency_ms=round((time.perf_counter() - started) * 1000, 3))


@app.get("/fleet/top-risk", response_model=TopRiskResponse)
def fleet_top_risk(limit: int = Query(20, ge=1, le=500), max_age_days: int = Query(2, ge=0, le=365)) -> TopRiskResponse:
    started = time.perf_counter()
    records = {e: r for e, r in _online().all_records().items() if _vector(r)}
    if not records:
        return TopRiskResponse(devices=0, above_threshold=0, stale=0, items=[], latency_ms=0.0)
    dates = {e: pd.Timestamp(r["event_date"]) for e, r in records.items() if r.get("event_date")}
    freshest = max(dates.values(), default=None)
    entities = [e for e in records if freshest is None or e not in dates or (freshest - dates[e]).days <= max_age_days]
    vectors = [_vector(records[e]) for e in entities]
    probas = _score(vectors)
    threshold = float(_artifact()["threshold"])
    order = np.argsort(-probas)[:limit]
    items = [_response(vectors[i], float(probas[i]), started, entities[i], records[entities[i]].get("event_date"), track=False) for i in order]
    return TopRiskResponse(
        devices=len(entities),
        above_threshold=int((probas >= threshold).sum()),
        stale=len(records) - len(entities),
        items=items,
        latency_ms=round((time.perf_counter() - started) * 1000, 3),
    )


@app.get("/features/{entity_id}", response_model=FeaturesResponse)
def features(entity_id: str = Path(..., pattern=ENTITY_PATTERN)) -> FeaturesResponse:
    record = _online().get_record(entity_id)
    vector = _vector(record)
    if not vector:
        raise HTTPException(status_code=404, detail=f"No online features for {entity_id}")
    return FeaturesResponse(entity_id=entity_id, event_date=record.get("event_date"), updated_at=record.get("updated_at"), features=vector)


@app.get("/monitoring/metrics", response_model=MetricsResponse)
def monitoring_metrics() -> MetricsResponse:
    lats = list(state.latencies)

    def pct(q: float) -> float | None:
        return round(float(np.percentile(lats, q)), 3) if lats else None

    stream: dict[str, int] = {}
    try:
        from streaming.consumer import STATS_KEY

        stream = {k: int(v) for k, v in state.online_store().client.hgetall(STATS_KEY).items()}
    except Exception:  # noqa: BLE001 - stream stats are optional
        stream = {}
    return MetricsResponse(
        uptime_seconds=round(time.time() - state.started, 1),
        request_count=state.requests,
        error_count=state.errors,
        predictions=state.predictions,
        alerts=state.alerts,
        alert_rate=round(state.alerts / state.predictions, 4) if state.predictions else None,
        latency_ms={"p50": pct(50), "p95": pct(95), "p99": pct(99)},
        stream=stream,
    )


@app.get("/monitoring/drift", response_model=DriftResponse)
def monitoring_drift() -> DriftResponse:
    n = len(state.recent)
    if state.profile is None or n < DRIFT_MIN_OBSERVATIONS:
        return DriftResponse(status="insufficient_data", n_observations=n, min_observations=DRIFT_MIN_OBSERVATIONS)
    report = drift_report(state.profile, pd.DataFrame(list(state.recent)))
    return DriftResponse(min_observations=DRIFT_MIN_OBSERVATIONS, **report)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=False)
