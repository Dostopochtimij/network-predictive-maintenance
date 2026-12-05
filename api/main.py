"""FastAPI service for predictive maintenance inference."""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, MetricsResponse, PredictRequest, PredictResponse
from src.models.train import load_model
from src.utils.config import settings

logger = logging.getLogger(__name__)

_STATE: dict[str, Any] = {
    "artifact": None,
    "request_count": 0,
    "positive": 0,
    "negative": 0,
    "latencies_ms": deque(maxlen=1000),
}


def _fill_missing_features(payload: dict[str, Any], feature_columns: list[str]) -> list[float]:
    values = []
    for col in feature_columns:
        val = payload.get(col)
        if val is None:
            # derive simple defaults from base sensor if rolling missing
            if "_roll_mean_5" in col:
                base = col.replace("_roll_mean_5", "")
                val = payload.get(base, 0.0)
            else:
                val = 0.0
        values.append(float(val))
    return values


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _STATE["artifact"] = load_model()
        logger.info("Loaded model %s", _STATE["artifact"].get("model_name"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Model not loaded at startup: %s", exc)
        _STATE["artifact"] = None
    yield


app = FastAPI(title="PdM Predictive Maintenance API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    art = _STATE["artifact"]
    return HealthResponse(
        status="ok" if art else "degraded",
        model_loaded=art is not None,
        model_name=None if not art else art.get("model_name"),
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    lats = list(_STATE["latencies_ms"])
    p95 = float(np.percentile(lats, 95)) if lats else None
    return MetricsResponse(
        request_count=_STATE["request_count"],
        positive_predictions=_STATE["positive"],
        negative_predictions=_STATE["negative"],
        latency_p95_ms=p95,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    art = _STATE["artifact"]
    if art is None:
        try:
            art = load_model()
            _STATE["artifact"] = art
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc

    feature_payload: dict[str, Any] = {}
    if req.entity_id:
        try:
            from src.feature_store.online import OnlineFeatureStore

            online = OnlineFeatureStore()
            feature_payload.update(online.get_features(req.entity_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Online store read failed: %s", exc)

    if req.features is not None:
        feature_payload.update(req.features.model_dump())

    if not feature_payload:
        raise HTTPException(status_code=400, detail="Provide features and/or entity_id with online features")

    cols = art["feature_columns"]
    vector = np.array([_fill_missing_features(feature_payload, cols)])
    model = art["model"]
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(vector)[0, 1])
    else:
        score = float(model.decision_function(vector)[0])
        proba = 1 / (1 + np.exp(-score))
    threshold = float(art.get("threshold", settings.inference_threshold))
    label = int(proba >= threshold)

    latency_ms = (time.perf_counter() - start) * 1000
    _STATE["request_count"] += 1
    _STATE["latencies_ms"].append(latency_ms)
    if label:
        _STATE["positive"] += 1
    else:
        _STATE["negative"] += 1

    return PredictResponse(
        entity_id=req.entity_id,
        probability_fail_7d=proba,
        will_fail_within_7=label,
        threshold=threshold,
        model_name=art.get("model_name", "unknown"),
        latency_ms=latency_ms,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=False)
