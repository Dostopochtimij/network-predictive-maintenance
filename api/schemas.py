"""Pydantic schemas: request validation for the inference API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src.data.columns import BASE_SENSORS, FEATURE_COLUMNS, feature_description
from src.data.quality import SENSOR_RANGES

ENTITY_PATTERN = r"^[A-Z0-9_]+:\d+$"

_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)


def _sensor_field(name: str):
    lo, hi = SENSOR_RANGES[name]
    return (float, Field(..., ge=lo, le=hi, description=feature_description(name)))


def _feature_fields() -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for name in FEATURE_COLUMNS:
        if name in SENSOR_RANGES:
            fields[name] = _sensor_field(name)
        elif "_roll_std_" in name:
            fields[name] = (float, Field(..., ge=0, description=feature_description(name)))
        else:
            fields[name] = (float, Field(..., description=feature_description(name)))
    return fields


FeatureVector = create_model("FeatureVector", __config__=_STRICT, **_feature_fields())

SensorValues = create_model(
    "SensorValues",
    __config__=ConfigDict(extra="ignore", allow_inf_nan=False),
    **{name: _sensor_field(name) for name in BASE_SENSORS},
)


class SensorReading(SensorValues):  # type: ignore[misc, valid-type]
    """One raw telemetry message; extra sensors (constant in FD001) are accepted and ignored."""

    dataset: str = Field("FD001_OPS", pattern=r"^[A-Z0-9_]+$")
    unit_id: int = Field(..., gt=0)
    cycle: int = Field(..., gt=0, le=10_000)

    @property
    def entity_id(self) -> str:
        return f"{self.dataset}:{self.unit_id}"


class PredictRequest(BaseModel):
    """Either an entity id (features from the online store) or an explicit feature vector."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str | None = Field(None, pattern=ENTITY_PATTERN, examples=["FD001_OPS:34"])
    features: FeatureVector | None = None  # type: ignore[valid-type]

    @model_validator(mode="after")
    def exactly_one_source(self):
        if (self.entity_id is None) == (self.features is None):
            raise ValueError("provide exactly one of 'entity_id' or 'features'")
        return self


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[FeatureVector] = Field(..., min_length=1, max_length=1000)  # type: ignore[valid-type]


RiskLevel = Literal["low", "medium", "high"]


class PredictResponse(BaseModel):
    entity_id: str | None
    event_cycle: int | None = None
    failure_probability: float
    will_fail_within_horizon: bool
    risk_level: RiskLevel
    threshold: float
    horizon_cycles: int
    model_version: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    latency_ms: float


class FeaturesResponse(BaseModel):
    entity_id: str
    event_cycle: int | None
    updated_at: str | None
    features: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    online_store: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    horizon_cycles: int
    trained_at: str | None
    n_features: int
    feature_columns: list[str]
    test_metrics: dict[str, float]


class MetricsResponse(BaseModel):
    uptime_seconds: float
    request_count: int
    error_count: int
    predictions: int
    alerts: int
    alert_rate: float | None
    latency_ms: dict[str, float | None]
    stream: dict[str, int]


class DriftResponse(BaseModel):
    status: Literal["ok", "warning", "alert", "insufficient_data"]
    n_observations: int
    min_observations: int
    max_psi: float | None = None
    drifted_features: list[str] = Field(default_factory=list)
    features: dict[str, dict[str, Any]] = Field(default_factory=dict)
