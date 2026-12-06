"""Pydantic schemas: request validation for the inference API."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from src.data.columns import (
    ENTITY_PATTERN,
    FEATURE_COLUMNS,
    METRIC_RANGES,
    METRICS,
    REQUIRED_METRICS,
    STATIC_FEATURES,
    entity_id_for,
    feature_description,
)

_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)
BINARY_FEATURES = {f for f in STATIC_FEATURES if f not in ("age_years", "outdoor_links")} | {"fanless", "thunder_3d"}


def _feature_fields() -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for name in FEATURE_COLUMNS:
        if name in METRIC_RANGES:
            lo, hi = METRIC_RANGES[name]
            fields[name] = (float, Field(..., ge=lo, le=hi, description=feature_description(name)))
        elif name in BINARY_FEATURES:
            fields[name] = (float, Field(..., ge=0, le=1, description=feature_description(name)))
        else:
            fields[name] = (float, Field(..., description=feature_description(name)))
    return fields


def _metric_fields() -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for name in METRICS:
        lo, hi = METRIC_RANGES[name]
        if name in REQUIRED_METRICS:
            fields[name] = (float, Field(..., ge=lo, le=hi, description=feature_description(name)))
        else:
            fields[name] = (float | None, Field(None, ge=lo, le=hi, description=feature_description(name)))
    return fields


FeatureVector = create_model("FeatureVector", __config__=_STRICT, **_feature_fields())

MetricValues = create_model("MetricValues", __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **_metric_fields())


class SwitchReading(MetricValues):  # type: ignore[misc, valid-type]
    """One daily SNMP/syslog reading of a switch; metrics may be null (no sensor, SNMP timeout)."""

    device_id: int = Field(..., gt=0, le=9999, examples=[17])
    obs_date: date = Field(..., examples=["2026-01-15"])
    firmware: str | None = Field(None, max_length=32)

    @property
    def entity_id(self) -> str:
        return entity_id_for(self.device_id)


class PredictRequest(BaseModel):
    """Either an entity id (features from the online store) or an explicit feature vector."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str | None = Field(None, pattern=ENTITY_PATTERN, examples=["SW-0017"])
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
Subsystem = Literal["power", "thermal", "ports", "optics"]


class PredictResponse(BaseModel):
    entity_id: str | None
    event_date: str | None = None
    failure_probability: float
    will_fail_within_horizon: bool
    risk_level: RiskLevel
    suspected_subsystem: Subsystem
    threshold: float
    horizon_days: int
    model_version: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    latency_ms: float


class TopRiskResponse(BaseModel):
    devices: int
    above_threshold: int
    stale: int = Field(description="switches without telemetry for more than max_age_days: silent, likely failed or replaced")
    items: list[PredictResponse]
    latency_ms: float


class FeaturesResponse(BaseModel):
    entity_id: str
    event_date: str | None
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
    horizon_days: int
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
