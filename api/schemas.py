"""Pydantic schemas for FastAPI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class SensorFeatures(BaseModel):
    op_setting_1: float = 0.0
    op_setting_2: float = 0.0
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float
    sensor_2_roll_mean_5: float | None = None
    sensor_3_roll_mean_5: float | None = None
    sensor_4_roll_mean_5: float | None = None
    sensor_7_roll_mean_5: float | None = None
    sensor_11_roll_mean_5: float | None = None
    sensor_12_roll_mean_5: float | None = None
    sensor_15_roll_mean_5: float | None = None
    sensor_17_roll_mean_5: float | None = None
    sensor_2_roll_std_5: float | None = 0.0
    sensor_4_roll_std_5: float | None = 0.0
    sensor_11_roll_std_5: float | None = 0.0
    sensor_2_delta: float | None = 0.0
    sensor_4_delta: float | None = 0.0
    sensor_11_delta: float | None = 0.0
    sensor_15_delta: float | None = 0.0

    @field_validator("*", mode="before")
    @classmethod
    def none_to_default(cls, v):
        return v


class PredictRequest(BaseModel):
    entity_id: str | None = Field(default=None, description="Optional entity id for online feature lookup")
    features: SensorFeatures | None = None

    @field_validator("features")
    @classmethod
    def require_features_or_entity(cls, v, info):
        return v


class PredictResponse(BaseModel):
    entity_id: str | None
    probability_fail_7d: float
    will_fail_within_7: int
    threshold: float
    model_name: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None


class MetricsResponse(BaseModel):
    request_count: int
    positive_predictions: int
    negative_predictions: int
    latency_p95_ms: float | None
    extra: dict[str, Any] = Field(default_factory=dict)
