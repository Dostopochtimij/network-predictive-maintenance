"""Loading and validation of the deployed model artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, settings

REQUIRED_KEYS = {"model", "feature_columns", "threshold", "model_name", "model_version"}


class ModelValidationError(ValueError):
    pass


def validate_artifact(artifact: dict[str, Any]) -> None:
    """Structural check plus a smoke prediction on a zero vector."""
    missing = REQUIRED_KEYS - set(artifact)
    if missing:
        raise ModelValidationError(f"Invalid model artifact, missing keys: {sorted(missing)}")
    if not 0.0 < float(artifact["threshold"]) < 1.0:
        raise ModelValidationError(f"Threshold out of (0, 1): {artifact['threshold']}")
    cols = artifact["feature_columns"]
    if not cols or len(set(cols)) != len(cols):
        raise ModelValidationError("Feature columns are empty or duplicated")
    probe = pd.DataFrame(np.zeros((1, len(cols))), columns=cols)
    proba = artifact["model"].predict_proba(probe)
    if proba.shape != (1, 2) or not np.isfinite(proba).all():
        raise ModelValidationError(f"Smoke prediction failed: shape={proba.shape}")


def load_model(path: str | Path | None = None, validate: bool = True) -> dict[str, Any]:
    model_path = Path(path) if path else settings.resolve_path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict):
        raise ModelValidationError("Model artifact must be a dict")
    if validate:
        validate_artifact(artifact)
    return artifact


def load_training_profile(path: str | Path | None = None) -> dict:
    profile_path = Path(path) if path else PROJECT_ROOT / "models" / "training_profile.json"
    return json.loads(profile_path.read_text(encoding="utf-8"))
