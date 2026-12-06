"""Data drift monitoring with the Population Stability Index (lesson 78).

PSI < 0.1: no drift, 0.1-0.25: moderate drift (investigate), > 0.25: significant drift (retrain).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PSI_WARN = 0.1
PSI_ALERT = 0.25
_EPS = 1e-4


def build_profile(df: pd.DataFrame, columns: Iterable[str], bins: int = 10) -> dict[str, dict[str, list[float]]]:
    """Decile bin edges and expected shares of each feature on the training data."""
    profile = {}
    for col in columns:
        values = df[col].dropna().to_numpy()
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(values, bins=edges)
        profile[col] = {"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist()}
    return profile


def psi(expected: Iterable[float], edges: Iterable[float], actual_values: Iterable[float]) -> float:
    expected = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    counts, _ = np.histogram(np.asarray(list(actual_values), dtype=float), bins=np.asarray(edges, dtype=float))
    actual = np.clip(counts / max(1, counts.sum()), _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_status(value: float) -> str:
    if value > PSI_ALERT:
        return "alert"
    if value > PSI_WARN:
        return "warning"
    return "ok"


def drift_report(profile: dict, current: pd.DataFrame) -> dict:
    features = {}
    for col, spec in profile.items():
        if col not in current.columns or current[col].dropna().empty:
            continue
        value = psi(spec["expected"], spec["edges"], current[col].dropna())
        features[col] = {"psi": round(value, 4), "status": drift_status(value)}
    worst = max((f["psi"] for f in features.values()), default=0.0)
    return {
        "n_observations": int(len(current)),
        "max_psi": worst,
        "status": drift_status(worst),
        "drifted_features": sorted(k for k, v in features.items() if v["status"] != "ok"),
        "features": features,
    }


def save_profile(profile: dict, path: Path) -> None:
    path.write_text(json.dumps(profile), encoding="utf-8")


def load_profile(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
