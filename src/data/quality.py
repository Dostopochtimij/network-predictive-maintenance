"""Data quality checks along the five dimensions from the course (lesson 71).

Batch: `profile_dataframe` scores a telemetry table. Streaming: `validate_reading` checks the
schema of a single Kafka message (violations are routed to the dead letter queue) and
`repair_reading` nulls physically impossible values exactly like the batch cleaning.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from src.data.columns import METRIC_RANGES, METRICS, REQUIRED_METRICS, STRUCTURAL_METRICS


def profile_dataframe(df: pd.DataFrame, period_end: date | None = None) -> dict[str, float]:
    """Completeness, uniqueness, validity, consistency and timeliness as percentages.

    - completeness: non-null share of metrics that are not structurally absent;
    - uniqueness: share of unique (device_id, obs_date);
    - validity: share of rows with all metrics inside physical ranges;
    - consistency: share of day-to-day steps equal to one day within a device (no gaps);
    - timeliness: share of devices that reported on the last day of the period (of the active ones).
    """
    metrics = [c for c in METRICS if c in df.columns]
    measured = [c for c in metrics if c not in STRUCTURAL_METRICS]
    total_cells = max(1, df[measured].size)
    completeness = 100.0 * (1 - df[measured].isna().sum().sum() / total_cells)

    uniqueness = 100.0 * (1 - df.duplicated(subset=["device_id", "obs_date"]).sum() / max(1, len(df)))

    in_range = pd.Series(True, index=df.index)
    for col in metrics:
        lo, hi = METRIC_RANGES[col]
        in_range &= df[col].between(lo, hi) | df[col].isna()
    validity = 100.0 * in_range.mean() if len(df) else 100.0

    dates = pd.to_datetime(df["obs_date"])
    ordered = df.assign(_d=dates).drop_duplicates(["device_id", "_d"]).sort_values(["device_id", "_d"])
    steps = ordered.groupby("device_id")["_d"].diff().dropna().dt.days
    consistency = 100.0 * (steps == 1).mean() if len(steps) else 100.0

    end = pd.Timestamp(period_end) if period_end else dates.max()
    last_seen = ordered.groupby("device_id")["_d"].max()
    active = last_seen[last_seen >= end - pd.Timedelta(days=7)]
    timeliness = 100.0 * (active == end).mean() if len(active) else 100.0

    scores = {
        "completeness": round(float(completeness), 3),
        "uniqueness": round(float(uniqueness), 3),
        "validity": round(float(validity), 3),
        "consistency": round(float(consistency), 3),
        "timeliness": round(float(timeliness), 3),
    }
    scores["overall"] = round(sum(scores.values()) / len(scores), 3)
    return scores


def validate_reading(payload: dict[str, Any]) -> list[str]:
    """Schema problems of one streaming message (empty list means valid); such messages go to the DLQ."""
    errors = []
    device_id = payload.get("device_id")
    if not isinstance(device_id, int) or isinstance(device_id, bool) or device_id <= 0:
        errors.append(f"invalid device_id={device_id!r}")
    try:
        date.fromisoformat(str(payload.get("obs_date")))
    except ValueError:
        errors.append(f"invalid obs_date={payload.get('obs_date')!r}")
    for col in METRICS:
        value = payload.get(col)
        if value is None:
            if col in REQUIRED_METRICS:
                errors.append(f"missing {col}")
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"non-numeric {col}")
    return errors


def repair_reading(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Same rule as the batch cleaning: values outside the physical range (sensor glitch,
    counter reset/overflow) become NULL and are imputed downstream. Returns the repaired copy
    and the list of nulled metrics."""
    out = dict(payload)
    repaired = []
    for col in METRICS:
        value = out.get(col)
        if value is None:
            continue
        lo, hi = METRIC_RANGES[col]
        if not lo <= value <= hi:
            out[col] = None
            repaired.append(f"{col}={value}")
    return out, repaired
