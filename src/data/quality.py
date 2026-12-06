"""Data quality checks along the five dimensions from the course (lesson 71).

Batch: `profile_dataframe` scores a whole table. Streaming: `validate_reading` checks a
single Kafka message; invalid messages are routed to the dead letter queue.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data.columns import BASE_SENSORS

# Physically plausible ranges for FD001 sensors (wide margins around observed min/max).
SENSOR_RANGES: dict[str, tuple[float, float]] = {
    "sensor_2": (600.0, 700.0),
    "sensor_3": (1500.0, 1700.0),
    "sensor_4": (1300.0, 1500.0),
    "sensor_7": (500.0, 600.0),
    "sensor_8": (2300.0, 2500.0),
    "sensor_9": (8900.0, 9400.0),
    "sensor_11": (45.0, 50.0),
    "sensor_12": (500.0, 540.0),
    "sensor_13": (2300.0, 2500.0),
    "sensor_14": (8000.0, 8400.0),
    "sensor_15": (8.0, 9.0),
    "sensor_17": (380.0, 410.0),
    "sensor_20": (36.0, 41.0),
    "sensor_21": (21.0, 25.0),
}


def profile_dataframe(df: pd.DataFrame, key: tuple[str, str] = ("unit_id", "cycle")) -> dict[str, float]:
    """Completeness, uniqueness, validity, consistency and timeliness as percentages."""
    sensors = [c for c in BASE_SENSORS if c in df.columns]
    total_cells = max(1, df[sensors].size)
    completeness = 100.0 * (1 - df[sensors].isna().sum().sum() / total_cells)

    uniqueness = 100.0 * (1 - df.duplicated(subset=list(key)).sum() / max(1, len(df)))

    in_range = pd.Series(True, index=df.index)
    for col in sensors:
        lo, hi = SENSOR_RANGES.get(col, (float("-inf"), float("inf")))
        in_range &= df[col].between(lo, hi) | df[col].isna()
    validity = 100.0 * in_range.mean() if len(df) else 100.0

    ordered = df.sort_values(list(key))
    steps = ordered.groupby(key[0])[key[1]].diff().dropna()
    consistency = 100.0 * (steps == 1).mean() if len(steps) else 100.0

    starts = ordered.groupby(key[0])[key[1]].min()
    timeliness = 100.0 * (starts == 1).mean() if len(starts) else 100.0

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
    """Return a list of problems for one streaming message (empty list means valid)."""
    errors = []
    for field_name in ("unit_id", "cycle"):
        value = payload.get(field_name)
        if value is None:
            errors.append(f"missing {field_name}")
        elif not isinstance(value, (int, float)) or value <= 0:
            errors.append(f"invalid {field_name}={value!r}")
    for col in BASE_SENSORS:
        value = payload.get(col)
        if value is None:
            errors.append(f"missing {col}")
            continue
        if not isinstance(value, (int, float)):
            errors.append(f"non-numeric {col}")
            continue
        lo, hi = SENSOR_RANGES[col]
        if not lo <= value <= hi:
            errors.append(f"{col}={value} outside [{lo}, {hi}]")
    return errors
