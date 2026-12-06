"""Cleaning and feature engineering for NASA C-MAPSS predictive maintenance.

The same `compute_features` function is used by the batch ETL and by the online path
(Kafka consumer / API), so training and serving features are computed identically.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.columns import (
    BASE_SENSORS,
    DELTA_SENSORS,
    RAW_COLUMNS,
    ROLL_SENSORS,
    ROLL_STD_SENSORS,
    ROLL_WINDOW,
    SENSOR_COLUMNS_USEFUL,
    SENSOR_DICTIONARY,
    SUBSYSTEMS,
    TARGET_COLUMN,
)
from src.data.quality import SENSOR_RANGES
from src.utils.config import settings

HEALTHY_CYCLES = 10
REFERENCE_STATS_PATH = "models/reference_stats.json"


def load_raw_txt(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    return df.dropna(axis=1, how="all")


@dataclass
class CleaningLog:
    """Journal of cleaning steps (rows before/after and affected), stored in cleaned.cleaning_log."""

    steps: list[dict] = field(default_factory=list)

    def add(self, step: str, rule: str, before: int, after: int, affected: int) -> None:
        self.steps.append(
            {"step_no": len(self.steps) + 1, "step": step, "rule": rule, "rows_before": before, "rows_after": after, "rows_affected": affected}
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


def clean_dataframe(df: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    """Cleaning steps: deduplication, validation, missing values, standardization, outliers (flag + clip)."""
    log = log if log is not None else CleaningLog()
    out = df.copy()

    n = len(out)
    out = out.drop_duplicates(subset=["unit_id", "cycle"], keep="last")
    log.add("deduplication", "unique (unit_id, cycle), keep last", n, len(out), n - len(out))

    n = len(out)
    sensor_cols = [c for c in out.columns if c.startswith("sensor_")]
    valid = (out["cycle"] > 0) & (out["unit_id"] > 0) & (out[sensor_cols].fillna(1) > 0).all(axis=1)
    out = out[valid]
    log.add("validation", "cycle > 0, unit_id > 0, physical sensors > 0", n, len(out), n - len(out))

    n_missing = int(out[sensor_cols].isna().sum().sum())
    out = out.sort_values(["unit_id", "cycle"])
    out[sensor_cols] = out.groupby("unit_id")[sensor_cols].transform(lambda s: s.ffill().bfill())
    log.add("missing_values", "forward/backward fill within unit", len(out), len(out), n_missing)

    keep = ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + SENSOR_COLUMNS_USEFUL
    dropped = [c for c in out.columns if c not in keep]
    out = out[[c for c in keep if c in out.columns]]
    log.add("standardization", f"drop constant sensors: {', '.join(sorted(dropped))}", len(out), len(out), len(dropped))

    # IQR outliers in run-to-failure data are mostly the degradation tail (positive share
    # 21-87% vs 3.9% overall), so they are only flagged; values outside physical ranges are clipped.
    out["is_outlier"] = False
    clipped = 0
    for col in [c for c in SENSOR_COLUMNS_USEFUL if c in out.columns]:
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        out.loc[(out[col] < q1 - 1.5 * iqr) | (out[col] > q3 + 1.5 * iqr), "is_outlier"] = True
        lo, hi = SENSOR_RANGES[col]
        clipped += int(((out[col] < lo) | (out[col] > hi)).sum())
        out[col] = out[col].clip(lo, hi)
    log.add("outliers_flag", "flag rows with any sensor outside 1.5*IQR (kept as degradation signal)", len(out), len(out), int(out["is_outlier"].sum()))
    log.add("outliers_clip", "clip values outside physical sensor ranges", len(out), len(out), clipped)
    return out.reset_index(drop=True)


def compute_reference_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Healthy fleet reference: mean/std of each sensor over the first HEALTHY_CYCLES of every unit."""
    healthy = df[df["cycle"] <= HEALTHY_CYCLES]
    stats = {}
    for col in BASE_SENSORS:
        std = float(healthy[col].std())
        stats[col] = {"mean": float(healthy[col].mean()), "std": std if std > 0 else 1.0}
    return stats


def save_reference_stats(stats: dict[str, dict[str, float]], path: str = REFERENCE_STATS_PATH) -> None:
    target = settings.resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def load_reference_stats(path: str = REFERENCE_STATS_PATH) -> dict[str, dict[str, float]]:
    return json.loads(settings.resolve_path(path).read_text(encoding="utf-8"))


def add_health_indices(df: pd.DataFrame, reference: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    for sub in SUBSYSTEMS:
        members = [s for s in BASE_SENSORS if SENSOR_DICTIONARY[s]["subsystem"] == sub]
        z = [
            SENSOR_DICTIONARY[s]["direction"] * (out[s] - reference[s]["mean"]) / reference[s]["std"]
            for s in members
        ]
        out[f"{sub}_health_index"] = np.mean(z, axis=0)
    return out


def compute_features(df: pd.DataFrame, reference: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    """Rolling statistics, deltas and subsystem health indices. Uses only past/current cycles."""
    out = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    grouped = out.groupby("unit_id")
    for col in ROLL_SENSORS:
        out[f"{col}_roll_mean_{ROLL_WINDOW}"] = grouped[col].transform(lambda s: s.rolling(ROLL_WINDOW, min_periods=1).mean())
    for col in ROLL_STD_SENSORS:
        out[f"{col}_roll_std_{ROLL_WINDOW}"] = grouped[col].transform(lambda s: s.rolling(ROLL_WINDOW, min_periods=1).std()).fillna(0.0)
    for col in DELTA_SENSORS:
        out[f"{col}_delta"] = grouped[col].diff().fillna(0.0)
    if reference is not None:
        out = add_health_indices(out, reference)
    return out


def add_rul_and_target(df: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    horizon = horizon or settings.failure_horizon
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = max_cycle - out["cycle"]
    out[TARGET_COLUMN] = (out["rul"] <= horizon).astype(int)
    return out


def load_rul_truth(path) -> pd.DataFrame:
    truth = pd.read_csv(path, sep=r"\s+", header=None, names=["true_rul"])
    truth.insert(0, "unit_id", range(1, len(truth) + 1))
    return truth


def label_operating_fleet(df: pd.DataFrame, truth: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """Labels for truncated trajectories: RUL(cycle) = true RUL at the last cycle + (last cycle - cycle)."""
    horizon = horizon or settings.failure_horizon
    out = df.merge(truth, on="unit_id", how="left")
    last = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = out["true_rul"] + (last - out["cycle"])
    out[TARGET_COLUMN] = (out["rul"] <= horizon).astype(int)
    return out.drop(columns="true_rul")


def engineer_features(
    df: pd.DataFrame, horizon: int | None = None, reference: dict[str, dict[str, float]] | None = None
) -> pd.DataFrame:
    """Batch path: features + RUL + label (the label needs the full run-to-failure trajectory)."""
    return add_rul_and_target(compute_features(df, reference=reference), horizon=horizon)


def train_test_unit_split(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by engine (unit_id) so that no trajectory leaks between train and test."""
    units = sorted(df["unit_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(units)
    n_test = max(1, int(len(units) * test_ratio))
    test_units = set(units[:n_test])
    return df[~df["unit_id"].isin(test_units)].copy(), df[df["unit_id"].isin(test_units)].copy()
