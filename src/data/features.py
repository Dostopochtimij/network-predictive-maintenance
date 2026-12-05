"""Feature engineering for NASA C-MAPSS predictive maintenance."""

from __future__ import annotations

import pandas as pd

from src.data.columns import (
    DELTA_SENSORS,
    RAW_COLUMNS,
    ROLL_SENSORS,
    SENSOR_COLUMNS_USEFUL,
)
from src.utils.config import settings


def load_raw_txt(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    df = df.dropna(axis=1, how="all")
    return df


def add_rul_and_target(df: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    horizon = horizon or settings.failure_horizon
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = max_cycle - out["cycle"]
    out["will_fail_within_7"] = (out["rul"] <= horizon).astype(int)
    return out


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, constant-ish sensors, flag IQR outliers on useful sensors."""
    out = df.copy()
    out = out.drop_duplicates(subset=["unit_id", "cycle"])
    keep = ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + SENSOR_COLUMNS_USEFUL
    keep = [c for c in keep if c in out.columns]
    out = out[keep]

    # Fill rare NaNs with unit median
    for col in SENSOR_COLUMNS_USEFUL:
        if col in out.columns:
            out[col] = out.groupby("unit_id")[col].transform(lambda s: s.fillna(s.median()))

    out["is_outlier"] = False
    for col in ["sensor_2", "sensor_4", "sensor_11", "sensor_15"]:
        if col not in out.columns:
            continue
        q1 = out[col].quantile(0.25)
        q3 = out[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
        mask = (out[col] < lower) | (out[col] > upper)
        out.loc[mask, "is_outlier"] = True
        out.loc[mask, col] = out[col].clip(lower, upper)

    return out.reset_index(drop=True)


def engineer_features(df: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """Create RUL, label, rolling stats and deltas."""
    out = add_rul_and_target(df, horizon=horizon)
    out = out.sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    for col in ROLL_SENSORS:
        if col not in out.columns:
            continue
        grouped = out.groupby("unit_id")[col]
        out[f"{col}_roll_mean_5"] = grouped.transform(lambda s: s.rolling(5, min_periods=1).mean())
        if col in ("sensor_2", "sensor_4", "sensor_11"):
            out[f"{col}_roll_std_5"] = grouped.transform(lambda s: s.rolling(5, min_periods=1).std()).fillna(0.0)

    for col in DELTA_SENSORS:
        if col not in out.columns:
            continue
        out[f"{col}_delta"] = out.groupby("unit_id")[col].diff().fillna(0.0)

    return out


def train_test_unit_split(
    df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    units = sorted(df["unit_id"].unique())
    import random

    rng = random.Random(seed)
    shuffled = units[:]
    rng.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_ratio))
    test_units = set(shuffled[:n_test])
    train = df[~df["unit_id"].isin(test_units)].copy()
    test = df[df["unit_id"].isin(test_units)].copy()
    return train, test
