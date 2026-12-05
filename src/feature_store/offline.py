"""Offline feature store backed by PostgreSQL."""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.utils.db import get_engine

logger = logging.getLogger(__name__)

KEY_FEATURES = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_12",
    "sensor_15",
    "sensor_17",
    "sensor_4_roll_mean_5",
    "sensor_11_roll_mean_5",
    "sensor_4_delta",
]


class OfflineFeatureStore:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def backfill(self, dataset: str = "FD001") -> int:
        with self.engine.begin() as conn:
            return int(conn.execute(text("SELECT feature_store.backfill_from_features(:ds)"), {"ds": dataset}).scalar())

    def write_features(self, df: pd.DataFrame, dataset: str = "FD001", feature_names: Iterable[str] | None = None) -> int:
        feature_names = list(feature_names or KEY_FEATURES)
        rows = []
        for _, row in df.iterrows():
            entity = f"{dataset}:{int(row['unit_id'])}"
            cycle = int(row["cycle"])
            for name in feature_names:
                if name not in row or pd.isna(row[name]):
                    continue
                rows.append(
                    {
                        "entity_id": entity,
                        "event_cycle": cycle,
                        "feature_name": name,
                        "feature_value": float(row[name]),
                    }
                )
        if not rows:
            return 0
        pdf = pd.DataFrame(rows)
        pdf.to_sql(
            "offline_features",
            self.engine,
            schema="feature_store",
            if_exists="append",
            index=False,
            method="multi",
            chunksize=2000,
        )
        logger.info("Wrote %s offline feature rows", len(pdf))
        return len(pdf)

    def get_entity_history(self, entity_id: str, feature_name: str | None = None) -> pd.DataFrame:
        if feature_name:
            q = text(
                """
                SELECT entity_id, event_cycle, feature_name, feature_value, feature_ts
                FROM feature_store.offline_features
                WHERE entity_id = :eid AND feature_name = :fname
                ORDER BY event_cycle
                """
            )
            params = {"eid": entity_id, "fname": feature_name}
        else:
            q = text(
                """
                SELECT entity_id, event_cycle, feature_name, feature_value, feature_ts
                FROM feature_store.offline_features
                WHERE entity_id = :eid
                ORDER BY event_cycle, feature_name
                """
            )
            params = {"eid": entity_id}
        return pd.read_sql(q, self.engine, params=params)

    def latest_vector(self, entity_id: str) -> dict[str, float]:
        q = text(
            """
            SELECT feature_name, feature_value
            FROM feature_store.v_latest_entity_features
            WHERE entity_id = :eid
            """
        )
        df = pd.read_sql(q, self.engine, params={"eid": entity_id})
        return {r["feature_name"]: float(r["feature_value"]) for _, r in df.iterrows()}
