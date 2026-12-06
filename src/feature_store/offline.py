"""Offline feature store backed by PostgreSQL (wide table keyed by entity and event cycle)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.columns import (
    BASE_SENSORS,
    FEATURE_COLUMNS,
    HEALTH_INDEX_COLUMNS,
    TARGET_COLUMN,
    feature_description,
)
from src.utils.db import get_engine

logger = logging.getLogger(__name__)

TABLE = "feature_store.engine_features_offline"


def entity_id_for(unit_id: int, dataset: str = "FD001") -> str:
    return f"{dataset}:{int(unit_id)}"


def feature_transformation(name: str) -> tuple[str, str]:
    """(source_layer, transformation) for the registry."""
    if name in BASE_SENSORS:
        return "cleaned", "raw sensor value after cleaning (dedup, ffill within unit, clip to physical range)"
    if name in HEALTH_INDEX_COLUMNS:
        return "enriched", "mean of direction * (x - healthy_mean) / healthy_std over subsystem sensors"
    if "_roll_" in name:
        return "features", "rolling window over previous cycles of the same unit (min_periods=1)"
    return "features", "diff with the previous cycle of the same unit"


class OfflineFeatureStore:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def register_features(self, version: int = 1) -> int:
        rows = []
        for name in FEATURE_COLUMNS:
            layer, transformation = feature_transformation(name)
            rows.append(
                {
                    "name": name,
                    "description": feature_description(name),
                    "layer": layer,
                    "transformation": transformation,
                    "version": version,
                }
            )
        stmt = text(
            """
            INSERT INTO feature_store.feature_registry
                (feature_name, description, source_layer, transformation, version)
            VALUES (:name, :description, :layer, :transformation, :version)
            ON CONFLICT (feature_name) DO UPDATE SET
                description = EXCLUDED.description,
                source_layer = EXCLUDED.source_layer,
                transformation = EXCLUDED.transformation,
                version = EXCLUDED.version
            """
        )
        with self.engine.begin() as conn:
            conn.execute(stmt, rows)
        return len(rows)

    def registry(self) -> pd.DataFrame:
        return pd.read_sql(text("SELECT * FROM feature_store.feature_registry ORDER BY feature_name"), self.engine)

    def backfill(self, dataset: str = "FD001", from_cycle: int = 1, to_cycle: int | None = None) -> int:
        with self.engine.begin() as conn:
            n = conn.execute(
                text("SELECT feature_store.backfill_offline(:ds, :c_from, :c_to)"),
                {"ds": dataset, "c_from": from_cycle, "c_to": to_cycle},
            ).scalar()
        logger.info("Offline backfill for %s: %s rows", dataset, n)
        return int(n or 0)

    def upsert_features(self, entity_id: str, event_cycle: int, features: dict[str, Any], source: str = "stream") -> None:
        """Write one feature vector (used by the Kafka consumer); idempotent on (entity_id, event_cycle)."""
        cols = [c for c in FEATURE_COLUMNS if c in features]
        insert_cols = ", ".join(["entity_id", "event_cycle", *cols, "source"])
        values = ", ".join([":entity_id", ":event_cycle", *[f":{c}" for c in cols], ":source"])
        updates = ", ".join([*[f"{c} = EXCLUDED.{c}" for c in cols], "source = EXCLUDED.source"])
        params = {c: (None if features[c] is None else float(features[c])) for c in cols}
        params.update({"entity_id": entity_id, "event_cycle": int(event_cycle), "source": source})
        stmt = text(
            f"INSERT INTO {TABLE} ({insert_cols}) VALUES ({values}) "
            f"ON CONFLICT (entity_id, event_cycle) DO UPDATE SET {updates}"
        )
        with self.engine.begin() as conn:
            conn.execute(stmt, params)

    def get_feature_history(self, entity_id: str, feature_name: str) -> pd.DataFrame:
        return pd.read_sql(
            text("SELECT * FROM feature_store.get_feature_history(:eid, :fname)"),
            self.engine,
            params={"eid": entity_id, "fname": feature_name},
        )

    def get_entity_history(self, entity_id: str) -> pd.DataFrame:
        return pd.read_sql(
            text(f"SELECT * FROM {TABLE} WHERE entity_id = :eid ORDER BY event_cycle"),
            self.engine,
            params={"eid": entity_id},
        )

    def latest_vectors(self) -> pd.DataFrame:
        cols = ", ".join(["entity_id", "event_cycle", *FEATURE_COLUMNS])
        return pd.read_sql(text(f"SELECT {cols} FROM feature_store.v_latest_features"), self.engine)

    def latest_vector(self, entity_id: str) -> dict[str, float]:
        cols = ", ".join(["event_cycle", *FEATURE_COLUMNS])
        df = pd.read_sql(
            text(f"SELECT {cols} FROM feature_store.v_latest_features WHERE entity_id = :eid"),
            self.engine,
            params={"eid": entity_id},
        )
        if df.empty:
            return {}
        return {k: float(v) for k, v in df.iloc[0].items() if pd.notna(v)}

    def get_training_dataset(self, dataset: str = "FD001") -> pd.DataFrame:
        """Point-in-time join of offline features with labels: label at cycle t uses features at cycle t only."""
        cols = ", ".join(f"fs.{c}" for c in FEATURE_COLUMNS)
        query = text(
            f"""
            SELECT e.unit_id, e.cycle, e.rul, e.{TARGET_COLUMN}, {cols}
            FROM enriched.engine_features e
            JOIN {TABLE} fs
              ON fs.entity_id = e.dataset || ':' || e.unit_id AND fs.event_cycle = e.cycle
            WHERE e.dataset = :ds
            ORDER BY e.unit_id, e.cycle
            """
        )
        return pd.read_sql(query, self.engine, params={"ds": dataset})
