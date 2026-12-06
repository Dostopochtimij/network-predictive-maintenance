"""Offline feature store backed by PostgreSQL (wide table keyed by switch and event date)."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.columns import (
    ANOMALY_FEATURES,
    CURRENT_FEATURES,
    FEATURE_COLUMNS,
    HEALTH_INDEX_COLUMNS,
    LONG_FEATURES,
    ROLLING_FEATURES,
    STATIC_FEATURES,
    TARGET_COLUMN,
    WEB_FEATURES,
    entity_id_for,
    feature_description,
)
from src.utils.db import get_engine

logger = logging.getLogger(__name__)

TABLE = "feature_store.device_features_offline"

__all__ = ["OfflineFeatureStore", "entity_id_for", "feature_transformation"]


def feature_transformation(name: str) -> tuple[str, str, str]:
    """(feature_group, source_layer, transformation) for the registry."""
    if name in CURRENT_FEATURES:
        if name == "uptime_days_log":
            return "current", "features", "log1p(uptime_h / 24)"
        return "current", "cleaned", "daily value after cleaning (dedup, range check, ffill within device, model median)"
    if name in ROLLING_FEATURES:
        return "rolling_7d", "features", "window over the last 7 readings of the device (sum/max/mean/trend, min_periods=1)"
    if name in LONG_FEATURES:
        return "long_window", "features", "window over the last 30 readings of the device (drop from the maximum, trend)"
    if name in STATIC_FEATURES:
        return "device", "features", "static attribute of the device from the inventory (one-hot for placement)"
    if name in WEB_FEATURES:
        return "web_enrichment", "enriched", "joined from scraped vendor specifications or the Open-Meteo weather of the date"
    if name in HEALTH_INDEX_COLUMNS:
        return "health_index", "enriched", "mean of signed robust z-scores of the subsystem features vs the profile of the model"
    if name in ANOMALY_FEATURES:
        return "anomaly", "enriched", "count of features with robust z > 3 vs the profile of the model (and its 7-reading sum)"
    raise KeyError(name)


class OfflineFeatureStore:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def register_features(self, version: int = 1) -> int:
        rows = []
        for name in FEATURE_COLUMNS:
            group, layer, transformation = feature_transformation(name)
            rows.append(
                {"name": name, "group": group, "description": feature_description(name), "layer": layer, "transformation": transformation, "version": version}
            )
        upsert = text(
            """
            INSERT INTO feature_store.feature_registry
                (feature_name, feature_group, description, source_layer, transformation, version, is_active)
            VALUES (:name, :group, :description, :layer, :transformation, :version, TRUE)
            ON CONFLICT (feature_name) DO UPDATE SET
                feature_group = EXCLUDED.feature_group,
                description = EXCLUDED.description,
                source_layer = EXCLUDED.source_layer,
                transformation = EXCLUDED.transformation,
                version = EXCLUDED.version,
                is_active = TRUE
            """
        )
        with self.engine.begin() as conn:
            conn.execute(upsert, rows)
            conn.execute(
                text("UPDATE feature_store.feature_registry SET is_active = FALSE WHERE NOT (feature_name = ANY(:names))"),
                {"names": list(FEATURE_COLUMNS)},
            )
        return len(rows)

    def registry(self) -> pd.DataFrame:
        return pd.read_sql(text("SELECT * FROM feature_store.feature_registry ORDER BY feature_group, feature_name"), self.engine)

    def backfill(self, dataset: str | None = "HIST", from_date: date | None = None, to_date: date | None = None) -> int:
        with self.engine.begin() as conn:
            n = conn.execute(
                text("SELECT feature_store.backfill_offline(:ds, :d_from, :d_to)"),
                {"ds": dataset, "d_from": from_date, "d_to": to_date},
            ).scalar()
        logger.info("Offline backfill for %s [%s..%s]: %s rows", dataset or "all datasets", from_date, to_date, n)
        return int(n or 0)

    def upsert_features(self, entity_id: str, event_date: date | str, features: dict[str, Any], source: str = "stream") -> None:
        """Write one feature vector (used by the Kafka consumer); idempotent on (entity_id, event_date)."""
        cols = [c for c in FEATURE_COLUMNS if c in features]
        insert_cols = ", ".join(["entity_id", "event_date", *cols, "source"])
        values = ", ".join([":entity_id", ":event_date", *[f":{c}" for c in cols], ":source"])
        updates = ", ".join([*[f"{c} = EXCLUDED.{c}" for c in cols], "source = EXCLUDED.source"])
        params = {c: (None if features[c] is None else float(features[c])) for c in cols}
        params.update({"entity_id": entity_id, "event_date": date.fromisoformat(str(event_date)), "source": source})
        stmt = text(f"INSERT INTO {TABLE} ({insert_cols}) VALUES ({values}) ON CONFLICT (entity_id, event_date) DO UPDATE SET {updates}")
        with self.engine.begin() as conn:
            conn.execute(stmt, params)

    def get_feature_history(self, entity_id: str, feature_name: str, from_date: date | None = None) -> pd.DataFrame:
        return pd.read_sql(
            text("SELECT * FROM feature_store.get_feature_history(:eid, :fname, :d_from)"),
            self.engine,
            params={"eid": entity_id, "fname": feature_name, "d_from": from_date},
        )

    def get_entity_history(self, entity_id: str) -> pd.DataFrame:
        return pd.read_sql(text(f"SELECT * FROM {TABLE} WHERE entity_id = :eid ORDER BY event_date"), self.engine, params={"eid": entity_id})

    def latest_vectors(self) -> pd.DataFrame:
        cols = ", ".join(["entity_id", "event_date", *FEATURE_COLUMNS])
        return pd.read_sql(text(f"SELECT {cols} FROM feature_store.v_latest_features"), self.engine)

    def latest_vector(self, entity_id: str) -> dict[str, Any]:
        cols = ", ".join(["event_date", *FEATURE_COLUMNS])
        df = pd.read_sql(text(f"SELECT {cols} FROM feature_store.v_latest_features WHERE entity_id = :eid"), self.engine, params={"eid": entity_id})
        if df.empty:
            return {}
        row = df.iloc[0]
        return {"event_date": str(row["event_date"]), **{c: float(row[c]) for c in FEATURE_COLUMNS if pd.notna(row[c])}}

    def get_training_dataset(self, dataset: str = "HIST") -> pd.DataFrame:
        """Point-in-time join of offline features with labels: the label of day t uses features of day t only."""
        cols = ", ".join(f"fs.{c}" for c in FEATURE_COLUMNS)
        query = text(
            f"""
            SELECT e.device_id, e.obs_date, e.days_to_failure, e.{TARGET_COLUMN}, {cols}
            FROM enriched.device_daily e
            JOIN {TABLE} fs ON fs.entity_id = e.entity_id AND fs.event_date = e.obs_date
            WHERE e.dataset = :ds AND e.label_status = 'known'
            ORDER BY e.device_id, e.obs_date
            """
        )
        return pd.read_sql(query, self.engine, params={"ds": dataset})
