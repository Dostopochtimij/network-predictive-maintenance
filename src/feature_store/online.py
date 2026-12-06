"""Online feature store backed by Redis.

Keys:
  pdm:features:{entity_id}  JSON with the full model feature vector + event_cycle
  pdm:history:{entity_id}   list of the last ROLL_WINDOW cleaned readings (for rolling features)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import redis
from sqlalchemy import text

from src.data.columns import BASE_SENSORS, FEATURE_COLUMNS, ROLL_WINDOW
from src.data.features import compute_features, load_reference_stats
from src.utils.config import settings

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 7 * 24 * 3600


class OnlineFeatureStore:
    def __init__(self, client: redis.Redis | None = None, reference: dict | None = None):
        self.client = client or redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self._reference = reference

    @property
    def reference(self) -> dict:
        if self._reference is None:
            self._reference = load_reference_stats()
        return self._reference

    @staticmethod
    def _key(entity_id: str) -> str:
        return f"pdm:features:{entity_id}"

    @staticmethod
    def _history_key(entity_id: str) -> str:
        return f"pdm:history:{entity_id}"

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except (redis.RedisError, OSError):
            return False

    def set_features(
        self, entity_id: str, features: dict[str, Any], event_cycle: int | None = None, ttl_seconds: int | None = DEFAULT_TTL_SECONDS
    ) -> None:
        payload: dict[str, Any] = {k: float(v) for k, v in features.items() if k in FEATURE_COLUMNS and v is not None}
        if event_cycle is not None:
            payload["event_cycle"] = int(event_cycle)
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.client.set(self._key(entity_id), json.dumps(payload), ex=ttl_seconds)

    def get_record(self, entity_id: str) -> dict[str, Any]:
        raw = self.client.get(self._key(entity_id))
        return json.loads(raw) if raw else {}

    def get_features(self, entity_id: str) -> dict[str, float]:
        record = self.get_record(entity_id)
        return {k: float(v) for k, v in record.items() if k in FEATURE_COLUMNS}

    def history(self, entity_id: str) -> list[dict[str, float]]:
        return [json.loads(item) for item in self.client.lrange(self._history_key(entity_id), 0, -1)]

    def push_reading(self, entity_id: str, reading: dict[str, Any]) -> dict[str, float] | None:
        """Append a cleaned reading, recompute the feature vector exactly as in the batch ETL.

        Returns None for a duplicate or out-of-order cycle (at-least-once delivery from Kafka).
        """
        cycle = int(reading["cycle"])
        history = self.history(entity_id)
        if history and cycle <= int(history[-1]["cycle"]):
            return None
        record = {"cycle": cycle, **{s: float(reading[s]) for s in BASE_SENSORS}}
        history.append(record)
        history = history[-ROLL_WINDOW:]

        frame = pd.DataFrame(history)
        frame.insert(0, "unit_id", 0)
        features = compute_features(frame, reference=self.reference).iloc[-1]
        vector = {c: float(features[c]) for c in FEATURE_COLUMNS}

        pipe = self.client.pipeline(transaction=True)
        pipe.rpush(self._history_key(entity_id), json.dumps(record))
        pipe.ltrim(self._history_key(entity_id), -ROLL_WINDOW, -1)
        pipe.expire(self._history_key(entity_id), DEFAULT_TTL_SECONDS)
        pipe.execute()
        self.set_features(entity_id, vector, event_cycle=cycle)
        return vector

    def materialize_from_offline(self, engine, entity_ids: list[str] | None = None) -> int:
        """Load the latest vector and the last ROLL_WINDOW readings of every entity from the offline store."""
        base_cols = ", ".join(BASE_SENSORS)
        feat_cols = ", ".join(FEATURE_COLUMNS)
        latest = pd.read_sql(text(f"SELECT entity_id, event_cycle, {feat_cols} FROM feature_store.v_latest_features"), engine)
        tail = pd.read_sql(
            text(
                f"""
                SELECT entity_id, event_cycle AS cycle, {base_cols}
                FROM (
                    SELECT *, ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY event_cycle DESC) AS rn
                    FROM feature_store.engine_features_offline
                ) t
                WHERE rn <= :window
                ORDER BY entity_id, event_cycle
                """
            ),
            engine,
            params={"window": ROLL_WINDOW},
        )
        if entity_ids is not None:
            latest = latest[latest["entity_id"].isin(entity_ids)]
        count = 0
        for _, row in latest.iterrows():
            eid = row["entity_id"]
            self.set_features(eid, row[FEATURE_COLUMNS].to_dict(), event_cycle=int(row["event_cycle"]))
            rows = tail[tail["entity_id"] == eid].drop(columns="entity_id")
            pipe = self.client.pipeline(transaction=True)
            pipe.delete(self._history_key(eid))
            for rec in rows.to_dict(orient="records"):
                pipe.rpush(self._history_key(eid), json.dumps({k: (int(v) if k == "cycle" else float(v)) for k, v in rec.items()}))
            pipe.expire(self._history_key(eid), DEFAULT_TTL_SECONDS)
            pipe.execute()
            count += 1
        logger.info("Materialized %s entities to Redis", count)
        return count
