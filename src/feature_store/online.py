"""Online feature store backed by Redis."""

from __future__ import annotations

import json
import logging
from typing import Any

import redis

from src.feature_store.offline import OfflineFeatureStore
from src.utils.config import settings

logger = logging.getLogger(__name__)


class OnlineFeatureStore:
    def __init__(self, client: redis.Redis | None = None):
        self.client = client or redis.Redis.from_url(settings.redis_url, decode_responses=True)

    @staticmethod
    def _key(entity_id: str) -> str:
        return f"pdm:features:{entity_id}"

    def set_features(self, entity_id: str, features: dict[str, Any], ttl_seconds: int | None = 86400) -> None:
        payload = {k: float(v) for k, v in features.items() if v is not None}
        key = self._key(entity_id)
        self.client.set(key, json.dumps(payload))
        if ttl_seconds:
            self.client.expire(key, ttl_seconds)

    def get_features(self, entity_id: str) -> dict[str, float]:
        raw = self.client.get(self._key(entity_id))
        if not raw:
            return {}
        data = json.loads(raw)
        return {k: float(v) for k, v in data.items()}

    def materialize_from_offline(self, entity_ids: list[str] | None = None, offline: OfflineFeatureStore | None = None) -> int:
        offline = offline or OfflineFeatureStore()
        if entity_ids is None:
            import pandas as pd
            from sqlalchemy import text

            df = pd.read_sql(
                text("SELECT DISTINCT entity_id FROM feature_store.offline_features ORDER BY entity_id"),
                offline.engine,
            )
            entity_ids = df["entity_id"].tolist()

        count = 0
        for eid in entity_ids:
            vec = offline.latest_vector(eid)
            if vec:
                self.set_features(eid, vec)
                count += 1
        logger.info("Materialized %s entities to Redis", count)
        return count
