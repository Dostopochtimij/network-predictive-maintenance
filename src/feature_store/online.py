"""Online feature store backed by Redis.

Keys:
  pdm:features:{entity_id}  JSON with the model feature vector + event_date
  pdm:history:{entity_id}   list of the last HISTORY_WINDOW cleaned readings (for window features)
  pdm:device:{entity_id}    JSON with static attributes of the switch (inventory + vendor specs)
  pdm:weather               hash date -> JSON with the weather of the region (web enrichment)
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import redis
from sqlalchemy import text

from src.data.columns import ENTITY_PREFIX, FEATURE_COLUMNS, HISTORY_WINDOW, METRICS, entity_id_for
from src.data.features import latest_device_features, load_reference_stats, weather_features
from src.utils.config import settings

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 45 * 24 * 3600
WEATHER_KEY = "pdm:weather"
WEATHER_FIELDS = ["temp_max_c", "thunderstorm"]
WEATHER_FEATURES = ["outdoor_temp_max_c", "thunder_3d", "thunder_days_30d"]


def _jsonable(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return str(value)[:10]
    if hasattr(value, "item"):
        return value.item()
    return value


class UnknownDeviceError(KeyError):
    pass


class OnlineFeatureStore:
    def __init__(self, client: redis.Redis | None = None, reference: dict | None = None):
        self.client = client or redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self._reference = reference
        self._weather: pd.DataFrame | None = None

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

    @staticmethod
    def _device_key(entity_id: str) -> str:
        return f"pdm:device:{entity_id}"

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except (redis.RedisError, OSError):
            return False

    # ------------------------------------------------------------------ features

    def set_features(self, entity_id: str, features: dict[str, Any], event_date: date | str | None = None, ttl_seconds: int | None = DEFAULT_TTL_SECONDS) -> None:
        payload: dict[str, Any] = {k: float(v) for k, v in features.items() if k in FEATURE_COLUMNS and v is not None}
        if event_date is not None:
            payload["event_date"] = str(event_date)[:10]
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.client.set(self._key(entity_id), json.dumps(payload), ex=ttl_seconds)

    def get_record(self, entity_id: str) -> dict[str, Any]:
        raw = self.client.get(self._key(entity_id))
        return json.loads(raw) if raw else {}

    def get_features(self, entity_id: str) -> dict[str, float]:
        record = self.get_record(entity_id)
        return {k: float(v) for k, v in record.items() if k in FEATURE_COLUMNS}

    def all_records(self) -> dict[str, dict[str, Any]]:
        """Current records of the whole fleet (entity_id -> record)."""
        keys = sorted(self.client.scan_iter(match="pdm:features:*", count=1000))
        if not keys:
            return {}
        return {k.split(":", 2)[2]: json.loads(v) for k, v in zip(keys, self.client.mget(keys)) if v}

    # ------------------------------------------------------------------ device, weather, history

    def set_device(self, entity_id: str, attributes: dict[str, Any]) -> None:
        self.client.set(self._device_key(entity_id), json.dumps({k: _jsonable(v) for k, v in attributes.items()}), ex=DEFAULT_TTL_SECONDS)

    def device(self, entity_id: str) -> dict[str, Any]:
        raw = self.client.get(self._device_key(entity_id))
        if not raw:
            raise UnknownDeviceError(entity_id)
        return json.loads(raw)

    def set_weather(self, weather: pd.DataFrame) -> int:
        mapping = {str(r["date"])[:10]: json.dumps({f: _jsonable(r[f]) for f in WEATHER_FIELDS}) for r in weather.to_dict(orient="records")}
        if mapping:
            self.client.hset(WEATHER_KEY, mapping=mapping)
        self._weather = None
        return len(mapping)

    def weather(self) -> dict[date, tuple[float, float, float]]:
        """Weather features by date (computed once from the cached daily weather)."""
        if self._weather is None:
            rows = [{"date": date.fromisoformat(d), **json.loads(v)} for d, v in self.client.hgetall(WEATHER_KEY).items()]
            self._weather = {}
            if rows:
                wf = weather_features(pd.DataFrame(rows, columns=["date", *WEATHER_FIELDS]))
                self._weather = {r[0]: (r[1], r[2], r[3]) for r in wf[["obs_date", *WEATHER_FEATURES]].itertuples(index=False)}
        return self._weather

    def history(self, entity_id: str) -> list[dict[str, Any]]:
        return [json.loads(item) for item in self.client.lrange(self._history_key(entity_id), 0, -1)]

    def push_reading(self, entity_id: str, reading: dict[str, Any]) -> dict[str, float] | None:
        """Append a reading, recompute the feature vector exactly as in the batch ETL.

        Returns None for a duplicate or out-of-order date (at-least-once delivery from Kafka).
        Raises UnknownDeviceError for a switch that is not in the inventory.
        """
        obs_date = str(reading["obs_date"])[:10]
        history = self.history(entity_id)
        if history and obs_date <= history[-1]["obs_date"]:
            return None
        attrs = self.device(entity_id)
        record = {"obs_date": obs_date, **{m: reading.get(m) for m in METRICS}}
        vector, cleaned = latest_device_features(history[-(HISTORY_WINDOW - 1):] + [record], attrs, self.weather(), self.reference)
        vector = {c: vector[c] for c in FEATURE_COLUMNS}

        stored = {"obs_date": obs_date, **cleaned}
        pipe = self.client.pipeline(transaction=True)
        pipe.rpush(self._history_key(entity_id), json.dumps(stored))
        pipe.ltrim(self._history_key(entity_id), -HISTORY_WINDOW, -1)
        pipe.expire(self._history_key(entity_id), DEFAULT_TTL_SECONDS)
        pipe.execute()
        self.set_features(entity_id, vector, event_date=obs_date)
        return vector

    # ------------------------------------------------------------------ materialization

    def materialize_from_offline(self, engine, entity_ids: list[str] | None = None) -> int:
        """Latest vectors (offline store), the last HISTORY_WINDOW cleaned readings, device
        attributes of the whole inventory and the weather -> Redis."""
        feat_cols = ", ".join(FEATURE_COLUMNS)
        latest = pd.read_sql(text(f"SELECT entity_id, event_date, {feat_cols} FROM feature_store.v_latest_features"), engine)
        devices = pd.read_sql(
            text(
                """
                SELECT i.device_id, i.model, i.site_type, i.install_date, i.uplink_fiber, i.ring_member, i.has_ups,
                       i.grounding_ok, i.outdoor_links, s.fanless, s.spec_temp_max_c
                FROM cleaned.device_inventory i
                JOIN enriched.model_specs s USING (model)
                WHERE i.decommission_date IS NULL OR i.decommission_date > :since
                """
            ),
            engine,
            params={"since": latest["event_date"].max() if not latest.empty else date(1970, 1, 1)},
        )
        devices["entity_id"] = devices["device_id"].map(entity_id_for)
        last_dates = dict(zip(latest["entity_id"], latest["event_date"]))
        tail = pd.read_sql(
            text(
                f"""
                SELECT device_id, obs_date, {", ".join(METRICS)}
                FROM (
                    SELECT t.*, ROW_NUMBER() OVER (PARTITION BY t.device_id ORDER BY t.obs_date DESC) AS rn
                    FROM cleaned.switch_telemetry t
                    LEFT JOIN feature_store.v_latest_features l
                           ON l.entity_id = :prefix || lpad(t.device_id::text, 4, '0')
                    WHERE l.event_date IS NULL OR t.obs_date <= l.event_date
                ) x
                WHERE rn <= :window
                ORDER BY device_id, obs_date
                """
            ),
            engine,
            params={"window": HISTORY_WINDOW, "prefix": ENTITY_PREFIX},
        )
        weather = pd.read_sql(text("SELECT date, temp_max_c, thunderstorm FROM enriched.weather_daily ORDER BY date"), engine)
        self.set_weather(weather)
        if entity_ids is not None:
            devices = devices[devices["entity_id"].isin(entity_ids)]
        latest = latest.set_index("entity_id")
        count = vectors = 0
        for attrs in devices.to_dict(orient="records"):
            eid = attrs.pop("entity_id")
            self.set_device(eid, attrs)
            pipe = self.client.pipeline(transaction=True)
            pipe.delete(self._history_key(eid))
            rows = tail[tail["device_id"] == attrs["device_id"]]
            if eid in last_dates:
                rows = rows[rows["obs_date"] <= last_dates[eid]]
            for rec in rows.drop(columns="device_id").to_dict(orient="records"):
                pipe.rpush(self._history_key(eid), json.dumps({k: _jsonable(v) for k, v in rec.items()}))
            pipe.expire(self._history_key(eid), DEFAULT_TTL_SECONDS)
            pipe.execute()
            if eid in latest.index:
                row = latest.loc[eid]
                self.set_features(eid, row[FEATURE_COLUMNS].to_dict(), event_date=row["event_date"])
                vectors += 1
            count += 1
        logger.info("Materialized %s devices to Redis (%s with a feature vector)", count, vectors)
        return count
