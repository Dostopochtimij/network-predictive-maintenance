"""Kafka producer: replays switch telemetry from the RAW layer in PostgreSQL as a live SNMP feed.

- source: raw.switch_telemetry of January 2026 (dataset OPS, the latest batch) exactly as the
  poller wrote it: duplicates, SNMP gaps and sensor glitches included; the fleet advances day
  by day like real-time telemetry;
- routing: key = entity_id (SW-0001), explicit partition = crc32(entity_id) % partitions
  (per-switch ordering);
- reliability: acks=all + idempotence, async send with delivery callbacks, application-level
  retries with exponential backoff, undeliverable messages saved to a local journal.

Run: python -m streaming.producer [--days 14] [--devices 5 17] [--inject-invalid 5] [--rate 200]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd
from sqlalchemy import text

from src.data.columns import METRICS, entity_id_for
from src.utils.config import PROJECT_ROOT, settings
from streaming.topics import ensure_topics, route_partition

logger = logging.getLogger("producer")

SCHEMA_VERSION = "2"
OPS_DATASET = "OPS"
SOURCE_TABLE = "raw.switch_telemetry"
FAILED_JOURNAL = PROJECT_ROOT / "data" / "processed" / "producer_failed.jsonl"


def load_readings_from_db(
    engine=None,
    dataset: str = OPS_DATASET,
    days: int | None = None,
    devices: Iterable[int] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Readings of the latest RAW batch of `dataset`; `days` keeps the first N days of the period."""
    from src.utils.db import get_engine

    engine = engine or get_engine()
    cols = ", ".join(f"r.{c}" for c in ["id", "device_id", "obs_date", "firmware", *METRICS])
    query = f"""
        SELECT {cols}
        FROM {SOURCE_TABLE} r
        WHERE r.dataset = :dataset
          AND r.batch_id = (SELECT MAX(batch_id) FROM {SOURCE_TABLE} WHERE dataset = :dataset)
          {"AND r.obs_date < (SELECT MIN(obs_date) FROM " + SOURCE_TABLE + " WHERE dataset = :dataset) + :days" if days else ""}
          {"AND r.device_id = ANY(:devices)" if devices else ""}
        ORDER BY r.obs_date, r.device_id, r.id
        {"LIMIT :limit" if limit else ""}
    """
    params: dict[str, Any] = {"dataset": dataset}
    if days:
        params["days"] = days
    if devices:
        params["devices"] = list(devices)
    if limit:
        params["limit"] = limit
    return pd.read_sql(text(query), engine, params=params)


def to_message(row: dict[str, Any]) -> dict[str, Any]:
    device_id = int(row["device_id"])
    obs_date = str(row["obs_date"])[:10]
    msg: dict[str, Any] = {m: float(row[m]) for m in METRICS if m in row and pd.notna(row[m])}
    entity_id = entity_id_for(device_id)
    msg.update(
        device_id=device_id,
        obs_date=obs_date,
        firmware=row.get("firmware"),
        entity_id=entity_id,
        event_id=f"{entity_id}:{obs_date}:{int(row.get('id', 0))}",
        produced_at=datetime.now(timezone.utc).isoformat(),
    )
    return msg


def corrupt(message: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Schema incidents for the DLQ demo: lost poller metric, broken date or a text value."""
    bad = dict(message)
    kind = rng.choice(["missing_poll", "bad_date", "text_value"])
    if kind == "missing_poll":
        bad.pop("poll_success_pct", None)
    elif kind == "bad_date":
        bad["obs_date"] = "31.01.2026"
    else:
        bad["cpu_avg_pct"] = "n/a"
    bad["event_id"] += f":corrupted:{kind}"
    return bad


class ReliableProducer:
    def __init__(self, bootstrap: str | None = None, topic: str | None = None, max_attempts: int = 3, producer=None):
        from confluent_kafka import Producer

        self.topic = topic or settings.kafka_topic
        self.max_attempts = max_attempts
        self.producer = producer or Producer(
            {
                "bootstrap.servers": bootstrap or settings.kafka_bootstrap_servers,
                "acks": "all",
                "enable.idempotence": True,
                "retries": 5,
                "retry.backoff.ms": 200,
                "delivery.timeout.ms": 30000,
                "linger.ms": 10,
                "compression.type": "lz4",
            }
        )
        self.delivered = 0
        self.failed: list[dict[str, Any]] = []
        self._retry: list[tuple[dict[str, Any], int]] = []

    def _callback(self, message: dict[str, Any], attempt: int):
        def on_delivery(err, msg):
            if err is None:
                self.delivered += 1
            elif attempt < self.max_attempts:
                logger.warning("Delivery failed (%s), attempt %s/%s: %s", err, attempt, self.max_attempts, message["event_id"])
                self._retry.append((message, attempt + 1))
            else:
                logger.error("Giving up on %s: %s", message["event_id"], err)
                self.failed.append(message)

        return on_delivery

    def send(self, message: dict[str, Any], attempt: int = 1) -> None:
        key = message["entity_id"]
        while True:
            try:
                self.producer.produce(
                    self.topic,
                    key=key.encode("utf-8"),
                    value=json.dumps(message).encode("utf-8"),
                    partition=route_partition(key),
                    headers={"schema_version": SCHEMA_VERSION, "source": SOURCE_TABLE},
                    on_delivery=self._callback(message, attempt),
                )
                break
            except BufferError:
                self.producer.poll(0.5)
        self.producer.poll(0)

    def flush(self, timeout: float = 30.0) -> None:
        self.producer.flush(timeout)
        while self._retry:
            pending, self._retry = self._retry, []
            for message, attempt in pending:
                time.sleep(min(5.0, 0.2 * 2 ** (attempt - 1)))
                self.send(message, attempt)
            self.producer.flush(timeout)
        if self.failed:
            FAILED_JOURNAL.parent.mkdir(parents=True, exist_ok=True)
            with FAILED_JOURNAL.open("a", encoding="utf-8") as fh:
                for message in self.failed:
                    fh.write(json.dumps(message) + "\n")


def publish(
    readings: pd.DataFrame,
    producer: ReliableProducer | None = None,
    inject_invalid: int = 0,
    rate: float | None = None,
    seed: int = 42,
) -> dict[str, int]:
    producer = producer or ReliableProducer()
    rng = random.Random(seed)
    rows = readings.to_dict(orient="records")
    corrupt_at = set(rng.sample(range(len(rows)), min(inject_invalid, len(rows))))
    for i, row in enumerate(rows):
        message = to_message(row)
        producer.send(corrupt(message, rng) if i in corrupt_at else message)
        if rate:
            time.sleep(1.0 / rate)
    producer.flush()
    stats = {"sent": len(rows), "delivered": producer.delivered, "failed": len(producer.failed), "injected_invalid": len(corrupt_at)}
    logger.info("Producer stats: %s", stats)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Replay RAW switch telemetry from PostgreSQL to Kafka")
    parser.add_argument("--dataset", default=OPS_DATASET)
    parser.add_argument("--days", type=int, default=0, help="first N days of the period (0 = the whole month)")
    parser.add_argument("--devices", type=int, nargs="*")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--inject-invalid", type=int, default=5, help="number of corrupted messages for the DLQ demo")
    parser.add_argument("--rate", type=float, default=None, help="messages per second (default: as fast as possible)")
    args = parser.parse_args()

    ensure_topics()
    readings = load_readings_from_db(dataset=args.dataset, days=args.days or None, devices=args.devices, limit=args.limit)
    publish(readings, inject_invalid=args.inject_invalid, rate=args.rate)


if __name__ == "__main__":
    main()
