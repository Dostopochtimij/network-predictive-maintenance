"""Kafka producer: replays sensor readings from the RAW layer in PostgreSQL as a live telemetry feed.

- source: raw.sensor_readings of the operating fleet (test_FD001, engines still in service),
  ordered by cycle (the whole fleet advances cycle by cycle, like real-time telemetry);
- routing: key = entity_id, explicit partition = crc32(entity_id) % partitions (per-engine ordering);
- reliability: acks=all + idempotence, async send with delivery callbacks, application-level
  retries with exponential backoff, undeliverable messages saved to a local journal.

Run: python -m streaming.producer [--tail 20] [--units 1 2 3] [--inject-invalid 5] [--rate 200]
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

from src.data.columns import RAW_COLUMNS
from src.utils.config import PROJECT_ROOT, settings
from streaming.topics import ensure_topics, route_partition

logger = logging.getLogger("producer")

SCHEMA_VERSION = "1"
OPS_DATASET = "FD001_OPS"
FAILED_JOURNAL = PROJECT_ROOT / "data" / "processed" / "producer_failed.jsonl"


def load_readings_from_db(
    engine=None,
    dataset: str = OPS_DATASET,
    limit: int | None = None,
    units: Iterable[int] | None = None,
    tail: int | None = None,
) -> pd.DataFrame:
    """Readings of the latest RAW batch of `dataset`; `tail` keeps the last N cycles of every engine."""
    from src.utils.db import get_engine

    engine = engine or get_engine()
    cols = ", ".join(f"r.{c}" for c in RAW_COLUMNS)
    query = f"""
        WITH src AS (
            SELECT r.dataset, {cols}, MAX(r.cycle) OVER (PARTITION BY r.unit_id) AS last_cycle
            FROM raw.sensor_readings r
            WHERE r.dataset = :dataset
              AND r.batch_id = (SELECT MAX(batch_id) FROM raw.sensor_readings WHERE dataset = :dataset)
              {"AND r.unit_id = ANY(:units)" if units else ""}
        )
        SELECT * FROM src
        {"WHERE cycle > last_cycle - :tail" if tail else ""}
        ORDER BY cycle, unit_id
        {"LIMIT :limit" if limit else ""}
    """
    params: dict[str, Any] = {"dataset": dataset}
    if units:
        params["units"] = list(units)
    if tail:
        params["tail"] = tail
    if limit:
        params["limit"] = limit
    return pd.read_sql(text(query), engine, params=params).drop(columns="last_cycle")


def to_message(row: dict[str, Any]) -> dict[str, Any]:
    dataset = row.get("dataset", "FD001")
    entity_id = f"{dataset}:{int(row['unit_id'])}"
    msg = {k: (int(v) if k in ("unit_id", "cycle") else float(v)) for k, v in row.items() if k in RAW_COLUMNS and pd.notna(v)}
    msg.update(
        entity_id=entity_id,
        dataset=dataset,
        event_id=f"{entity_id}:{int(row['cycle'])}",
        produced_at=datetime.now(timezone.utc).isoformat(),
    )
    return msg


def corrupt(message: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Data quality incidents for the DLQ demo: sensor dropout or physically impossible value."""
    bad = dict(message)
    if rng.random() < 0.5:
        bad.pop("sensor_11", None)
    else:
        bad["sensor_2"] = -999.0
    bad["event_id"] += ":corrupted"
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
                    headers={"schema_version": SCHEMA_VERSION, "source": "raw.sensor_readings"},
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
    parser = argparse.ArgumentParser(description="Replay RAW sensor readings from PostgreSQL to Kafka")
    parser.add_argument("--dataset", default=OPS_DATASET)
    parser.add_argument("--tail", type=int, default=20, help="last N cycles of every engine (0 = full history)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--units", type=int, nargs="*")
    parser.add_argument("--inject-invalid", type=int, default=5, help="number of corrupted messages for the DLQ demo")
    parser.add_argument("--rate", type=float, default=None, help="messages per second (default: as fast as possible)")
    args = parser.parse_args()

    ensure_topics()
    readings = load_readings_from_db(dataset=args.dataset, limit=args.limit, units=args.units, tail=args.tail or None)
    publish(readings, inject_invalid=args.inject_invalid, rate=args.rate)


if __name__ == "__main__":
    main()
