"""Kafka consumer group: validation -> features -> PostgreSQL + Redis -> offset commit.

At-least-once processing:
- auto commit is off; the offset of a message is committed only after its features are
  written to the offline store (PostgreSQL) and the online store (Redis);
- invalid messages (quality checks of lesson 71) go to the dead letter queue, then are committed;
- on a storage error the offset is not committed: the consumer seeks back and retries with
  exponential backoff; writes are idempotent (upsert by entity_id + cycle), so redelivery is safe;
- optional real-time scoring: risk above the model threshold is published to the alerts topic.

Run several instances with the same group id to share the 3 partitions:
  python -m streaming.consumer --idle-timeout 30
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from src.data.quality import validate_reading
from src.utils.config import settings

logger = logging.getLogger("consumer")

STATS_KEY = "pdm:stream:stats"


class FeatureSink:
    """Writes one reading to both feature stores; idempotent for redelivered messages."""

    def __init__(self, online, offline):
        self.online = online
        self.offline = offline

    def write(self, message: dict[str, Any]) -> tuple[dict[str, float], bool]:
        entity_id, cycle = message["entity_id"], int(message["cycle"])
        vector = self.online.push_reading(entity_id, message)
        duplicate = vector is None
        if duplicate:
            record = self.online.get_record(entity_id)
            if int(record.get("event_cycle", -1)) != cycle:
                return {}, True
            vector = self.online.get_features(entity_id)
        self.offline.upsert_features(entity_id, cycle, vector, source="stream")
        return vector, duplicate


class Scorer:
    def __init__(self, artifact: dict[str, Any]):
        self.model = artifact["model"]
        self.columns = artifact["feature_columns"]
        self.threshold = float(artifact["threshold"])
        self.version = f"{artifact['model_name']}:{artifact['model_version']}"

    def __call__(self, vector: dict[str, float]) -> float:
        row = pd.DataFrame([[vector[c] for c in self.columns]], columns=self.columns)
        return float(self.model.predict_proba(row)[0, 1])


class StreamProcessor:
    def __init__(self, consumer, producer, sink: FeatureSink, scorer: Scorer | None = None, stats_client=None, max_attempts: int = 3):
        self.consumer = consumer
        self.producer = producer
        self.sink = sink
        self.scorer = scorer
        self.stats_client = stats_client
        self.max_attempts = max_attempts
        self.stats = {"processed": 0, "dlq": 0, "duplicates": 0, "alerts": 0, "retries": 0}

    def _count(self, field: str) -> None:
        self.stats[field] += 1
        if self.stats_client is not None:
            try:
                self.stats_client.hincrby(STATS_KEY, field, 1)
            except Exception:  # noqa: BLE001 - stats must not break processing
                pass

    def _send(self, topic: str, key: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.producer.produce(topic, key=key.encode("utf-8"), value=json.dumps(payload).encode("utf-8"), headers=headers or {})
        self.producer.flush(10)

    def to_dlq(self, msg, raw: bytes, errors: list[str]) -> None:
        payload = {
            "errors": errors,
            "source_topic": msg.topic(),
            "source_partition": msg.partition(),
            "source_offset": msg.offset(),
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "payload": raw.decode("utf-8", errors="replace"),
        }
        key = (msg.key() or b"unknown").decode("utf-8")
        self._send(settings.kafka_dlq_topic, key, payload, {"error": errors[0][:200]})
        self._count("dlq")

    def handle(self, msg) -> bool:
        """Process one message. Returns True when the offset may be committed."""
        raw = msg.value() or b""
        try:
            message = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.to_dlq(msg, raw, [f"invalid json: {exc}"])
            return True
        errors = validate_reading(message) + ([] if message.get("entity_id") else ["missing entity_id"])
        if errors:
            self.to_dlq(msg, raw, errors)
            return True

        for attempt in range(1, self.max_attempts + 1):
            try:
                vector, duplicate = self.sink.write(message)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == self.max_attempts:
                    logger.error("Storage write failed for %s after %s attempts: %s", message["entity_id"], attempt, exc)
                    return False
                self._count("retries")
                time.sleep(min(5.0, 0.5 * 2 ** (attempt - 1)))

        if duplicate:
            self._count("duplicates")
        elif vector and self.scorer is not None:
            risk = self.scorer(vector)
            if risk >= self.scorer.threshold:
                alert = {
                    "entity_id": message["entity_id"],
                    "cycle": int(message["cycle"]),
                    "failure_probability": round(risk, 4),
                    "threshold": self.scorer.threshold,
                    "model": self.scorer.version,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._send(settings.kafka_alerts_topic, message["entity_id"], alert)
                self._count("alerts")
        self._count("processed")
        return True

    def run(self, max_messages: int | None = None, idle_timeout: float | None = 30.0, on_commit: Callable | None = None) -> dict[str, int]:
        from confluent_kafka import KafkaException, TopicPartition

        handled = 0
        idle_since = time.monotonic()
        while max_messages is None or handled < max_messages:
            msg = self.consumer.poll(1.0)
            if msg is None:
                if idle_timeout is not None and time.monotonic() - idle_since > idle_timeout:
                    logger.info("No messages for %.0fs, stopping", idle_timeout)
                    break
                continue
            if msg.error():
                raise KafkaException(msg.error())
            idle_since = time.monotonic()
            if self.handle(msg):
                self.consumer.commit(message=msg, asynchronous=False)
                handled += 1
                if on_commit:
                    on_commit(msg)
            else:
                # not committed: rewind so that the message is redelivered after a pause
                self.consumer.seek(TopicPartition(msg.topic(), msg.partition(), msg.offset()))
                time.sleep(5)
        logger.info("Consumer stats: %s", self.stats)
        return self.stats


def build_consumer(group_id: str | None = None):
    from confluent_kafka import Consumer

    def on_assign(consumer, partitions):
        logger.info("Assigned partitions: %s", [p.partition for p in partitions])

    def on_revoke(consumer, partitions):
        logger.info("Revoked partitions: %s", [p.partition for p in partitions])

    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": group_id or settings.kafka_group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "partition.assignment.strategy": "cooperative-sticky",
            "max.poll.interval.ms": 300000,
        }
    )
    consumer.subscribe([settings.kafka_topic], on_assign=on_assign, on_revoke=on_revoke)
    return consumer


def run_consumer(max_messages: int | None = None, idle_timeout: float | None = 30.0, score: bool = True, group_id: str | None = None) -> dict[str, int]:
    from confluent_kafka import Producer

    from src.feature_store.offline import OfflineFeatureStore
    from src.feature_store.online import OnlineFeatureStore
    from streaming.topics import ensure_topics

    ensure_topics()
    online = OnlineFeatureStore()
    scorer = None
    if score:
        try:
            from src.models.loader import load_model

            scorer = Scorer(load_model())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model not available, scoring disabled: %s", exc)
    processor = StreamProcessor(
        consumer=build_consumer(group_id),
        producer=Producer({"bootstrap.servers": settings.kafka_bootstrap_servers, "acks": "all", "enable.idempotence": True}),
        sink=FeatureSink(online, OfflineFeatureStore()),
        scorer=scorer,
        stats_client=online.client,
    )
    try:
        return processor.run(max_messages=max_messages, idle_timeout=idle_timeout)
    finally:
        processor.consumer.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="PdM Kafka consumer (feature materialization)")
    parser.add_argument("--max-messages", type=int, default=None)
    parser.add_argument("--idle-timeout", type=float, default=30.0, help="stop after N seconds without messages (0 = run forever)")
    parser.add_argument("--no-score", action="store_true")
    args = parser.parse_args()
    run_consumer(max_messages=args.max_messages, idle_timeout=args.idle_timeout or None, score=not args.no_score)


if __name__ == "__main__":
    main()
