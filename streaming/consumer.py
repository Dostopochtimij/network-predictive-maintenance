"""Kafka consumer group: write to online store, commit offset only after success."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

from src.feature_store.online import OnlineFeatureStore
from src.utils.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("consumer")

FEATURE_KEYS = [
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


def _extract_features(payload: dict[str, Any]) -> dict[str, float]:
    out = {}
    for k in FEATURE_KEYS:
        if k in payload and payload[k] is not None:
            out[k] = float(payload[k])
    # also store useful extras if present
    for k, v in payload.items():
        if k.startswith("sensor_") and isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def run_consumer(max_messages: int | None = None) -> int:
    from confluent_kafka import Consumer, KafkaException

    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": settings.kafka_group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,  # manual commit after store write
        }
    )
    consumer.subscribe([settings.kafka_topic])
    online = OnlineFeatureStore()
    processed = 0
    logger.info("Consumer started group=%s topic=%s", settings.kafka_group_id, settings.kafka_topic)

    try:
        while max_messages is None or processed < max_messages:
            msg = consumer.poll(1.0)
            if msg is None:
                if max_messages is not None and processed > 0:
                    # test/batch mode: stop after draining once target is met
                    break
                if max_messages is not None:
                    # no traffic yet — keep waiting a bit; caller can stop process
                    continue
                continue
            if msg.error():
                raise KafkaException(msg.error())
            try:
                payload = json.loads(msg.value().decode("utf-8"))
                entity_id = payload.get("entity_id") or f"FD001:{payload.get('unit_id')}"
                features = _extract_features(payload)
                if not features:
                    logger.warning("Empty features for %s — skip commit", entity_id)
                    continue
                online.set_features(entity_id, features)
                # commit only after successful write
                consumer.commit(asynchronous=False)
                processed += 1
                if processed % 50 == 0:
                    logger.info("Processed %s messages", processed)
            except Exception:
                logger.exception("Failed processing message; offset NOT committed")
                # do not commit — message will be retried
                continue
    finally:
        consumer.close()
    logger.info("Consumer finished, processed=%s", processed)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-messages", type=int, default=None)
    args = parser.parse_args()
    run_consumer(max_messages=args.max_messages)


if __name__ == "__main__":
    main()
