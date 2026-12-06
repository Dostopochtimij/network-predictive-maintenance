"""Kafka topics and partition routing."""

from __future__ import annotations

import logging
import zlib

from src.utils.config import settings

logger = logging.getLogger(__name__)

TOPICS = {
    settings.kafka_topic: settings.kafka_partitions,
    settings.kafka_dlq_topic: 1,
    settings.kafka_alerts_topic: 1,
}


def route_partition(entity_id: str, partitions: int | None = None) -> int:
    """Stable switch -> partition mapping: all readings of one switch keep their order."""
    return zlib.crc32(entity_id.encode("utf-8")) % (partitions or settings.kafka_partitions)


def ensure_topics(bootstrap: str | None = None, timeout: float = 15.0) -> list[str]:
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap or settings.kafka_bootstrap_servers})
    existing = set(admin.list_topics(timeout=timeout).topics)
    missing = [NewTopic(name, num_partitions=n, replication_factor=1) for name, n in TOPICS.items() if name not in existing]
    for name, future in admin.create_topics(missing).items() if missing else []:
        try:
            future.result(timeout)
            logger.info("Created topic %s", name)
        except Exception as exc:  # noqa: BLE001 - created concurrently by another client
            logger.warning("Topic %s: %s", name, exc)
    return [t.topic for t in missing]
