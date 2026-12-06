"""Integration tests against the running stack (docker compose up -d postgres redis kafka).

Skipped automatically when a service is unreachable. Test data is isolated: Redis db 15,
offline feature store entities 'ITEST:*', a temporary Kafka topic and consumer group.
"""

from __future__ import annotations

import uuid

import pandas as pd
import pytest
import redis
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.data.columns import FEATURE_COLUMNS
from src.feature_store.offline import OfflineFeatureStore
from src.feature_store.online import OnlineFeatureStore
from src.utils.config import settings
from src.utils.db import get_engine

TEST_REDIS_DB = 15


@pytest.fixture(scope="module")
def engine():
    eng = get_engine()
    try:
        with eng.connect() as conn:
            n = conn.execute(text("SELECT COUNT(*) FROM enriched.engine_features")).scalar()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    if not n:
        pytest.skip("ETL has not been run (enriched layer is empty)")
    yield eng
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM feature_store.engine_features_offline WHERE entity_id LIKE 'ITEST:%'"))


@pytest.fixture(scope="module")
def redis_client():
    client = redis.Redis(host=settings.redis_host, port=settings.redis_port, db=TEST_REDIS_DB, decode_responses=True, socket_timeout=3)
    try:
        client.ping()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Redis unavailable: {exc}")
    client.flushdb()
    yield client
    client.flushdb()


@pytest.fixture(scope="module")
def kafka_admin():
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": settings.kafka_bootstrap_servers, "socket.timeout.ms": 3000})
    try:
        admin.list_topics(timeout=5)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Kafka unavailable: {exc}")
    return admin


def test_raw_layer_is_immutable(engine):
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM raw.load_batches")).scalar() >= 3
    for statement in (
        "UPDATE raw.sensor_readings SET sensor_2 = 0 WHERE id = (SELECT MIN(id) FROM raw.sensor_readings)",
        "DELETE FROM raw.load_batches WHERE batch_id = 1",
        "TRUNCATE raw.sensor_readings",
    ):
        with pytest.raises(DBAPIError, match="immutable"):
            with engine.begin() as conn:
                conn.execute(text(statement))


def test_layers_and_lineage(engine):
    with engine.connect() as conn:
        raw = conn.execute(text("SELECT COUNT(*) FROM raw.sensor_readings WHERE dataset = 'FD001'")).scalar()
        cleaned = conn.execute(text("SELECT COUNT(*) FROM cleaned.sensor_readings")).scalar()
        enriched = conn.execute(text("SELECT COUNT(*) FROM enriched.engine_features")).scalar()
        steps = conn.execute(text("SELECT COUNT(DISTINCT step) FROM cleaned.cleaning_log")).scalar()
        quality = conn.execute(text("SELECT MIN(overall) FROM cleaned.quality_report")).scalar()
        mart = conn.execute(text("SELECT units FROM mart.v_fleet_health_overview WHERE dataset = 'FD001'")).scalar()
    assert raw >= cleaned == enriched > 0
    assert steps == 6 and float(quality) > 99
    assert mart == 100


def test_offline_store_registry_backfill_history(engine):
    store = OfflineFeatureStore(engine)
    registry = store.registry()
    assert set(registry["feature_name"]) == set(FEATURE_COLUMNS)
    history = store.get_feature_history("FD001:1", "speed_health_index")
    assert len(history) > 100 and history["event_cycle"].is_monotonic_increasing
    training = store.get_training_dataset()
    assert len(training) == 20631 and training["will_fail_within_7"].sum() == 800
    with pytest.raises(pd.errors.DatabaseError, match="Unknown feature"):
        store.get_feature_history("FD001:1", "sensor_1; DROP TABLE x")


def test_offline_upsert_is_idempotent(engine):
    store = OfflineFeatureStore(engine)
    vector = {c: 1.0 for c in FEATURE_COLUMNS}
    store.upsert_features("ITEST:999", 1, vector)
    store.upsert_features("ITEST:999", 1, dict(vector, sensor_2=2.0))
    hist = store.get_entity_history("ITEST:999")
    assert len(hist) == 1 and hist.iloc[0]["sensor_2"] == 2.0 and hist.iloc[0]["source"] == "stream"
    assert store.latest_vector("ITEST:999")["sensor_2"] == 2.0


def test_materialize_offline_to_redis(engine, redis_client):
    online = OnlineFeatureStore(client=redis_client)
    assert online.materialize_from_offline(engine, entity_ids=["FD001:1", "FD001:2"]) == 2
    offline = OfflineFeatureStore(engine).latest_vector("FD001:1")
    online_vec = online.get_features("FD001:1")
    for col in FEATURE_COLUMNS:
        assert online_vec[col] == pytest.approx(offline[col])
    assert len(online.history("FD001:1")) == 5


def test_kafka_end_to_end(engine, redis_client, kafka_admin):
    from confluent_kafka import Consumer, Producer, TopicPartition
    from confluent_kafka.admin import NewTopic

    from streaming.consumer import FeatureSink, StreamProcessor
    from streaming.producer import ReliableProducer, load_readings_from_db, publish
    from streaming.topics import ensure_topics

    ensure_topics()
    topic = f"itest.readings.{uuid.uuid4().hex[:8]}"
    kafka_admin.create_topics([NewTopic(topic, num_partitions=3, replication_factor=1)])[topic].result(15)
    try:
        readings = load_readings_from_db(engine, dataset="FD001_OPS", units=[1, 2, 3], tail=6)
        readings["dataset"] = "ITEST"
        stats = publish(readings, producer=ReliableProducer(topic=topic), inject_invalid=1)
        assert stats["delivered"] == len(readings) == 18

        group = f"itest-{uuid.uuid4().hex[:8]}"
        consumer = Consumer(
            {"bootstrap.servers": settings.kafka_bootstrap_servers, "group.id": group, "auto.offset.reset": "earliest", "enable.auto.commit": False}
        )
        consumer.subscribe([topic])
        online = OnlineFeatureStore(client=redis_client)
        processor = StreamProcessor(
            consumer=consumer,
            producer=Producer({"bootstrap.servers": settings.kafka_bootstrap_servers}),
            sink=FeatureSink(online, OfflineFeatureStore(engine)),
        )
        result = processor.run(max_messages=len(readings), idle_timeout=30)
        committed = consumer.committed([TopicPartition(topic, p) for p in range(3)], timeout=10)
        consumer.close()

        assert result["processed"] + result["dlq"] == len(readings) and result["dlq"] == 1
        assert sum(max(tp.offset, 0) for tp in committed) == len(readings)
        rows = pd.read_sql(
            text("SELECT entity_id, COUNT(*) AS n FROM feature_store.engine_features_offline WHERE entity_id IN ('ITEST:1', 'ITEST:2', 'ITEST:3') GROUP BY 1"),
            engine,
        )
        assert rows["n"].sum() == result["processed"]
        assert all(online.get_features(f"ITEST:{u}") for u in (1, 2, 3))
    finally:
        kafka_admin.delete_topics([topic])
