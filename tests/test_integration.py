"""Integration tests against the running stack (docker compose up -d postgres redis kafka).

Skipped automatically when a service is unreachable or the ETL has not been run. Test data is
isolated: Redis db 15, offline store entity 'SW-9990' for the upsert test, a temporary Kafka
topic and consumer group; stream rows added by the Kafka test are deleted afterwards (rows of an
earlier streaming run are kept).
"""

from __future__ import annotations

import uuid
from datetime import date

import pandas as pd
import pytest
import redis
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN, entity_id_for
from src.feature_store.offline import OfflineFeatureStore
from src.feature_store.online import OnlineFeatureStore
from src.utils.config import settings
from src.utils.db import get_engine

TEST_REDIS_DB = 15
TEST_ENTITY = "SW-9990"


@pytest.fixture(scope="module")
def engine():
    eng = get_engine()
    try:
        with eng.connect() as conn:
            n = conn.execute(text("SELECT COUNT(*) FROM enriched.device_daily")).scalar()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    if not n:
        pytest.skip("ETL has not been run (enriched layer is empty)")
    yield eng
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM feature_store.device_features_offline WHERE entity_id = :e"), {"e": TEST_ENTITY})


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
        assert conn.execute(text("SELECT COUNT(*) FROM raw.load_batches")).scalar() >= 5
    for statement in (
        "UPDATE raw.switch_telemetry SET temp_c = 0 WHERE id = (SELECT MIN(id) FROM raw.switch_telemetry)",
        "DELETE FROM raw.failure_tickets WHERE id = (SELECT MIN(id) FROM raw.failure_tickets)",
        "DELETE FROM raw.load_batches WHERE batch_id = 1",
        "TRUNCATE raw.switch_telemetry",
    ):
        with pytest.raises(DBAPIError, match="immutable"):
            with engine.begin() as conn:
                conn.execute(text(statement))


def test_layers_and_lineage(engine):
    with engine.connect() as conn:
        raw = conn.execute(text("SELECT COUNT(*) FROM raw.switch_telemetry")).scalar()
        cleaned = conn.execute(text("SELECT COUNT(*) FROM cleaned.switch_telemetry")).scalar()
        features = conn.execute(text("SELECT COUNT(*) FROM features.device_daily")).scalar()
        enriched = conn.execute(text("SELECT COUNT(*) FROM enriched.device_daily")).scalar()
        unbatched = conn.execute(text("SELECT COUNT(*) FROM cleaned.switch_telemetry c LEFT JOIN raw.load_batches b ON b.batch_id = c.source_batch_id WHERE b.batch_id IS NULL")).scalar()
        tables = conn.execute(text("SELECT COUNT(DISTINCT table_name) FROM cleaned.cleaning_log")).scalar()
        quality = conn.execute(text("SELECT MIN(validity) FROM cleaned.quality_report WHERE layer LIKE 'cleaned%'")).scalar()
        overview = pd.read_sql(text("SELECT * FROM mart.v_fleet_health_overview"), conn)
        reliability = pd.read_sql(text("SELECT * FROM mart.v_model_reliability"), conn)
    assert raw > cleaned == features == enriched > 0
    assert unbatched == 0 and tables == 3 and float(quality) == 100.0
    assert overview["failure_mode"].iloc[-1] == "ALL" and overview["failures"].iloc[-1] == overview["failures"].iloc[:-1].sum()
    assert set(reliability["model"]) >= {"DES-3200-28", "T2600G-28TS"}


def test_offline_store_registry_backfill_history(engine):
    store = OfflineFeatureStore(engine)
    registry = store.registry()
    assert set(registry.loc[registry["is_active"], "feature_name"]) == set(FEATURE_COLUMNS)
    history = store.get_feature_history("SW-0017", "anomaly_count_7d", date(2025, 12, 1))
    assert history["event_date"].is_monotonic_increasing
    december = history[pd.to_datetime(history["event_date"]) < "2026-01-01"]
    assert 25 <= len(december) <= 31  # fleet outages drop days; January may already come from the stream
    training = store.get_training_dataset("HIST")
    with engine.connect() as conn:
        known = conn.execute(text("SELECT COUNT(*), SUM(will_fail_within_7) FROM enriched.device_daily WHERE dataset = 'HIST' AND label_status = 'known'")).one()
    assert len(training) == known[0] and training[TARGET_COLUMN].sum() == known[1]
    with pytest.raises(pd.errors.DatabaseError, match="Unknown feature"):
        store.get_feature_history("SW-0017", "temp_c; DROP TABLE x")


def test_backfill_is_idempotent(engine):
    store = OfflineFeatureStore(engine)
    with engine.connect() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM feature_store.device_features_offline")).scalar()
    n = store.backfill("HIST", date(2025, 12, 25), date(2025, 12, 31))
    with engine.connect() as conn:
        after = conn.execute(text("SELECT COUNT(*) FROM feature_store.device_features_offline")).scalar()
    assert n > 0 and before == after


def test_offline_upsert_is_idempotent(engine):
    store = OfflineFeatureStore(engine)
    vector = {c: 1.0 for c in FEATURE_COLUMNS}
    store.upsert_features(TEST_ENTITY, "2026-02-01", vector)
    store.upsert_features(TEST_ENTITY, "2026-02-01", dict(vector, reboots_7d=2.0))
    hist = store.get_entity_history(TEST_ENTITY)
    assert len(hist) == 1 and hist.iloc[0]["reboots_7d"] == 2.0 and hist.iloc[0]["source"] == "stream"
    assert store.latest_vector(TEST_ENTITY)["reboots_7d"] == 2.0


def test_materialize_offline_to_redis(engine, redis_client):
    online = OnlineFeatureStore(client=redis_client)
    entities = ["SW-0017", "SW-0002"]
    assert online.materialize_from_offline(engine, entity_ids=entities) == 2
    for eid in entities:
        offline = OfflineFeatureStore(engine).latest_vector(eid)
        online_vec = online.get_features(eid)
        for col in FEATURE_COLUMNS:
            assert online_vec[col] == pytest.approx(offline[col])
        # the reading history must end on the vector date, also after the stream extended the offline store
        assert online.history(eid)[-1]["obs_date"] == offline["event_date"]
    assert online.device("SW-0017")["device_id"] == 17


def test_kafka_end_to_end(engine, redis_client, kafka_admin):
    from confluent_kafka import Consumer, Producer, TopicPartition
    from confluent_kafka.admin import NewTopic

    from streaming.consumer import FeatureSink, StreamProcessor
    from streaming.producer import ReliableProducer, load_readings_from_db, publish
    from streaming.topics import ensure_topics

    ensure_topics()
    devices = [17, 101, 230]
    entities = [entity_id_for(d) for d in devices]
    topic = f"itest.telemetry.{uuid.uuid4().hex[:8]}"
    kafka_admin.create_topics([NewTopic(topic, num_partitions=3, replication_factor=1)])[topic].result(15)
    stream_rows = "FROM feature_store.device_features_offline WHERE source = 'stream' AND entity_id = ANY(:e) AND event_date >= '2026-01-01'"
    with engine.connect() as conn:
        existing = conn.execute(text(f"SELECT entity_id, event_date {stream_rows}"), {"e": entities}).fetchall()
    online = OnlineFeatureStore(client=redis_client)
    online.materialize_from_offline(engine, entity_ids=entities)
    try:
        readings = load_readings_from_db(engine, dataset="OPS", devices=devices, days=5)
        stats = publish(readings, producer=ReliableProducer(topic=topic), inject_invalid=1)
        assert stats["delivered"] == len(readings) > 0

        consumer = Consumer(
            {"bootstrap.servers": settings.kafka_bootstrap_servers, "group.id": f"itest-{uuid.uuid4().hex[:8]}", "auto.offset.reset": "earliest", "enable.auto.commit": False}
        )
        consumer.subscribe([topic])
        processor = StreamProcessor(
            consumer=consumer,
            producer=Producer({"bootstrap.servers": settings.kafka_bootstrap_servers}),
            sink=FeatureSink(online, OfflineFeatureStore(engine)),
        )
        result = processor.run(max_messages=len(readings), idle_timeout=30)
        committed = consumer.committed([TopicPartition(topic, p) for p in range(3)], timeout=10)
        consumer.close()

        assert result["processed"] + result["dlq"] == len(readings) and result["dlq"] >= 1
        assert sum(max(tp.offset, 0) for tp in committed) == len(readings)
        rows = pd.read_sql(
            text("SELECT entity_id, MAX(event_date) AS last_day FROM feature_store.device_features_offline WHERE source = 'stream' AND entity_id = ANY(:e) GROUP BY 1"),
            engine,
            params={"e": entities},
        )
        assert set(rows["entity_id"]) == set(entities)
        for eid in entities:
            assert online.get_record(eid)["event_date"] >= "2026-01-01"
    finally:
        kafka_admin.delete_topics([topic])
        keep = [f"{eid}|{day}" for eid, day in existing]
        with engine.begin() as conn:
            conn.execute(
                text(f"DELETE {stream_rows} AND NOT (entity_id || '|' || event_date::text = ANY(:keep))"),
                {"e": entities, "keep": keep},
            )
