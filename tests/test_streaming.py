from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from src.data.columns import BASE_SENSORS, RAW_COLUMNS
from src.utils.config import settings
from streaming import consumer as consumer_mod
from streaming.consumer import FeatureSink, Scorer, StreamProcessor
from streaming.producer import ReliableProducer, corrupt, publish, to_message
from streaming.topics import TOPICS, route_partition
from tests.fakes import FakeConsumer, FakeMessage, FakeProducer


@pytest.fixture()
def readings(raw_df):
    df = raw_df[raw_df["unit_id"].isin([1, 2])].sort_values(["cycle", "unit_id"]).head(12).copy()
    df.insert(0, "dataset", "FD001_OPS")
    return df


class MemoryOffline:
    def __init__(self, fail_times: int = 0):
        self.rows: dict[tuple[str, int], dict] = {}
        self.fail_times = fail_times

    def upsert_features(self, entity_id, event_cycle, features, source="stream"):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("postgres down")
        self.rows[(entity_id, event_cycle)] = dict(features, source=source)


def test_topics_and_routing():
    assert TOPICS[settings.kafka_topic] == 3 and settings.kafka_dlq_topic in TOPICS
    parts = {route_partition(f"FD001_OPS:{u}") for u in range(1, 101)}
    assert parts == {0, 1, 2}
    assert route_partition("FD001_OPS:7") == route_partition("FD001_OPS:7")


def test_to_message_and_corrupt(readings):
    msg = to_message(readings.iloc[0].to_dict())
    assert msg["entity_id"].startswith("FD001_OPS:") and msg["event_id"].endswith(f":{msg['cycle']}")
    assert set(RAW_COLUMNS) <= set(msg)
    json.dumps(msg)
    bad = corrupt(msg, random.Random(0))
    assert bad["event_id"].endswith(":corrupted") and (bad.get("sensor_2") == -999.0 or "sensor_11" not in bad)


def test_producer_routes_by_key_and_retries(readings, monkeypatch):
    monkeypatch.setattr("streaming.producer.time.sleep", lambda s: None)
    fake = FakeProducer(fail_first=2)
    producer = ReliableProducer(topic="t", producer=fake, max_attempts=3)
    stats = publish(readings, producer=producer, inject_invalid=2)
    assert stats["sent"] == len(readings) and stats["delivered"] == len(readings) and stats["failed"] == 0
    assert stats["injected_invalid"] == 2
    assert len(fake.sent) == len(readings) + 2
    for record in fake.sent:
        assert record["partition"] == route_partition(record["key"].decode())
        assert record["headers"]["schema_version"] == "1"


def test_producer_gives_up_and_journals(readings, monkeypatch, tmp_path):
    monkeypatch.setattr("streaming.producer.time.sleep", lambda s: None)
    monkeypatch.setattr("streaming.producer.FAILED_JOURNAL", tmp_path / "failed.jsonl")
    producer = ReliableProducer(topic="t", producer=FakeProducer(fail_first=100), max_attempts=2)
    stats = publish(readings.head(2), producer=producer)
    assert stats["failed"] == 2
    assert len((tmp_path / "failed.jsonl").read_text().splitlines()) == 2


def _processor(online_store, messages, offline=None, scorer=None):
    return StreamProcessor(
        consumer=FakeConsumer(messages),
        producer=FakeProducer(),
        sink=FeatureSink(online_store, offline or MemoryOffline()),
        scorer=scorer,
        stats_client=online_store.client,
    )


def _messages(readings):
    return [FakeMessage(to_message(r), offset=i) for i, r in enumerate(readings.to_dict(orient="records"))]


def test_consumer_commits_after_write(online_store, readings):
    offline = MemoryOffline()
    proc = _processor(online_store, _messages(readings), offline)
    stats = proc.run(idle_timeout=0)
    assert stats["processed"] == len(readings)
    assert proc.consumer.committed == list(range(len(readings)))
    assert len(offline.rows) == len(readings)
    assert online_store.get_features("FD001_OPS:1")
    assert online_store.client.hgetall(consumer_mod.STATS_KEY)["processed"] == str(len(readings))


def test_consumer_routes_invalid_to_dlq(online_store, readings):
    good = to_message(readings.iloc[0].to_dict())
    bad = dict(good, sensor_2=-5.0)
    messages = [FakeMessage(b"{not json", offset=0), FakeMessage(bad, offset=1), FakeMessage(good, offset=2)]
    proc = _processor(online_store, messages)
    stats = proc.run(idle_timeout=0)
    assert stats["dlq"] == 2 and stats["processed"] == 1
    assert proc.consumer.committed == [0, 1, 2]
    dlq = [m for m in proc.producer.sent if m["topic"] == settings.kafka_dlq_topic]
    assert len(dlq) == 2 and dlq[1]["value"]["source_offset"] == 1 and "sensor_2" in dlq[1]["value"]["errors"][0]


def test_consumer_does_not_commit_on_storage_failure(online_store, readings, monkeypatch):
    monkeypatch.setattr("streaming.consumer.time.sleep", lambda s: None)
    msg = _messages(readings.head(1))
    proc = _processor(online_store, msg, MemoryOffline(fail_times=10))
    stats = proc.run(max_messages=1, idle_timeout=0)
    assert proc.consumer.committed == [] and proc.consumer.seeks == [0]
    assert stats["retries"] == 2 and stats["processed"] == 0


def test_consumer_redelivery_is_idempotent(online_store, readings, monkeypatch):
    """Redis written, PostgreSQL failed once: redelivered message is completed, not double-counted."""
    monkeypatch.setattr("streaming.consumer.time.sleep", lambda s: None)
    offline = MemoryOffline(fail_times=1)
    first = _messages(readings.head(1))[0]
    proc = _processor(online_store, [first, first], offline)
    proc.max_attempts = 1
    proc.run(max_messages=1, idle_timeout=0)
    assert proc.consumer.committed == [0] and proc.stats["duplicates"] == 1
    assert len(offline.rows) == 1


def test_consumer_publishes_alerts(online_store, readings, artifact):
    scorer = Scorer(dict(artifact, threshold=0.0))
    proc = _processor(online_store, _messages(readings.head(3)), scorer=scorer)
    proc.run(idle_timeout=0)
    alerts = [m for m in proc.producer.sent if m["topic"] == settings.kafka_alerts_topic]
    assert len(alerts) == 3 and alerts[0]["value"]["model"] == "test_lr:0.0.1"


def test_scorer_probability(artifact, online_store, readings):
    vector = None
    for rec in readings[readings["unit_id"] == 1].to_dict(orient="records"):
        vector = online_store.push_reading("X:1", rec)
    assert 0.0 <= Scorer(artifact)(vector) <= 1.0
    assert set(BASE_SENSORS) <= set(vector)


def test_load_readings_query_shape(monkeypatch):
    from streaming import producer

    captured = {}

    def fake_read_sql(query, engine, params):
        captured["sql"], captured["params"] = str(query), params
        return pd.DataFrame({"dataset": ["FD001_OPS"], "unit_id": [1], "cycle": [1], "last_cycle": [5]})

    monkeypatch.setattr(producer.pd, "read_sql", fake_read_sql)
    df = producer.load_readings_from_db(engine=object(), units=[1, 2], tail=5, limit=10)
    assert "last_cycle" not in df.columns
    assert captured["params"] == {"dataset": "FD001_OPS", "units": [1, 2], "tail": 5, "limit": 10}
    assert "raw.sensor_readings" in captured["sql"]
