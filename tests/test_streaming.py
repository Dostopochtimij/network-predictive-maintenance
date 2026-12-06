from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from src.data.columns import FEATURE_COLUMNS, METRICS
from src.utils.config import settings
from streaming import consumer as consumer_mod
from streaming.consumer import FeatureSink, Scorer, StreamProcessor
from streaming.producer import ReliableProducer, corrupt, publish, to_message
from streaming.topics import TOPICS, route_partition
from tests.fakes import FakeConsumer, FakeMessage, FakeProducer


@pytest.fixture()
def readings(raw):
    """First days of January 2026 for two switches, as the producer reads them from RAW."""
    tel = raw["telemetry_OPS"].drop_duplicates(["device_id", "obs_date"])
    devices = tel["device_id"].drop_duplicates().head(2)
    df = tel[tel["device_id"].isin(devices)].sort_values(["obs_date", "device_id"]).head(12).copy()
    df.insert(0, "id", range(1, len(df) + 1))
    return df


class MemoryOffline:
    def __init__(self, fail_times: int = 0):
        self.rows: dict[tuple[str, str], dict] = {}
        self.fail_times = fail_times

    def upsert_features(self, entity_id, event_date, features, source="stream"):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("postgres down")
        self.rows[(entity_id, str(event_date))] = dict(features, source=source)


def test_topics_and_routing():
    assert TOPICS[settings.kafka_topic] == 3 and settings.kafka_dlq_topic in TOPICS and settings.kafka_alerts_topic in TOPICS
    parts = {route_partition(f"SW-{u:04d}") for u in range(1, 101)}
    assert parts == {0, 1, 2}
    assert route_partition("SW-0007") == route_partition("SW-0007")


def test_to_message_and_corrupt(readings):
    msg = to_message(readings.iloc[0].to_dict())
    assert msg["entity_id"] == f"SW-{msg['device_id']:04d}" and msg["event_id"].startswith(f"{msg['entity_id']}:{msg['obs_date']}")
    assert set(msg) >= {"device_id", "obs_date", "poll_success_pct"}
    json.dumps(msg)
    rng = random.Random(0)
    kinds = {corrupt(msg, rng)["event_id"].rsplit(":", 1)[1] for _ in range(30)}
    assert kinds == {"missing_poll", "bad_date", "text_value"}


def test_to_message_drops_nan(readings):
    row = readings.iloc[0].to_dict()
    row["temp_c"] = float("nan")
    assert "temp_c" not in to_message(row)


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
        assert record["headers"]["schema_version"] == "2"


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
    return [FakeMessage(to_message(r), key=f"SW-{int(r['device_id']):04d}".encode(), offset=i) for i, r in enumerate(readings.to_dict(orient="records"))]


def test_consumer_commits_after_write(online_store, readings):
    offline = MemoryOffline()
    proc = _processor(online_store, _messages(readings), offline)
    stats = proc.run(idle_timeout=0)
    assert stats["processed"] == len(readings)
    assert proc.consumer.committed == list(range(len(readings)))
    assert len(offline.rows) == len(readings)
    eid = f"SW-{int(readings['device_id'].iloc[0]):04d}"
    assert set(online_store.get_features(eid)) == set(FEATURE_COLUMNS)
    assert online_store.client.hgetall(consumer_mod.STATS_KEY)["processed"] == str(len(readings))


def test_consumer_routes_invalid_to_dlq(online_store, readings):
    good = to_message(readings.iloc[0].to_dict())
    no_poll = {k: v for k, v in good.items() if k != "poll_success_pct"}
    wrong_entity = dict(good, entity_id="SW-9999")
    unknown = dict(good, device_id=9998, entity_id="SW-9998")
    messages = [
        FakeMessage(b"{not json", offset=0),
        FakeMessage(no_poll, offset=1),
        FakeMessage(wrong_entity, offset=2),
        FakeMessage(unknown, offset=3),
        FakeMessage(b"[1, 2]", offset=4),
        FakeMessage(good, offset=5),
    ]
    proc = _processor(online_store, messages)
    stats = proc.run(idle_timeout=0)
    assert stats["dlq"] == 5 and stats["processed"] == 1
    assert proc.consumer.committed == [0, 1, 2, 3, 4, 5]
    dlq = [m for m in proc.producer.sent if m["topic"] == settings.kafka_dlq_topic]
    assert dlq[1]["value"]["source_offset"] == 1 and "poll_success_pct" in dlq[1]["value"]["errors"][0]
    assert "does not match" in dlq[2]["value"]["errors"][0] and "unknown device" in dlq[3]["value"]["errors"][0]


def test_consumer_repairs_glitches_like_batch(online_store, readings):
    glitched = dict(to_message(readings.iloc[0].to_dict()), temp_c=-128.0, crc_errors=-4294967295.0)
    proc = _processor(online_store, [FakeMessage(glitched, offset=0)])
    stats = proc.run(idle_timeout=0)
    assert stats["processed"] == 1 and stats["repaired"] == 1 and stats["dlq"] == 0
    history = online_store.history(glitched["entity_id"])
    assert history[-1]["crc_errors"] == 0.0 and history[-1]["temp_c"] != -128.0


def test_consumer_does_not_commit_on_storage_failure(online_store, readings, monkeypatch):
    monkeypatch.setattr("streaming.consumer.time.sleep", lambda s: None)
    proc = _processor(online_store, _messages(readings.head(1)), MemoryOffline(fail_times=10))
    stats = proc.run(max_messages=1, idle_timeout=0)
    assert proc.consumer.committed == [] and proc.consumer.seeks == [0]
    assert stats["retries"] == 2 and stats["processed"] == 0


def test_consumer_redelivery_is_idempotent(online_store, readings, monkeypatch):
    """Redis written, PostgreSQL failed once: the redelivered message is completed, not double-counted."""
    monkeypatch.setattr("streaming.consumer.time.sleep", lambda s: None)
    offline = MemoryOffline(fail_times=1)
    first = _messages(readings.head(1))[0]
    proc = _processor(online_store, [first, first], offline)
    proc.max_attempts = 1
    proc.run(max_messages=1, idle_timeout=0)
    assert proc.consumer.committed == [0] and proc.stats["duplicates"] == 1
    assert len(offline.rows) == 1


def test_consumer_publishes_alerts_with_cooldown(online_store, readings, artifact):
    scorer = Scorer(dict(artifact, threshold=0.0))
    one_device = readings[readings["device_id"] == readings["device_id"].iloc[0]].head(3)
    proc = _processor(online_store, _messages(one_device), scorer=scorer)
    proc.run(idle_timeout=0)
    alerts = [m for m in proc.producer.sent if m["topic"] == settings.kafka_alerts_topic]
    assert len(alerts) == 1 and proc.stats["alerts_suppressed"] == len(one_device) - 1
    alert = alerts[0]["value"]
    assert alert["model"] == "test_lr:0.0.1" and alert["suspected_subsystem"] in {"power", "thermal", "ports", "optics"}
    assert online_store.client.get(consumer_mod.ALERT_KEY.format(alert["entity_id"])) == alert["obs_date"]


def test_scorer_probability(artifact, online_store, readings):
    vector = None
    one_device = readings[readings["device_id"] == readings["device_id"].iloc[0]]
    for rec in one_device.to_dict(orient="records"):
        vector = online_store.push_reading(f"SW-{int(rec['device_id']):04d}", {"obs_date": str(rec["obs_date"]), **{m: None if pd.isna(rec[m]) else rec[m] for m in METRICS}})
    assert 0.0 <= Scorer(artifact)(vector) <= 1.0


def test_load_readings_query_shape(monkeypatch):
    from streaming import producer

    captured = {}

    def fake_read_sql(query, engine, params):
        captured["sql"], captured["params"] = str(query), params
        return pd.DataFrame({"id": [1], "device_id": [1], "obs_date": ["2026-01-01"]})

    monkeypatch.setattr(producer.pd, "read_sql", fake_read_sql)
    producer.load_readings_from_db(engine=object(), devices=[1, 2], days=5, limit=10)
    assert captured["params"] == {"dataset": "OPS", "devices": [1, 2], "days": 5, "limit": 10}
    assert "raw.switch_telemetry" in captured["sql"] and "ORDER BY r.obs_date, r.device_id" in captured["sql"]
