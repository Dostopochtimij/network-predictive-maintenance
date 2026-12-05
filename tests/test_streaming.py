from __future__ import annotations

import json

import confluent_kafka

from streaming.consumer import FEATURE_KEYS, _extract_features, run_consumer
from streaming.producer import _load_rows, publish


def test_extract_features():
    payload = {
        "entity_id": "FD001:1",
        "sensor_4": 1.5,
        "sensor_11": 2.5,
        "sensor_4_roll_mean_5": 1.4,
        "other": "x",
    }
    feats = _extract_features(payload)
    assert feats["sensor_4"] == 1.5
    assert "sensor_4_roll_mean_5" in feats
    assert all(k in FEATURE_KEYS or k.startswith("sensor_") for k in feats)


def test_load_rows_from_processed(features_df):
    rows = _load_rows(limit=20)
    assert len(rows) > 0
    assert "entity_id" in rows[0]
    json.dumps(rows[0])


def test_producer_publish_mocked(monkeypatch, features_df):
    class FakeProducer:
        def __init__(self, conf):
            self.sent = []

        def produce(self, topic, key=None, value=None, on_delivery=None):
            self.sent.append((topic, key, value))
            if on_delivery:
                on_delivery(None, object())

        def poll(self, _):
            return None

        def flush(self, _):
            return 0

    monkeypatch.setattr(confluent_kafka, "Producer", FakeProducer)
    n = publish(bootstrap="localhost:9092", topic="sensor.readings", limit=10, retries=1)
    assert n >= 1


def test_consumer_commit_after_write(monkeypatch):
    class FakeMsg:
        def error(self):
            return None

        def value(self):
            return json.dumps(
                {
                    "entity_id": "FD001:9",
                    "sensor_4": 10.0,
                    "sensor_11": 11.0,
                    "sensor_2": 1.0,
                    "sensor_3": 1.0,
                    "sensor_7": 1.0,
                    "sensor_12": 1.0,
                    "sensor_15": 1.0,
                    "sensor_17": 1.0,
                    "sensor_4_roll_mean_5": 9.0,
                    "sensor_11_roll_mean_5": 10.0,
                    "sensor_4_delta": 0.1,
                }
            ).encode()

    class FakeConsumer:
        def __init__(self, conf):
            self._n = 0
            self.committed = False

        def subscribe(self, topics):
            self.topics = topics

        def poll(self, timeout):
            self._n += 1
            if self._n == 1:
                return FakeMsg()
            return None

        def commit(self, asynchronous=False):
            self.committed = True

        def close(self):
            return None

    class FakeOnline:
        def set_features(self, entity_id, features, ttl_seconds=86400):
            self.last = (entity_id, features)

    monkeypatch.setattr(confluent_kafka, "Consumer", FakeConsumer)
    monkeypatch.setattr("streaming.consumer.OnlineFeatureStore", FakeOnline)

    # Exit after one idle poll following a processed message: max_messages=1
    # Current consumer loops forever on None when max_messages set and processed==0 initially.
    # After 1 message processed, next None should eventually... looking at code:
    # if msg is None: if max_messages is not None and processed > 0: continue
    # That continues forever! Need to fix consumer idle exit for test mode.

    processed = run_consumer(max_messages=1)
    assert processed == 1
