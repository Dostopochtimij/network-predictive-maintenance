from __future__ import annotations

from src.feature_store.enrichment import scrape_dataset_metadata
from src.feature_store.online import OnlineFeatureStore


class FakeRedis:
    def __init__(self):
        self.store = {}

    def set(self, key, value):
        self.store[key] = value

    def expire(self, key, ttl):
        return True

    def get(self, key):
        return self.store.get(key)


def test_online_feature_roundtrip():
    fs = OnlineFeatureStore(client=FakeRedis())
    fs.set_features("FD001:1", {"sensor_4": 1.23, "sensor_11": 4.56})
    got = fs.get_features("FD001:1")
    assert got["sensor_4"] == 1.23
    assert got["sensor_11"] == 4.56


def test_enrichment_defaults_or_scrape():
    meta = scrape_dataset_metadata(timeout=5)
    assert "dataset_source" in meta
    assert "sensor_domain_note" in meta
    assert "enrichment_url" in meta
