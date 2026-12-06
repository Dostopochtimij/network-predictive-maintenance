from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_SITES = 40
TEST_SEED = 7


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)


def _offline(*args, **kwargs):
    raise ConnectionError("network disabled in tests")


@pytest.fixture(scope="session")
def raw_paths(tmp_path_factory):
    """A small synthetic fleet written as the same raw CSV files the ETL reads."""
    from src.data.simulator import inject_quality_issues, simulate_fleet, write_raw_files

    return write_raw_files(inject_quality_issues(simulate_fleet(n_sites=TEST_SITES, seed=TEST_SEED)), raw_dir=tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="session")
def raw(raw_paths):
    from src.etl_pipeline import read_raw_file

    return {key: read_raw_file(key.split("_")[0], path) for key, path in raw_paths.items()}


@pytest.fixture(scope="session")
def layers(raw):
    """All layers built offline: vendor pages and the weather API fall back to the snapshots."""
    from src.etl_pipeline import build_layers

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("src.feature_store.enrichment._fetch", _offline)
        return build_layers(raw)


@pytest.fixture(scope="session")
def reference(layers):
    return layers["reference"]


@pytest.fixture(scope="session")
def features_df(layers):
    return layers["enriched"]


@pytest.fixture(scope="session")
def known_df(features_df):
    from src.data.columns import TARGET_COLUMN

    df = features_df[(features_df["dataset"] == "HIST") & (features_df["label_status"] == "known")].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df.reset_index(drop=True)


@pytest.fixture(scope="session")
def data_split(known_df):
    from src.data.features import train_test_device_split

    train, test = train_test_device_split(known_df, test_ratio=0.3, seed=1)
    return {"train": train.reset_index(drop=True), "test": test.reset_index(drop=True)}


@pytest.fixture(scope="session")
def artifact(known_df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN

    model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    model.fit(known_df[FEATURE_COLUMNS], known_df[TARGET_COLUMN])
    return {
        "model": model,
        "model_name": "test_lr",
        "model_version": "0.0.1",
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": 0.5,
        "failure_horizon": 7,
        "metrics": {"recall": 1.0},
        "trained_at": "2026-01-01T00:00:00",
    }


@pytest.fixture(scope="session")
def training_profile(known_df):
    from src.data.columns import FEATURE_COLUMNS
    from src.monitoring.drift import build_profile

    return build_profile(known_df, FEATURE_COLUMNS)


@pytest.fixture()
def fake_redis():
    from tests.fakes import FakeRedis

    return FakeRedis()


@pytest.fixture()
def online_store(fake_redis, reference, layers):
    """Online store with the device attributes and the weather of the test fleet."""
    from src.data.columns import entity_id_for
    from src.data.features import DEVICE_ATTRIBUTES, device_attributes
    from src.feature_store.online import OnlineFeatureStore

    store = OnlineFeatureStore(client=fake_redis, reference=reference)
    store.set_weather(layers["weather"])
    for attrs in device_attributes(layers["inventory"], layers["specs"])[DEVICE_ATTRIBUTES].to_dict(orient="records"):
        store.set_device(entity_id_for(attrs["device_id"]), attrs)
    return store
