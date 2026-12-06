from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE = ROOT / "data" / "samples" / "train_FD001_sample.txt"


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def raw_df():
    from src.data.features import load_raw_txt

    return load_raw_txt(SAMPLE)


@pytest.fixture(scope="session")
def cleaned_df(raw_df):
    from src.data.features import clean_dataframe

    return clean_dataframe(raw_df).drop(columns="is_outlier")


@pytest.fixture(scope="session")
def reference(cleaned_df):
    from src.data.features import compute_reference_stats

    return compute_reference_stats(cleaned_df)


@pytest.fixture(scope="session")
def features_df(cleaned_df, reference):
    from src.data.features import engineer_features

    return engineer_features(cleaned_df, reference=reference)


@pytest.fixture(scope="session")
def data_split(features_df):
    from src.data.features import train_test_unit_split

    train, test = train_test_unit_split(features_df, test_ratio=0.3, seed=1)
    return {"train": train.reset_index(drop=True), "test": test.reset_index(drop=True)}


@pytest.fixture(scope="session")
def artifact(features_df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from src.data.columns import FEATURE_COLUMNS, TARGET_COLUMN

    model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    model.fit(features_df[FEATURE_COLUMNS], features_df[TARGET_COLUMN])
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
def training_profile(features_df):
    from src.data.columns import FEATURE_COLUMNS
    from src.monitoring.drift import build_profile

    return build_profile(features_df, FEATURE_COLUMNS)


@pytest.fixture()
def fake_redis():
    from tests.fakes import FakeRedis

    return FakeRedis()


@pytest.fixture()
def online_store(fake_redis, reference):
    from src.feature_store.online import OnlineFeatureStore

    return OnlineFeatureStore(client=fake_redis, reference=reference)
