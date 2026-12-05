from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

from src.feature_store.offline import OfflineFeatureStore, KEY_FEATURES
from src.etl_pipeline import export_parquet, build_enriched_layer


def test_export_csv(tmp_path, monkeypatch, features_df):
    from src import etl_pipeline as etl

    monkeypatch.setattr(etl, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    path = export_parquet(features_df.head(5))
    assert path.exists()


def test_offline_write_features_mocked(features_df):
    engine = MagicMock()
    store = OfflineFeatureStore(engine=engine)
    # to_sql is pandas method — patch DataFrame.to_sql
    calls = {}

    def fake_to_sql(self, *args, **kwargs):
        calls["n"] = len(self)
        return None

    sample = features_df.head(3).copy()
    import pandas as pd

    original = pd.DataFrame.to_sql
    try:
        pd.DataFrame.to_sql = fake_to_sql
        n = store.write_features(sample, feature_names=KEY_FEATURES[:5])
        assert n > 0
        assert calls["n"] == n
    finally:
        pd.DataFrame.to_sql = original


def test_build_enriched_layer_mocked(features_df):
    engine = MagicMock()
    # begin/execute context
    cm = MagicMock()
    engine.begin.return_value.__enter__.return_value = cm
    engine.begin.return_value.__exit__.return_value = None

    written = {}

    def fake_to_sql(self, name, eng, schema=None, **kwargs):
        written["schema"] = schema
        written["name"] = name
        written["rows"] = len(self)

    import pandas as pd

    original = pd.DataFrame.to_sql
    try:
        pd.DataFrame.to_sql = fake_to_sql
        out = build_enriched_layer(features_df.head(2), engine, enrichment={"dataset_source": "test"})
        assert "dataset_source" in out.columns
        assert written["schema"] == "enriched"
    finally:
        pd.DataFrame.to_sql = original
