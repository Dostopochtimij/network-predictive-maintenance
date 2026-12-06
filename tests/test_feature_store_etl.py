from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.columns import BASE_SENSORS, FEATURE_COLUMNS, REFERENCE_COLUMNS
from src.data.features import compute_features
from src.feature_store import enrichment
from src.feature_store.offline import entity_id_for, feature_transformation


def _readings(cleaned_df, unit=1, upto=12):
    return cleaned_df[(cleaned_df["unit_id"] == unit) & (cleaned_df["cycle"] <= upto)].sort_values("cycle")


def test_online_push_matches_batch_features(online_store, cleaned_df, reference):
    """The streaming path (Redis history of 5 readings) reproduces the batch features exactly."""
    rows = _readings(cleaned_df)
    vector = None
    for rec in rows.to_dict(orient="records"):
        vector = online_store.push_reading("FD001:1", rec)
    batch = compute_features(rows, reference=reference).iloc[-1]
    for col in FEATURE_COLUMNS:
        assert vector[col] == pytest.approx(batch[col], rel=1e-9, abs=1e-9)
    assert len(online_store.history("FD001:1")) == 5
    record = online_store.get_record("FD001:1")
    assert record["event_cycle"] == 12 and "updated_at" in record


def test_online_push_rejects_duplicates(online_store, cleaned_df):
    rec = _readings(cleaned_df, upto=1).iloc[0].to_dict()
    assert online_store.push_reading("FD001:2", rec) is not None
    assert online_store.push_reading("FD001:2", rec) is None


def test_online_set_get_and_ping(online_store, fake_redis):
    online_store.set_features("E:1", {"sensor_2": 1.0, "not_a_feature": 5, "sensor_3": None}, event_cycle=3)
    assert online_store.get_features("E:1") == {"sensor_2": 1.0}
    assert online_store.get_features("missing") == {}
    assert online_store.ping()
    fake_redis.alive = False
    assert not online_store.ping()


def test_offline_helpers():
    assert entity_id_for(7) == "FD001:7"
    layers = {feature_transformation(c)[0] for c in FEATURE_COLUMNS}
    assert layers == {"cleaned", "features", "enriched"}


def test_parse_catalog_description():
    rows = enrichment.parse_dataset_blocks(enrichment.FALLBACK_DESCRIPTION)
    by_ds = {r["dataset"]: r for r in rows}
    assert set(by_ds) == {"FD001", "FD002", "FD003", "FD004"}
    assert by_ds["FD001"]["fleet_train_units"] == 100 and by_ds["FD001"]["n_conditions"] == 1
    assert by_ds["FD004"]["n_fault_modes"] == 2 and "Fan" in by_ds["FD004"]["fault_modes"]


def test_scrape_success_and_fallback(monkeypatch):
    html = (
        "<table><tr><th>description</th><td>" + enrichment.FALLBACK_DESCRIPTION.replace("\n", " ") + "</td></tr>"
        '<tr><th>publisher</th><td>{"name": "PCoE"}</td></tr><tr><th>modified</th><td>2025-05-29</td></tr></table>'
    )
    monkeypatch.setattr(enrichment, "_fetch", lambda url, timeout: html)
    scraped = enrichment.scrape_dataset_reference()
    assert (scraped["enrichment_source"] == "scraped").all() and scraped["catalog_modified"].iloc[0] == "2025-05-29"

    def boom(url, timeout):
        raise ConnectionError("offline")

    monkeypatch.setattr(enrichment, "_fetch", boom)
    fallback = enrichment.scrape_dataset_reference()
    assert (fallback["enrichment_source"] == "fallback_snapshot").all() and len(fallback) == 4
    assert enrichment.scrape_dataset_metadata()["dataset"] == "FD001"


def test_fetch_retries(monkeypatch):
    import requests

    calls = {"n": 0}

    class Resp:
        text = "ok"

        def raise_for_status(self):
            return None

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            raise requests.ConnectionError("reset")
        return Resp()

    monkeypatch.setattr(enrichment.requests, "get", flaky)
    monkeypatch.setattr(enrichment.time, "sleep", lambda s: None)
    assert enrichment._fetch("http://x", 1) == "ok" and calls["n"] == 2


def test_build_layers_offline(raw_df, monkeypatch):
    from src import etl_pipeline

    monkeypatch.setattr(enrichment, "_fetch", lambda url, timeout: (_ for _ in ()).throw(ConnectionError("offline")))
    layers = etl_pipeline.build_layers(raw_df)
    enriched = layers["enriched"]
    assert list(enriched.columns) == etl_pipeline.ENRICHED_COLUMNS
    assert enriched[REFERENCE_COLUMNS].notna().all().all()
    assert len(layers["features"]) == len(raw_df)
    assert set(layers["quality"]["layer"]) == {"raw", "cleaned"}
    dictionary = layers["sensor_dictionary"].set_index("sensor")
    assert dictionary["selected"].sum() == len(BASE_SENSORS)
    assert "constant" in dictionary.loc["sensor_1", "selection_note"]
    assert "collinear" in dictionary.loc["sensor_14", "selection_note"]
    assert np.isfinite(enriched[FEATURE_COLUMNS].to_numpy()).all()


def test_file_metadata(tmp_path):
    from src.etl_pipeline import file_metadata

    path = tmp_path / "f.txt"
    path.write_text("1 2\n3 4\n\n")
    meta = file_metadata(path)
    assert meta["row_count"] == 2 and len(meta["file_md5"]) == 32 and meta["source_file"] == "f.txt"


def test_download_uses_local_files(tmp_path, monkeypatch):
    from src.data import download

    monkeypatch.setattr(download, "RAW_DIR", tmp_path)
    (tmp_path / "train_FD001.txt").write_text("1 1 0\n")
    assert download.ensure_cmapss_fd001() == tmp_path / "train_FD001.txt"
    monkeypatch.setattr(download, "_download_bytes", lambda url, timeout=180: (_ for _ in ()).throw(OSError("no network")))
    with pytest.raises(FileNotFoundError):
        download.ensure_cmapss_files(("test_FD001.txt",))


def test_download_extracts_nested_zip(tmp_path, monkeypatch):
    import io
    import zipfile

    from src.data import download

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zf:
        zf.writestr("CMAPSSData/RUL_FD001.txt", "112\n98\n")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as zf:
        zf.writestr("CMAPSSData.zip", inner.getvalue())
    monkeypatch.setattr(download, "RAW_DIR", tmp_path)
    monkeypatch.setattr(download, "_download_bytes", lambda url, timeout=180: outer.getvalue())
    paths = download.ensure_cmapss_files(("RUL_FD001.txt",))
    assert pd.read_csv(paths["RUL_FD001.txt"], header=None).iloc[0, 0] == 112
