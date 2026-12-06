from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data.columns import FEATURE_COLUMNS, HISTORY_WINDOW, METRICS
from src.feature_store import enrichment
from src.feature_store.offline import entity_id_for, feature_transformation
from src.feature_store.online import UnknownDeviceError


def _device_readings(layers, device_id=None, upto=None):
    hist = layers["cleaned"][layers["cleaned"]["dataset"] == "HIST"]
    device_id = device_id or int(hist["device_id"].iloc[0])
    rows = hist[hist["device_id"] == device_id].sort_values("obs_date")
    if upto:
        rows = rows.head(upto)
    return device_id, [{"obs_date": str(r["obs_date"]), **{m: None if pd.isna(r[m]) else r[m] for m in METRICS}} for r in rows.to_dict(orient="records")]


def test_online_push_keeps_bounded_history(online_store, layers):
    device_id, readings = _device_readings(layers, upto=HISTORY_WINDOW + 10)
    eid = entity_id_for(device_id)
    for rec in readings:
        vector = online_store.push_reading(eid, rec)
    assert set(vector) == set(FEATURE_COLUMNS)
    assert len(online_store.history(eid)) == HISTORY_WINDOW
    record = online_store.get_record(eid)
    assert record["event_date"] == readings[-1]["obs_date"] and "updated_at" in record


def test_online_push_rejects_duplicates_and_unknown(online_store, layers):
    device_id, readings = _device_readings(layers, upto=2)
    eid = entity_id_for(device_id)
    assert online_store.push_reading(eid, readings[1]) is not None
    assert online_store.push_reading(eid, readings[1]) is None  # same date: redelivery
    assert online_store.push_reading(eid, readings[0]) is None  # older date: out of order
    with pytest.raises(UnknownDeviceError):
        online_store.push_reading("SW-9999", readings[0])


def test_online_set_get_scan_and_ping(online_store, fake_redis):
    online_store.set_features("SW-0001", {"reboots_7d": 1.0, "not_a_feature": 5, "cpu_avg_pct": None}, event_date="2026-01-03")
    assert online_store.get_features("SW-0001") == {"reboots_7d": 1.0}
    assert online_store.get_record("SW-0001")["event_date"] == "2026-01-03"
    assert online_store.get_features("missing") == {}
    assert "SW-0001" in online_store.all_records()
    assert online_store.ping()
    fake_redis.alive = False
    assert not online_store.ping()


def test_online_weather_cache(online_store, layers):
    weather = online_store.weather()
    thunder_days = layers["weather"].loc[layers["weather"]["thunderstorm"].astype(bool), "date"]
    assert len(weather) == len(layers["weather"])
    assert weather[thunder_days.iloc[0]][1] == 1.0  # thunder_3d on a thunderstorm day


def test_offline_registry_metadata():
    assert entity_id_for(7) == "SW-0007"
    groups = {feature_transformation(c)[0] for c in FEATURE_COLUMNS}
    assert groups == {"current", "rolling_7d", "long_window", "device", "web_enrichment", "health_index", "anomaly"}
    assert {feature_transformation(c)[1] for c in FEATURE_COLUMNS} == {"cleaned", "features", "enriched"}
    with pytest.raises(KeyError):
        feature_transformation("unknown_feature")


SPEC_HTML = """
<html><body><h1>DES-3200-28</h1>
<table>
<tr><td>Рабочая температура</td><td>от 0 до 50 ˚C</td></tr>
<tr><td>MTBF</td><td>668 867 часов</td></tr>
<tr><td>Максимальная потребляемая мощность</td><td>13,6 Вт</td></tr>
<tr><td>Уровень шума</td><td>0 дБ</td></tr>
<tr><td>Функции</td><td>Диагностика кабеля, DDM</td></tr>
</table></body></html>
"""


def test_parse_spec_page():
    spec = enrichment.parse_spec_page(SPEC_HTML)
    assert spec["spec_temp_min_c"] == 0 and spec["spec_temp_max_c"] == 50
    assert spec["mtbf_hours"] == 668867 and spec["power_w"] == pytest.approx(13.6)
    assert spec["fanless"] and spec["cable_diag"] and spec["ddm"]
    fans = enrichment.parse_spec_page("<p>Operating Temperature 0℃~40℃ Fan Quantity 2 Power Consumption 63 W</p>")
    assert fans["spec_temp_max_c"] == 40 and not fans["fanless"] and fans["power_w"] == 63.0


class _Resp:
    def __init__(self, text="", payload=None):
        self.text = text
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None


def test_scrape_success_and_fallback(monkeypatch):
    monkeypatch.setattr(enrichment, "_fetch", lambda url, timeout=20, **kw: _Resp(SPEC_HTML))
    scraped = enrichment.scrape_model_specs()
    with_url = scraped[scraped["source_url"].notna()]
    assert (with_url["enrichment_source"] == "scraped").all()
    assert (scraped.loc[scraped["source_url"].isna(), "enrichment_source"] == "estimate_discontinued").all()

    def boom(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(enrichment, "_fetch", boom)
    fallback = enrichment.scrape_model_specs()
    assert set(fallback["enrichment_source"]) <= {"fallback_snapshot", "estimate_discontinued"}
    weather = enrichment.weather_reference(date(2025, 7, 1), date(2025, 7, 31))
    assert len(weather) == 31 and (weather["enrichment_source"] == "fallback_snapshot").all()


def test_fetch_weather_parses_api(monkeypatch):
    payload = {"daily": {"time": ["2025-07-01", "2025-07-02"], "temperature_2m_max": [30.1, 25.0], "temperature_2m_min": [18.0, 15.0],
                         "precipitation_sum": [12.0, 0.0], "wind_gusts_10m_max": [60.0, 20.0], "weather_code": [95, 3]}}
    monkeypatch.setattr(enrichment, "_fetch", lambda url, timeout=60, params=None: _Resp(payload=payload))
    weather = enrichment.fetch_weather(date(2025, 7, 1), date(2025, 7, 2))
    assert weather["thunderstorm"].tolist() == [True, False] and weather["temp_max_c"].iloc[0] == 30.1


def test_fetch_retries(monkeypatch):
    import requests

    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 2:
            raise requests.ConnectionError("reset")
        return _Resp("ok")

    monkeypatch.setattr(enrichment.requests, "get", flaky)
    monkeypatch.setattr(enrichment.time, "sleep", lambda s: None)
    assert enrichment._fetch("http://x", 1).text == "ok" and calls["n"] == 2


def test_build_layers_contract(layers, raw):
    from src import etl_pipeline

    enriched = layers["enriched"]
    assert list(enriched.columns) == etl_pipeline.ENRICHED_COLUMNS
    assert list(layers["features"].columns) == etl_pipeline.FEATURES_LAYER_COLUMNS
    assert np.isfinite(enriched[FEATURE_COLUMNS].to_numpy(dtype=float)).all()
    assert len(layers["cleaned"]) < len(raw["telemetry_HIST"]) + len(raw["telemetry_OPS"])  # duplicates removed
    dictionary = layers["metric_dictionary"].set_index("metric")
    assert set(dictionary.index) == set(METRICS)
    assert "collinear" in dictionary.loc["temp_c", "selection_note"]
    assert set(layers["cleaning_log"]["table_name"]) == {"device_inventory", "failure_tickets", "switch_telemetry"}


def test_export_local(layers, tmp_path, monkeypatch):
    from src import etl_pipeline

    monkeypatch.setattr(etl_pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(etl_pipeline, "save_reference_stats", lambda stats: None)
    out = etl_pipeline.export_local(layers)
    assert out.exists() and (tmp_path / "failure_tickets.csv").exists() and (tmp_path / "weather.csv").exists()
    assert len(pd.read_parquet(out)) == len(layers["enriched"])


def test_file_metadata(tmp_path):
    from src.etl_pipeline import file_metadata

    path = tmp_path / "f.csv"
    path.write_text("a,b\n1,2\n3,4\n\n")
    meta = file_metadata(path)
    assert meta["row_count"] == 2 and len(meta["file_md5"]) == 32 and meta["source_file"] == "f.csv"


def test_simulator_failure_mechanisms():
    from src.data.simulator import simulate_fleet

    data = simulate_fleet(n_sites=25, seed=3)
    tickets, tel = data["tickets"], data["telemetry"]
    assert set(tickets["true_mode"]) <= {"psu", "thermal", "port_surge", "optics", "sudden"}
    assert tel.duplicated(["device_id", "obs_date"]).sum() == 0
    assert tel["obs_date"].min() == date(2025, 1, 1) or str(tel["obs_date"].min()) == "2025-01-01"
