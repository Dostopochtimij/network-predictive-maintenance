"""Switch model catalog and reference data shared by the simulator, ETL and enrichment.

`MODEL_CATALOG` is the snapshot of vendor specifications. Values marked `vendor_site` were
scraped from the vendor product pages (see `src.feature_store.enrichment`); DES-3052 and
DES-1100-24 are discontinued and absent from dlink.ru, their values are engineering
estimates (`estimate_discontinued`). `temp_sensor` is a property of our SNMP monitoring
template (the temperature OID is not polled for these models), not of the vendor sheet.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.config import PROJECT_ROOT

REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
WEATHER_SNAPSHOT = REFERENCE_DIR / "weather_daily.csv"
SPECS_SNAPSHOT = REFERENCE_DIR / "model_specs.csv"

# Moscow: weather for the fleet region (Open-Meteo historical forecast API).
LATITUDE, LONGITUDE, REGION = 55.75, 37.62, "Москва"
THUNDERSTORM_CODES = (95, 96, 99)

MODEL_CATALOG: dict[str, dict] = {
    "DES-3200-28": {
        "vendor": "D-Link", "url": "https://www.dlink.ru/ru/products/1/1587.html",
        "ports": 24, "port_speed": "FE", "sfp_slots": 4, "fanless": True,
        "spec_temp_min_c": 0, "spec_temp_max_c": 50, "mtbf_hours": 668867, "power_w": 13.6,
        "cable_diag": True, "ddm": True, "temp_sensor": True, "role": "access", "spec_source": "vendor_site",
    },
    "DES-1210-28/ME": {
        "vendor": "D-Link", "url": "https://www.dlink.ru/ru/products/1/2505.html",
        "ports": 24, "port_speed": "FE", "sfp_slots": 4, "fanless": True,
        "spec_temp_min_c": -5, "spec_temp_max_c": 55, "mtbf_hours": 424757, "power_w": 15.5,
        "cable_diag": True, "ddm": True, "temp_sensor": True, "role": "access", "spec_source": "vendor_site",
    },
    "DES-1228/ME": {
        "vendor": "D-Link", "url": "https://www.dlink.ru/ru/products/1/1281.html",
        "ports": 24, "port_speed": "FE", "sfp_slots": 4, "fanless": True,
        "spec_temp_min_c": 0, "spec_temp_max_c": 40, "mtbf_hours": 701661, "power_w": 14.2,
        "cable_diag": True, "ddm": False, "temp_sensor": False, "role": "access", "spec_source": "vendor_site",
    },
    "DES-3052": {
        "vendor": "D-Link", "url": None,
        "ports": 48, "port_speed": "FE", "sfp_slots": 2, "fanless": False,
        "spec_temp_min_c": 0, "spec_temp_max_c": 40, "mtbf_hours": None, "power_w": 30.0,
        "cable_diag": True, "ddm": False, "temp_sensor": True, "role": "access", "spec_source": "estimate_discontinued",
    },
    "DES-1100-24": {
        "vendor": "D-Link", "url": None,
        "ports": 24, "port_speed": "FE", "sfp_slots": 0, "fanless": True,
        "spec_temp_min_c": 0, "spec_temp_max_c": 40, "mtbf_hours": None, "power_w": 10.0,
        "cable_diag": True, "ddm": False, "temp_sensor": False, "role": "access", "spec_source": "estimate_discontinued",
    },
    "T2600G-28TS": {
        "vendor": "TP-Link", "url": "https://www.tp-link.com/en/business-networking/managed-switch/t2600g-28ts/",
        "ports": 24, "port_speed": "GE", "sfp_slots": 4, "fanless": True,
        "spec_temp_min_c": 0, "spec_temp_max_c": 45, "mtbf_hours": None, "power_w": 15.33,
        "cable_diag": True, "ddm": True, "temp_sensor": True, "role": "access", "spec_source": "vendor_site",
    },
    "T2700G-28TQ": {
        "vendor": "TP-Link", "url": "https://www.tp-link.com/en/business-networking/managed-switch/t2700g-28tq/",
        "ports": 24, "port_speed": "GE", "sfp_slots": 8, "fanless": False,
        "spec_temp_min_c": 0, "spec_temp_max_c": 40, "mtbf_hours": None, "power_w": 63.0,
        "cable_diag": True, "ddm": False, "temp_sensor": True, "role": "aggregation", "spec_source": "vendor_site",
    },
}

MODELS = list(MODEL_CATALOG)
SITE_TYPES = ["attic", "stairwell", "basement", "node_room"]
SITE_TYPE_LABELS = {"attic": "чердак", "stairwell": "подъезд/этажный щит", "basement": "подвал", "node_room": "узел связи"}
FAILURE_MODES = ["psu", "thermal", "port_surge", "optics", "sudden"]


def catalog_frame() -> pd.DataFrame:
    return pd.DataFrame([{"model": m, **spec} for m, spec in MODEL_CATALOG.items()])


def load_weather_snapshot(path: Path = WEATHER_SNAPSHOT) -> pd.DataFrame:
    weather = pd.read_csv(path, parse_dates=["date"])
    weather["date"] = weather["date"].dt.date
    return weather
