"""Web enrichment of the switch fleet data (lesson 70, "reference" and "external" enrichment).

1. Vendor specifications: product pages of dlink.ru and tp-link.com are scraped with
   BeautifulSoup (operating temperature, MTBF, power, cooling, cable diagnostics, DDM).
   The operating temperature limit becomes the `temp_margin_c` feature.
2. Weather: daily maximum temperature, wind gusts and thunderstorms for the fleet region
   from the Open-Meteo historical forecast API (thunderstorms drive surge failures of ports).

Both sources fall back to the snapshots in data/reference when the site is unreachable
(offline runs, CI), and every row records where it came from.

Run: python -m src.feature_store.enrichment [--refresh-snapshots]
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.data.catalog import (
    LATITUDE,
    LONGITUDE,
    MODEL_CATALOG,
    REFERENCE_DIR,
    SPECS_SNAPSHOT,
    THUNDERSTORM_CODES,
    WEATHER_SNAPSHOT,
    load_weather_snapshot,
)

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (pdm-final-task enrichment)"
WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
SPEC_FIELDS = ["spec_temp_min_c", "spec_temp_max_c", "mtbf_hours", "power_w", "fanless", "cable_diag", "ddm"]

_PATTERNS = {
    "temp": re.compile(r"(?:Рабочая температура|Operating Temperature)\W{0,20}(?:от\s*)?(-?\d+)\s*[˚°℃C]?\s*(?:до|~|-|to)\s*(-?\d+)", re.I),
    "mtbf": re.compile(r"MTBF\D{0,30}(\d{1,3}(?:[\u00a0 ,.]\d{3})?)(?!\d)", re.I),
    "power": re.compile(r"(?:потребляемая мощность|Power Consumption)\D{0,40}(\d+(?:[.,]\d+)?)\s*(?:Вт|W)", re.I),
    "fans": re.compile(r"Fan Quantity\s*(\d+)", re.I),
    "fanless": re.compile(r"Fan Quantity\s*Fanless|Пассивн|Уровень шума\W{0,10}0\s*д[Бб]", re.I),
    "cable_diag": re.compile(r"Диагностика кабеля|Cable Diagnostics|\bVCT", re.I),
    "ddm": re.compile(r"\bDDM\b", re.I),
}


def _fetch(url: str, timeout: int = 20, attempts: int = 3, params: dict | None = None) -> requests.Response:
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def parse_spec_page(html: str) -> dict[str, Any]:
    """Extract specification fields from the text of a vendor product page."""
    text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
    out: dict[str, Any] = {}
    if m := _PATTERNS["temp"].search(text):
        out["spec_temp_min_c"], out["spec_temp_max_c"] = int(m.group(1)), int(m.group(2))
    if m := _PATTERNS["mtbf"].search(text):
        out["mtbf_hours"] = int(re.sub(r"\D", "", m.group(1)))
    if m := _PATTERNS["power"].search(text):
        out["power_w"] = float(m.group(1).replace(",", "."))
    fans = _PATTERNS["fans"].search(text)
    out["fanless"] = not (fans and int(fans.group(1)) > 0) and bool(_PATTERNS["fanless"].search(text))
    out["cable_diag"] = bool(_PATTERNS["cable_diag"].search(text))
    out["ddm"] = bool(_PATTERNS["ddm"].search(text))
    return out


def scrape_model_specs(timeout: int = 20) -> pd.DataFrame:
    """One row per model: scraped fields where the page is available, catalog snapshot otherwise."""
    rows = []
    scraped_at = datetime.now(timezone.utc)
    for model, spec in MODEL_CATALOG.items():
        row = {"model": model, "vendor": spec["vendor"], "source_url": spec["url"], **{f: spec[f] for f in SPEC_FIELDS}}
        source = spec["spec_source"] if spec["url"] is None else "fallback_snapshot"
        if spec["url"]:
            try:
                parsed = parse_spec_page(_fetch(spec["url"], timeout).text)
                row.update({k: v for k, v in parsed.items() if v is not None})
                source = "scraped"
            except Exception as exc:  # noqa: BLE001 - keep the snapshot for this model
                logger.warning("Spec scraping failed for %s (%s); using the snapshot", model, exc)
        row.update(enrichment_source=source, scraped_at=scraped_at)
        rows.append(row)
    df = pd.DataFrame(rows)
    logger.info("Model specs: %s", df["enrichment_source"].value_counts().to_dict())
    return df


def fetch_weather(start: date, end: date, timeout: int = 60) -> pd.DataFrame:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_gusts_10m_max,weather_code",
        "timezone": "Europe/Moscow",
    }
    daily = _fetch(WEATHER_URL, timeout, params=params).json()["daily"]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]).date,
            "temp_max_c": daily["temperature_2m_max"],
            "temp_min_c": daily["temperature_2m_min"],
            "precip_mm": daily["precipitation_sum"],
            "wind_gust_kmh": daily["wind_gusts_10m_max"],
            "weather_code": daily["weather_code"],
        }
    )
    df["thunderstorm"] = df["weather_code"].isin(THUNDERSTORM_CODES)
    return df


def weather_reference(start: date, end: date, timeout: int = 60) -> pd.DataFrame:
    try:
        df = fetch_weather(start, end, timeout)
        source = "scraped"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Weather API failed (%s); using the snapshot", exc)
        df = load_weather_snapshot()
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        source = "fallback_snapshot"
    df["enrichment_source"] = source
    df["scraped_at"] = datetime.now(timezone.utc)
    logger.info("Weather %s..%s: %s days, %s thunderstorm days (%s)", start, end, len(df), int(df["thunderstorm"].sum()), source)
    return df


def refresh_snapshots(start: date = date(2025, 1, 1), end: date = date(2026, 1, 31)) -> None:
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    fetch_weather(start, end).to_csv(WEATHER_SNAPSHOT, index=False)
    scrape_model_specs().drop(columns="scraped_at").to_csv(SPECS_SNAPSHOT, index=False)
    logger.info("Snapshots written to %s", REFERENCE_DIR)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Scrape vendor specs and weather")
    parser.add_argument("--refresh-snapshots", action="store_true", help="overwrite data/reference snapshots")
    args = parser.parse_args()
    if args.refresh_snapshots:
        refresh_snapshots()
    print(scrape_model_specs().drop(columns="scraped_at").to_string())


if __name__ == "__main__":
    main()
