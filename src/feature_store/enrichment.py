"""Web scraping enrichment related to NASA C-MAPSS / turbofan domain."""

from __future__ import annotations

import logging
from typing import Any

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DEFAULT_META = {
    "dataset_source": "NASA C-MAPSS Prognostics Data Repository",
    "sensor_domain_note": (
        "Commercial modular aero-propulsion system simulation (C-MAPSS); "
        "sensors cover temperatures, pressures and speeds of turbofan subsystems."
    ),
    "enrichment_url": "https://www.nasa.gov/intelligent-systems-division/",
}


def scrape_dataset_metadata(timeout: int = 15) -> dict[str, Any]:
    """Scrape a short domain note from a public NASA page; fall back to defaults."""
    url = "https://www.nasa.gov/intelligent-systems-division/"
    meta = dict(DEFAULT_META)
    meta["enrichment_url"] = url
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "pdm-final-task/1.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        title = (soup.title.string or "").strip() if soup.title else ""
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if len(p) > 60]
        snippet = paragraphs[0][:400] if paragraphs else meta["sensor_domain_note"]
        if title:
            meta["dataset_source"] = f"NASA C-MAPSS / page title: {title[:120]}"
        meta["sensor_domain_note"] = snippet
        logger.info("Enrichment scraped from %s", url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scrape failed (%s); using defaults", exc)
    return meta
