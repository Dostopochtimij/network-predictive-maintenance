"""Web scraping enrichment: C-MAPSS dataset reference from the data.gov catalog.

The catalog entry describes each sub-dataset (FD001..FD004): number of train/test
trajectories, operating conditions and fault modes. These attributes are joined to the
enriched layer by `dataset` ("reference" enrichment in terms of lesson 70).
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

CATALOG_URL = "https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data"

# Snapshot of the catalog description, used when the site is unreachable (offline runs, CI).
FALLBACK_DESCRIPTION = """
Data Set: FD001
Train trjectories: 100
Test trajectories: 100
Conditions: ONE (Sea Level)
Fault Modes: ONE (HPC Degradation)

Data Set: FD002
Train trjectories: 260
Test trajectories: 259
Conditions: SIX
Fault Modes: ONE (HPC Degradation)

Data Set: FD003
Train trjectories: 100
Test trajectories: 100
Conditions: ONE (Sea Level)
Fault Modes: TWO (HPC Degradation, Fan Degradation)

Data Set: FD004
Train trjectories: 248
Test trajectories: 249
Conditions: SIX
Fault Modes: TWO (HPC Degradation, Fan Degradation)
"""

_WORD_NUMBERS = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6}

_BLOCK_RE = re.compile(
    r"Data Set:\s*(FD\d{3})\s*"
    r"Train tr\w*:\s*(\d+)\s*"
    r"Test tr\w*:\s*(\d+)\s*"
    r"Conditions:\s*([A-Z]+)(?:\s*\(([^)]*)\))?\s*"
    r"Fault Modes:\s*([A-Z]+)(?:\s*\(([^)]*)\))?",
    re.IGNORECASE,
)


def parse_dataset_blocks(text: str) -> list[dict[str, Any]]:
    rows = []
    for m in _BLOCK_RE.finditer(text):
        ds, n_train, n_test, cond_word, cond_detail, fault_word, fault_detail = m.groups()
        n_conditions = _WORD_NUMBERS.get(cond_word.upper())
        rows.append(
            {
                "dataset": ds.upper(),
                "fleet_train_units": int(n_train),
                "fleet_test_units": int(n_test),
                "n_conditions": n_conditions,
                "operating_conditions": cond_detail or f"{n_conditions} regimes",
                "n_fault_modes": _WORD_NUMBERS.get(fault_word.upper()),
                "fault_modes": fault_detail or fault_word,
            }
        )
    return rows


def _catalog_fields(html: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "lxml")
    fields = {}
    for row in soup.select("table tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        if len(cells) >= 2:
            fields[cells[0]] = cells[1]
    return fields


def _fetch(url: str, timeout: int, attempts: int = 3) -> str:
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "pdm-final-task/1.0"})
            resp.raise_for_status()
            return resp.text
        except requests.RequestException:
            if attempt == attempts:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def scrape_dataset_reference(url: str = CATALOG_URL, timeout: int = 20) -> pd.DataFrame:
    """Return one row per sub-dataset with reference attributes and provenance columns."""
    source, publisher, modified = "fallback_snapshot", "PCoE", None
    text = FALLBACK_DESCRIPTION
    try:
        fields = _catalog_fields(_fetch(url, timeout))
        description = fields.get("description", "")
        if parse_dataset_blocks(description):
            text = description
            source = "scraped"
            publisher_match = re.search(r'"name"\s*:\s*"([^"]+)"', fields.get("publisher", ""))
            publisher = publisher_match.group(1) if publisher_match else publisher
            modified = fields.get("modified")
        logger.info("Dataset reference scraped from %s", url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scraping failed (%s); using the stored snapshot", exc)

    df = pd.DataFrame(parse_dataset_blocks(text))
    df["publisher"] = publisher
    df["catalog_modified"] = modified
    df["source_url"] = url
    df["enrichment_source"] = source
    df["scraped_at"] = datetime.now(timezone.utc)
    return df


def scrape_dataset_metadata(timeout: int = 20) -> dict[str, Any]:
    """FD001 reference attributes as a dict (convenience wrapper)."""
    ref = scrape_dataset_reference(timeout=timeout)
    row = ref[ref["dataset"] == "FD001"].iloc[0].to_dict()
    return row
