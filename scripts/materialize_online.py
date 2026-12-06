"""Materialize the latest offline feature vectors, the reading history, device attributes and
the weather into Redis (state of the fleet at the end of the batch period)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_store.online import OnlineFeatureStore  # noqa: E402
from src.utils.db import get_engine  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Offline (PostgreSQL) -> online (Redis) materialization")
    parser.add_argument("--entities", nargs="*", help="entity ids, e.g. SW-0017 (default: all)")
    args = parser.parse_args()
    n = OnlineFeatureStore().materialize_from_offline(get_engine(), entity_ids=args.entities)
    print(f"materialized={n}")


if __name__ == "__main__":
    main()
