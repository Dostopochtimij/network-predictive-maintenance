"""Materialize offline feature store entities into Redis."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_store.offline import OfflineFeatureStore
from src.feature_store.online import OnlineFeatureStore

logging.basicConfig(level=logging.INFO)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    offline = OfflineFeatureStore()
    online = OnlineFeatureStore()
    import pandas as pd
    from sqlalchemy import text

    df = pd.read_sql(
        text("SELECT DISTINCT entity_id FROM feature_store.offline_features ORDER BY entity_id LIMIT :lim"),
        offline.engine,
        params={"lim": args.limit},
    )
    n = online.materialize_from_offline(df["entity_id"].tolist(), offline=offline)
    print(f"materialized={n}")


if __name__ == "__main__":
    main()
