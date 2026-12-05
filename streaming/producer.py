"""Kafka producer: publish feature rows from DB / CSV with retries."""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import pandas as pd

from src.utils.config import PROJECT_ROOT, settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("producer")


def _load_rows(limit: int | None = 200) -> list[dict[str, Any]]:
    csv_path = PROJECT_ROOT / "data" / "processed" / "engine_features.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        from src.etl_pipeline import run_etl

        df = run_etl(skip_db=True)
    if limit:
        # sample end-of-life heavy rows + random healthy
        df = pd.concat(
            [
                df[df["will_fail_within_7"] == 1].head(limit // 2),
                df[df["will_fail_within_7"] == 0].head(limit // 2),
            ]
        )
    rows = []
    for _, r in df.iterrows():
        entity_id = f"{r.get('dataset', 'FD001')}:{int(r['unit_id'])}"
        payload = r.dropna().to_dict()
        payload["entity_id"] = entity_id
        # cast numpy types
        clean = {k: (float(v) if hasattr(v, "item") else v) for k, v in payload.items()}
        rows.append(clean)
    return rows


def publish(bootstrap: str | None = None, topic: str | None = None, limit: int = 200, retries: int = 5) -> int:
    from confluent_kafka import Producer

    bootstrap = bootstrap or settings.kafka_bootstrap_servers
    topic = topic or settings.kafka_topic
    producer = Producer(
        {
            "bootstrap.servers": bootstrap,
            "acks": "all",
            "retries": retries,
            "linger.ms": 20,
            "enable.idempotence": True,
        }
    )
    rows = _load_rows(limit=limit)
    delivered = 0

    def ack(err, msg):
        nonlocal delivered
        if err is not None:
            logger.error("Delivery failed: %s", err)
        else:
            delivered += 1

    for row in rows:
        key = str(row["entity_id"]).encode("utf-8")
        value = json.dumps(row).encode("utf-8")
        # async produce with poll
        while True:
            try:
                producer.produce(topic, key=key, value=value, on_delivery=ack)
                break
            except BufferError:
                producer.poll(0.5)
        producer.poll(0)
    producer.flush(30)
    logger.info("Published %s/%s messages to %s", delivered, len(rows), topic)
    return delivered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--sleep", type=float, default=5.0)
    args = parser.parse_args()
    while True:
        publish(limit=args.limit)
        if not args.loop:
            break
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
