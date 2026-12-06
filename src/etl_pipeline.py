"""ETL: raw CSV -> PostgreSQL layers RAW -> CLEANED -> FEATURES -> ENRICHED -> FEATURE STORE -> MART.

Datasets: HIST = telemetry of 2025 (training), OPS = January 2026 (operating period, replayed
to Kafka as live telemetry and used for the out-of-time check).

Run: python -m src.etl_pipeline [--skip-db] [--regenerate]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.catalog import MODEL_CATALOG
from src.data.columns import (
    FEATURE_COLUMNS,
    LABEL_COLUMNS,
    LONG_FEATURES,
    METRIC_DICTIONARY,
    METRICS,
    ROLLING_FEATURES,
    SELECTION_DROPPED,
    STATIC_FEATURES,
    TARGET_COLUMN,
    entity_id_for,
)
from src.data.features import (
    CleaningLog,
    add_health_indices,
    add_labels,
    clean_inventory,
    clean_telemetry,
    clean_tickets,
    compute_feature_reference,
    compute_features,
    device_attributes,
    save_reference_stats,
)
from src.data.quality import profile_dataframe
from src.data.simulator import HIST_END, OPS_END, START, ensure_raw_files
from src.utils.config import PROJECT_ROOT
from src.utils.db import apply_schema, get_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etl")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASETS = {"HIST": HIST_END, "OPS": OPS_END}
SOURCES = {"inventory": "NetBox inventory export", "telemetry": "SNMP poller (Zabbix export)", "tickets": "Service desk"}

FEATURES_LAYER_COLUMNS = (
    ["dataset", "device_id", "obs_date", "day_no", *LABEL_COLUMNS, "model", "site_type", *METRICS, "uptime_days_log"]
    + ROLLING_FEATURES + LONG_FEATURES + STATIC_FEATURES
)
ENRICHED_COLUMNS = (
    ["dataset", "entity_id", "device_id", "obs_date", *LABEL_COLUMNS, "model", "site_type", "spec_temp_max_c", *METRICS]
    + [c for c in FEATURE_COLUMNS if c not in METRICS]
)
RAW_INVENTORY_COLUMNS = [
    "device_id", "hostname", "site_id", "model", "site_type", "install_date", "decommission_date",
    "uplink_type", "ring_member", "has_ups", "grounding_ok", "outdoor_links", "replaced_device_id",
]
RAW_TELEMETRY_COLUMNS = ["device_id", "obs_date", "firmware", *METRICS]
RAW_TICKET_COLUMNS = ["ticket_id", "device_id", "hostname", "failure_date", "failure_mode", "action", "description"]


def file_metadata(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "source_file": path.name,
        "file_md5": hashlib.md5(data).hexdigest(),
        "file_size_bytes": len(data),
        "row_count": max(0, sum(1 for line in data.splitlines() if line.strip()) - 1),
    }


def _copy_insert(table, conn, keys, data_iter) -> None:
    """pandas.to_sql method: bulk load through COPY ... FROM STDIN (CSV)."""
    buf = io.StringIO()
    csv.writer(buf).writerows(data_iter)
    buf.seek(0)
    cols = ", ".join(f'"{k}"' for k in keys)
    name = f"{table.schema}.{table.name}" if table.schema else table.name
    with conn.connection.cursor() as cur:
        cur.copy_expert(f"COPY {name} ({cols}) FROM STDIN WITH CSV", buf)


def _to_sql(df: pd.DataFrame, table: str, schema: str, engine: Engine) -> None:
    frame = df.astype(object).where(df.notna(), None)
    frame.to_sql(table, engine, schema=schema, if_exists="append", index=False, method=_copy_insert, chunksize=50_000)


def _register_batch(engine: Engine, source_system: str, meta: dict) -> tuple[int, bool]:
    """Returns (batch_id, is_new). A file with an already loaded checksum is not loaded again."""
    with engine.begin() as conn:
        existing = conn.execute(text("SELECT batch_id FROM raw.load_batches WHERE file_md5 = :md5"), {"md5": meta["file_md5"]}).scalar()
        if existing is not None:
            logger.info("RAW: %s (md5=%s) already loaded as batch %s", meta["source_file"], meta["file_md5"], existing)
            return int(existing), False
        batch_id = conn.execute(
            text(
                """
                INSERT INTO raw.load_batches (source_system, source_file, file_md5, file_size_bytes, row_count)
                VALUES (:source_system, :source_file, :file_md5, :file_size_bytes, :row_count)
                RETURNING batch_id
                """
            ),
            {"source_system": source_system, **meta},
        ).scalar()
    return int(batch_id), True


def read_raw_file(kind: str, path: Path) -> pd.DataFrame:
    if kind == "inventory":
        df = pd.read_csv(path)
        for col in ("install_date", "decommission_date"):
            df[col] = pd.to_datetime(df[col]).dt.date
        df["replaced_device_id"] = df["replaced_device_id"].astype("Int64")
        return df[RAW_INVENTORY_COLUMNS]
    if kind == "telemetry":
        df = pd.read_csv(path, dtype={"firmware": str})
        df["obs_date"] = pd.to_datetime(df["obs_date"]).dt.date
        return df[RAW_TELEMETRY_COLUMNS]
    df = pd.read_csv(path)
    df["failure_date"] = pd.to_datetime(df["failure_date"]).dt.date
    return df[RAW_TICKET_COLUMNS]


RAW_TABLES = {"inventory": "device_inventory", "telemetry": "switch_telemetry", "tickets": "failure_tickets"}


def load_raw(engine: Engine, kind: str, path: Path, dataset: str | None = None) -> int:
    """Append-only load of one source file into the RAW layer."""
    batch_id, is_new = _register_batch(engine, SOURCES[kind], file_metadata(path))
    if is_new:
        frame = read_raw_file(kind, path)
        if dataset is not None:
            frame.insert(0, "dataset", dataset)
        frame.insert(0, "batch_id", batch_id)
        _to_sql(frame, RAW_TABLES[kind], "raw", engine)
        logger.info("RAW: %s %s batch %s, %s rows", kind, dataset or "", batch_id, len(frame))
    return batch_id


def read_raw_batch(engine: Engine, kind: str, batch_id: int) -> pd.DataFrame:
    cols = {"inventory": RAW_INVENTORY_COLUMNS, "telemetry": RAW_TELEMETRY_COLUMNS, "tickets": RAW_TICKET_COLUMNS}[kind]
    df = pd.read_sql(
        text(f"SELECT {', '.join(cols)} FROM raw.{RAW_TABLES[kind]} WHERE batch_id = :b ORDER BY id"),
        engine,
        params={"b": batch_id},
    )
    for col in ("obs_date", "install_date", "decommission_date", "failure_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col]).dt.date
    return df


def metric_dictionary_frame(reference: dict) -> pd.DataFrame:
    rows = []
    for metric, meta in METRIC_DICTIONARY.items():
        lo, hi = meta["range"]
        rows.append(
            {
                "metric": metric,
                "description": meta["description"],
                "unit": meta["unit"],
                "subsystem": meta["subsystem"],
                "kind": meta["kind"],
                "source": meta["source"],
                "valid_min": lo,
                "valid_max": hi,
                "fleet_median": reference["metrics_fleet"].get(metric),
                "selected": metric in FEATURE_COLUMNS,
                "selection_note": SELECTION_DROPPED.get(metric, "selected" if metric in FEATURE_COLUMNS else "used in windows/indices"),
            }
        )
    return pd.DataFrame(rows)


def build_layers(raw: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Pure-pandas transformation of all layers (shared by DB and --skip-db modes).

    raw: inventory, telemetry_HIST, telemetry_OPS, tickets_HIST, tickets_OPS.
    """
    from src.feature_store.enrichment import scrape_model_specs, weather_reference

    log = CleaningLog()
    inventory = clean_inventory(raw["inventory"], log)
    tickets = pd.concat(
        [clean_tickets(raw[f"tickets_{ds}"], log).assign(dataset=ds) for ds in DATASETS], ignore_index=True
    )
    cleaned_hist, reference = clean_telemetry(raw["telemetry_HIST"], inventory, log)
    cleaned_ops, _ = clean_telemetry(raw["telemetry_OPS"], inventory, CleaningLog(), reference=reference)
    cleaned = pd.concat([cleaned_hist.assign(dataset="HIST"), cleaned_ops.assign(dataset="OPS")], ignore_index=True)

    quality = pd.DataFrame(
        [
            {"layer": "raw_hist", **profile_dataframe(raw["telemetry_HIST"], HIST_END)},
            {"layer": "cleaned_hist", **profile_dataframe(cleaned_hist, HIST_END)},
            {"layer": "raw_ops", **profile_dataframe(raw["telemetry_OPS"], OPS_END)},
            {"layer": "cleaned_ops", **profile_dataframe(cleaned_ops, OPS_END)},
        ]
    )

    specs = scrape_model_specs()
    weather = weather_reference(START, OPS_END)
    devices = device_attributes(inventory, specs)
    feats = compute_features(cleaned, devices, weather, reference)
    reference["features"] = compute_feature_reference(feats[feats["dataset"] == "HIST"])
    feats = add_health_indices(feats, reference)

    labelled = []
    for ds, period_end in DATASETS.items():
        part = feats[feats["dataset"] == ds]
        known_tickets = tickets[tickets["failure_date"] <= period_end]
        labelled.append(add_labels(part, known_tickets, period_end))
    feats = pd.concat(labelled, ignore_index=True)
    feats["entity_id"] = feats["device_id"].map(entity_id_for)
    feats[TARGET_COLUMN] = feats[TARGET_COLUMN].astype("Int64")

    hist = feats[feats["dataset"] == "HIST"]
    logger.info(
        "Layers: raw=%s cleaned=%s features=%s known=%s positive_rate=%.4f specs=%s weather=%s",
        len(raw["telemetry_HIST"]) + len(raw["telemetry_OPS"]),
        len(cleaned),
        len(feats),
        int((hist["label_status"] == "known").sum()),
        hist.loc[hist["label_status"] == "known", TARGET_COLUMN].astype(float).mean(),
        specs["enrichment_source"].value_counts().to_dict(),
        weather["enrichment_source"].iloc[0],
    )
    return {
        "inventory": inventory,
        "tickets": tickets,
        "cleaned": cleaned,
        "cleaning_log": log.to_frame(),
        "quality": quality,
        "reference": reference,
        "specs": specs,
        "weather": weather,
        "features": feats[FEATURES_LAYER_COLUMNS],
        "enriched": feats[ENRICHED_COLUMNS],
        "metric_dictionary": metric_dictionary_frame(reference),
    }


def export_local(layers: dict) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("cleaning_log", "quality", "specs", "weather", "metric_dictionary"):
        layers[name].to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    layers["tickets"].to_csv(PROCESSED_DIR / "failure_tickets.csv", index=False)
    layers["inventory"].to_csv(PROCESSED_DIR / "device_inventory.csv", index=False)
    save_reference_stats(layers["reference"])
    out = PROCESSED_DIR / "device_features.parquet"
    layers["enriched"].to_parquet(out, index=False)
    logger.info("Exported layers to %s", PROCESSED_DIR)
    return out


def write_db_layers(engine: Engine, layers: dict, batch_ids: dict[str, int], run_id: str) -> None:
    _to_sql(layers["inventory"], "device_inventory", "cleaned", engine)
    cleaned = layers["cleaned"].copy()
    cleaned["source_batch_id"] = cleaned["dataset"].map({ds: batch_ids[f"telemetry_{ds}"] for ds in DATASETS})
    _to_sql(cleaned, "switch_telemetry", "cleaned", engine)
    _to_sql(layers["tickets"], "failure_tickets", "cleaned", engine)

    log = layers["cleaning_log"].copy()
    log.insert(0, "run_id", run_id)
    _to_sql(log, "cleaning_log", "cleaned", engine)
    quality = layers["quality"].copy()
    quality.insert(0, "run_id", run_id)
    _to_sql(quality, "quality_report", "cleaned", engine)

    _to_sql(layers["features"], "device_daily", "features", engine)
    _to_sql(layers["specs"], "model_specs", "enriched", engine)
    _to_sql(layers["weather"], "weather_daily", "enriched", engine)
    _to_sql(layers["metric_dictionary"], "metric_dictionary", "enriched", engine)
    _to_sql(layers["enriched"], "device_daily", "enriched", engine)
    logger.info("DB layers written: cleaned=%s features=%s enriched=%s", len(cleaned), len(layers["features"]), len(layers["enriched"]))


def run_etl(skip_db: bool = False, regenerate: bool = False) -> pd.DataFrame:
    paths = ensure_raw_files(force=regenerate)
    if skip_db:
        raw = {"inventory": read_raw_file("inventory", paths["inventory"])}
        for ds in DATASETS:
            raw[f"telemetry_{ds}"] = read_raw_file("telemetry", paths[f"telemetry_{ds}"])
            raw[f"tickets_{ds}"] = read_raw_file("tickets", paths[f"tickets_{ds}"])
        layers = build_layers(raw)
        export_local(layers)
        logger.warning("skip_db=True: layers written only to data/processed")
        return layers["enriched"]

    from src.feature_store.offline import OfflineFeatureStore

    engine = get_engine()
    apply_schema(engine)
    batch_ids = {"inventory": load_raw(engine, "inventory", paths["inventory"])}
    for ds in DATASETS:
        batch_ids[f"telemetry_{ds}"] = load_raw(engine, "telemetry", paths[f"telemetry_{ds}"], ds)
        batch_ids[f"tickets_{ds}"] = load_raw(engine, "tickets", paths[f"tickets_{ds}"], ds)
    raw = {key: read_raw_batch(engine, key.split("_")[0], batch_id) for key, batch_id in batch_ids.items()}
    layers = build_layers(raw)
    export_local(layers)

    run_id = f"{pd.Timestamp.now('UTC'):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    write_db_layers(engine, layers, batch_ids, run_id)

    store = OfflineFeatureStore(engine)
    store.register_features()
    store.backfill()
    with engine.begin() as conn:
        conn.execute(text("SELECT mart.refresh_all()"))
    logger.info("ETL run %s finished (raw batches %s)", run_id, batch_ids)
    return layers["enriched"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the switch fleet ETL pipeline")
    parser.add_argument("--skip-db", action="store_true", help="only build local files in data/processed")
    parser.add_argument("--regenerate", action="store_true", help="regenerate the synthetic raw files")
    args = parser.parse_args()
    run_etl(skip_db=args.skip_db, regenerate=args.regenerate)


if __name__ == "__main__":
    main()
