"""ETL: raw TXT -> PostgreSQL layers RAW -> CLEANED -> FEATURES -> ENRICHED -> FEATURE STORE -> MART.

Run: python -m src.etl_pipeline [--skip-db]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.columns import (
    BASE_SENSORS,
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    REFERENCE_COLUMNS,
    SELECTION_DROPPED,
    SENSOR_COLUMNS_USEFUL,
    SENSOR_DICTIONARY,
    SENSORS_DROP,
    TARGET_COLUMN,
)
from src.data.download import RUL_NAME, TEST_NAME, TRAIN_NAME, ensure_cmapss_files
from src.data.features import (
    CleaningLog,
    clean_dataframe,
    compute_reference_stats,
    engineer_features,
    load_raw_txt,
    load_rul_truth,
    save_reference_stats,
)
from src.data.quality import profile_dataframe
from src.utils.config import PROJECT_ROOT
from src.utils.db import apply_schema, get_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etl")

DATASET = "FD001"
# Operating fleet: truncated trajectories of test_FD001, replayed to Kafka as live telemetry.
OPS_DATASET = "FD001_OPS"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURES_LAYER_COLUMNS = (
    ["dataset", "unit_id", "cycle", "rul", TARGET_COLUMN, "op_setting_1", "op_setting_2"]
    + SENSOR_COLUMNS_USEFUL
    + [c for c in FEATURE_COLUMNS if c not in BASE_SENSORS and not c.endswith("_health_index")]
)
ENRICHED_COLUMNS = ["dataset", "unit_id", "cycle", "rul", TARGET_COLUMN] + FEATURE_COLUMNS + REFERENCE_COLUMNS


def file_metadata(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "source_file": path.name,
        "file_md5": hashlib.md5(data).hexdigest(),
        "file_size_bytes": len(data),
        "row_count": sum(1 for line in data.splitlines() if line.strip()),
    }


def _to_sql(df: pd.DataFrame, table: str, schema: str, engine: Engine) -> None:
    df.to_sql(table, engine, schema=schema, if_exists="append", index=False, method="multi", chunksize=1000)


def _register_batch(engine: Engine, meta: dict) -> tuple[int, bool]:
    """Returns (batch_id, is_new). A file with an already loaded checksum is not loaded again."""
    with engine.begin() as conn:
        existing = conn.execute(
            text("SELECT batch_id FROM raw.load_batches WHERE file_md5 = :md5"), {"md5": meta["file_md5"]}
        ).scalar()
        if existing is not None:
            logger.info("RAW: file %s (md5=%s) already loaded as batch %s", meta["source_file"], meta["file_md5"], existing)
            return int(existing), False
        batch_id = conn.execute(
            text(
                """
                INSERT INTO raw.load_batches (source_system, source_file, file_md5, file_size_bytes, row_count)
                VALUES ('NASA PCoE C-MAPSS', :source_file, :file_md5, :file_size_bytes, :row_count)
                RETURNING batch_id
                """
            ),
            meta,
        ).scalar()
    return int(batch_id), True


def load_raw_layer(engine: Engine, raw: pd.DataFrame, meta: dict, dataset: str = DATASET) -> int:
    """Append-only load of sensor readings."""
    batch_id, is_new = _register_batch(engine, meta)
    if is_new:
        frame = raw[RAW_COLUMNS].copy()
        frame.insert(0, "dataset", dataset)
        frame.insert(0, "batch_id", batch_id)
        _to_sql(frame, "sensor_readings", "raw", engine)
        logger.info("RAW: %s batch %s, %s rows", dataset, batch_id, len(frame))
    return batch_id


def load_rul_truth_layer(engine: Engine, truth: pd.DataFrame, meta: dict, dataset: str = OPS_DATASET) -> int:
    batch_id, is_new = _register_batch(engine, meta)
    if is_new:
        frame = truth.copy()
        frame.insert(0, "dataset", dataset)
        frame.insert(0, "batch_id", batch_id)
        _to_sql(frame, "rul_ground_truth", "raw", engine)
        logger.info("RAW: RUL ground truth batch %s, %s units", batch_id, len(frame))
    return batch_id


def read_raw_batch(engine: Engine, batch_id: int) -> pd.DataFrame:
    cols = ", ".join(RAW_COLUMNS)
    return pd.read_sql(
        text(f"SELECT {cols} FROM raw.sensor_readings WHERE batch_id = :b ORDER BY unit_id, cycle"),
        engine,
        params={"b": batch_id},
    )


def sensor_dictionary_frame(reference: dict) -> pd.DataFrame:
    rows = []
    for sensor, meta in SENSOR_DICTIONARY.items():
        if sensor in SENSORS_DROP:
            note = "dropped in cleaned layer: constant in FD001"
        elif sensor in SELECTION_DROPPED:
            note = f"dropped in enriched layer: {SELECTION_DROPPED[sensor]}"
        else:
            note = "selected"
        rows.append(
            {
                "sensor": sensor,
                **meta,
                "healthy_mean": reference.get(sensor, {}).get("mean"),
                "healthy_std": reference.get(sensor, {}).get("std"),
                "selected": sensor in BASE_SENSORS,
                "selection_note": note,
            }
        )
    return pd.DataFrame(rows)


def build_layers(raw: pd.DataFrame, dataset: str = DATASET) -> dict[str, object]:
    """Pure-pandas transformation of all layers (shared by DB and --skip-db modes)."""
    from src.feature_store.enrichment import scrape_dataset_reference

    log = CleaningLog()
    cleaned = clean_dataframe(raw, log)
    quality = pd.DataFrame(
        [
            {"layer": "raw", **profile_dataframe(raw)},
            {"layer": "cleaned", **profile_dataframe(cleaned)},
        ]
    )
    reference = compute_reference_stats(cleaned)
    feats = engineer_features(cleaned.drop(columns=["is_outlier"]), reference=reference)
    feats.insert(0, "dataset", dataset)

    reference_df = scrape_dataset_reference()
    enriched = feats.merge(reference_df[["dataset", *REFERENCE_COLUMNS]], on="dataset", how="left")
    logger.info(
        "Layers: raw=%s cleaned=%s features=%s positive_rate=%.3f enrichment=%s",
        len(raw),
        len(cleaned),
        len(feats),
        feats[TARGET_COLUMN].mean(),
        reference_df["enrichment_source"].iloc[0],
    )
    return {
        "cleaned": cleaned,
        "cleaning_log": log.to_frame(),
        "quality": quality,
        "reference": reference,
        "features": feats[FEATURES_LAYER_COLUMNS],
        "enriched": enriched[ENRICHED_COLUMNS],
        "dataset_reference": reference_df,
        "sensor_dictionary": sensor_dictionary_frame(reference),
    }


def export_local(layers: dict) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    enriched: pd.DataFrame = layers["enriched"]
    enriched.to_csv(PROCESSED_DIR / "engine_features.csv", index=False)
    layers["cleaning_log"].to_csv(PROCESSED_DIR / "cleaning_log.csv", index=False)
    layers["quality"].to_csv(PROCESSED_DIR / "quality_report.csv", index=False)
    layers["sensor_dictionary"].to_csv(PROCESSED_DIR / "sensor_dictionary.csv", index=False)
    layers["dataset_reference"].to_csv(PROCESSED_DIR / "dataset_reference.csv", index=False)
    save_reference_stats(layers["reference"])
    out = PROCESSED_DIR / "engine_features.parquet"
    try:
        enriched.to_parquet(out, index=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Parquet export skipped (%s); CSV only", exc)
        out = PROCESSED_DIR / "engine_features.csv"
    logger.info("Exported layers to %s", PROCESSED_DIR)
    return out


def write_db_layers(engine: Engine, layers: dict, batch_id: int, run_id: str, dataset: str = DATASET) -> None:
    cleaned = layers["cleaned"].copy()
    cleaned.insert(0, "dataset", dataset)
    cleaned["source_batch_id"] = batch_id
    _to_sql(cleaned, "sensor_readings", "cleaned", engine)

    log = layers["cleaning_log"].copy()
    log.insert(0, "run_id", run_id)
    _to_sql(log, "cleaning_log", "cleaned", engine)
    quality = layers["quality"].copy()
    quality.insert(0, "run_id", run_id)
    _to_sql(quality, "quality_report", "cleaned", engine)

    _to_sql(layers["features"], "engine_features", "features", engine)
    _to_sql(layers["dataset_reference"], "dataset_reference", "enriched", engine)
    _to_sql(layers["sensor_dictionary"], "sensor_dictionary", "enriched", engine)
    _to_sql(layers["enriched"], "engine_features", "enriched", engine)
    logger.info("DB layers written: cleaned=%s features=%s enriched=%s", len(cleaned), len(layers["features"]), len(layers["enriched"]))


def run_etl(skip_db: bool = False, dataset: str = DATASET) -> pd.DataFrame:
    files = ensure_cmapss_files()
    path = files[TRAIN_NAME]
    meta = file_metadata(path)
    raw = load_raw_txt(path)

    if skip_db:
        layers = build_layers(raw, dataset)
        export_local(layers)
        logger.warning("skip_db=True: layers written only to data/processed")
        return layers["enriched"]

    from src.feature_store.offline import OfflineFeatureStore

    engine = get_engine()
    apply_schema(engine)
    batch_id = load_raw_layer(engine, raw, meta, dataset)
    load_raw_layer(engine, load_raw_txt(files[TEST_NAME]), file_metadata(files[TEST_NAME]), OPS_DATASET)
    load_rul_truth_layer(engine, load_rul_truth(files[RUL_NAME]), file_metadata(files[RUL_NAME]))
    layers = build_layers(read_raw_batch(engine, batch_id), dataset)
    export_local(layers)

    run_id = f"{pd.Timestamp.now('UTC'):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    write_db_layers(engine, layers, batch_id, run_id, dataset)

    store = OfflineFeatureStore(engine)
    store.register_features()
    store.backfill(dataset)
    with engine.begin() as conn:
        conn.execute(text("SELECT mart.refresh_all()"))
    logger.info("ETL run %s finished (raw batch %s)", run_id, batch_id)
    return layers["enriched"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PdM ETL pipeline")
    parser.add_argument("--skip-db", action="store_true", help="Only build local files in data/processed")
    args = parser.parse_args()
    run_etl(skip_db=args.skip_db)


if __name__ == "__main__":
    main()
