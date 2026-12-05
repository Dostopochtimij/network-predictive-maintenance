"""ETL: raw CSV/TXT -> PostgreSQL layers (raw, cleaned, features, enriched)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.columns import SENSOR_COLUMNS_USEFUL
from src.data.download import ensure_cmapss_fd001
from src.data.features import clean_dataframe, engineer_features, load_raw_txt
from src.utils.config import PROJECT_ROOT, settings
from src.utils.db import apply_schema, get_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etl")


def _to_sql(df: pd.DataFrame, table: str, schema: str, engine: Engine, if_exists: str = "replace") -> None:
    df.to_sql(table, engine, schema=schema, if_exists=if_exists, index=False, method="multi", chunksize=1000)


def load_raw_layer(engine: Engine, dataset: str = "FD001") -> pd.DataFrame:
    path = ensure_cmapss_fd001()
    df = load_raw_txt(path)
    df.insert(0, "dataset", dataset)
    logger.info("Raw rows: %s", len(df))
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE raw.sensor_readings RESTART IDENTITY CASCADE"))
    # drop id if present; DB serial will fill
    cols = [c for c in df.columns if c != "id"]
    _to_sql(df[cols], "sensor_readings", "raw", engine, if_exists="append")
    return df


def build_cleaned_layer(raw_df: pd.DataFrame, engine: Engine, dataset: str = "FD001") -> pd.DataFrame:
    cleaned = clean_dataframe(raw_df.drop(columns=["dataset"], errors="ignore"))
    cleaned.insert(0, "dataset", dataset)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE cleaned.sensor_readings RESTART IDENTITY CASCADE"))
    _to_sql(cleaned, "sensor_readings", "cleaned", engine, if_exists="append")
    logger.info("Cleaned rows: %s outliers=%s", len(cleaned), int(cleaned["is_outlier"].sum()))
    return cleaned


def build_features_layer(cleaned_df: pd.DataFrame, engine: Engine, dataset: str = "FD001") -> pd.DataFrame:
    base = cleaned_df.drop(columns=["is_outlier", "dataset"], errors="ignore")
    feats = engineer_features(base)
    feats.insert(0, "dataset", dataset)
    # Keep columns matching SQL table
    keep = [
        "dataset",
        "unit_id",
        "cycle",
        "rul",
        "will_fail_within_7",
        "op_setting_1",
        "op_setting_2",
        *SENSOR_COLUMNS_USEFUL,
        "sensor_2_roll_mean_5",
        "sensor_3_roll_mean_5",
        "sensor_4_roll_mean_5",
        "sensor_7_roll_mean_5",
        "sensor_11_roll_mean_5",
        "sensor_12_roll_mean_5",
        "sensor_15_roll_mean_5",
        "sensor_17_roll_mean_5",
        "sensor_2_roll_std_5",
        "sensor_4_roll_std_5",
        "sensor_11_roll_std_5",
        "sensor_2_delta",
        "sensor_4_delta",
        "sensor_11_delta",
        "sensor_15_delta",
    ]
    keep = [c for c in keep if c in feats.columns]
    feats = feats[keep]
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE features.engine_features RESTART IDENTITY CASCADE"))
    _to_sql(feats, "engine_features", "features", engine, if_exists="append")
    logger.info(
        "Features rows: %s positive_rate=%.3f",
        len(feats),
        feats["will_fail_within_7"].mean(),
    )
    return feats


def build_enriched_layer(feats: pd.DataFrame, engine: Engine, enrichment: dict | None = None) -> pd.DataFrame:
    enrichment = enrichment or {
        "dataset_source": "NASA C-MAPSS Prognostics Data Repository",
        "sensor_domain_note": "Turbofan engine sensor suite (temperature, pressure, speed proxies)",
        "enrichment_url": "https://www.nasa.gov/intelligent-systems-division/",
    }
    enriched = feats.copy()
    for k, v in enrichment.items():
        enriched[k] = v
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE enriched.engine_features RESTART IDENTITY CASCADE"))
    _to_sql(enriched, "engine_features", "enriched", engine, if_exists="append")
    logger.info("Enriched rows: %s", len(enriched))
    return enriched


def export_parquet(feats: pd.DataFrame) -> Path:
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "engine_features.csv"
    feats.to_csv(csv_out, index=False)
    parquet_out = out_dir / "engine_features.parquet"
    try:
        feats.to_parquet(parquet_out, index=False)
        logger.info("Exported %s and %s", parquet_out, csv_out)
        return parquet_out
    except Exception as exc:  # noqa: BLE001
        logger.warning("Parquet export skipped (%s); CSV written to %s", exc, csv_out)
        return csv_out


def run_etl(skip_db: bool = False) -> pd.DataFrame:
    path = ensure_cmapss_fd001()
    raw = load_raw_txt(path)
    raw_with_ds = raw.copy()
    raw_with_ds.insert(0, "dataset", "FD001")
    cleaned = clean_dataframe(raw)
    feats = engineer_features(cleaned.drop(columns=["is_outlier"], errors="ignore"))
    feats.insert(0, "dataset", "FD001")
    export_parquet(feats)

    if skip_db:
        logger.warning("skip_db=True: layers written only to parquet/csv")
        return feats

    engine = get_engine()
    apply_schema(engine)
    load_raw_layer(engine)
    cleaned_db = build_cleaned_layer(raw_with_ds, engine)
    feats_db = build_features_layer(cleaned_db, engine)
    from src.feature_store.enrichment import scrape_dataset_metadata

    meta = scrape_dataset_metadata()
    build_enriched_layer(feats_db, engine, enrichment=meta)
    with engine.begin() as conn:
        n = conn.execute(text("SELECT feature_store.backfill_from_features('FD001')")).scalar()
        logger.info("Feature store backfill rows: %s", n)
    return feats_db


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PdM ETL pipeline")
    parser.add_argument("--skip-db", action="store_true", help="Only build local parquet/csv")
    args = parser.parse_args()
    run_etl(skip_db=args.skip_db)


if __name__ == "__main__":
    main()
