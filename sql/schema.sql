-- Predictive Maintenance: logical data layers (lesson 70) in PostgreSQL.
-- RAW and FEATURE_STORE are persistent (append/upsert); CLEANED, FEATURES, ENRICHED are
-- derived and rebuilt by the ETL, so they are re-created on every schema apply.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS feature_store;
CREATE SCHEMA IF NOT EXISTS mart;

-- =====================================================================
-- RAW layer: data "as is", immutable (enforced by triggers in layers.sql)
-- =====================================================================
CREATE TABLE IF NOT EXISTS raw.load_batches (
    batch_id         BIGSERIAL PRIMARY KEY,
    source_system    TEXT        NOT NULL,
    source_file      TEXT        NOT NULL,
    file_md5         CHAR(32)    NOT NULL UNIQUE,
    file_size_bytes  BIGINT      NOT NULL,
    row_count        INTEGER     NOT NULL,
    loaded_by        TEXT        NOT NULL DEFAULT current_user,
    loaded_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw.sensor_readings (
    id            BIGSERIAL PRIMARY KEY,
    batch_id      BIGINT  NOT NULL REFERENCES raw.load_batches (batch_id),
    dataset       TEXT    NOT NULL,
    unit_id       INTEGER NOT NULL,
    cycle         INTEGER NOT NULL,
    op_setting_1  DOUBLE PRECISION,
    op_setting_2  DOUBLE PRECISION,
    op_setting_3  DOUBLE PRECISION,
    sensor_1  DOUBLE PRECISION, sensor_2  DOUBLE PRECISION, sensor_3  DOUBLE PRECISION,
    sensor_4  DOUBLE PRECISION, sensor_5  DOUBLE PRECISION, sensor_6  DOUBLE PRECISION,
    sensor_7  DOUBLE PRECISION, sensor_8  DOUBLE PRECISION, sensor_9  DOUBLE PRECISION,
    sensor_10 DOUBLE PRECISION, sensor_11 DOUBLE PRECISION, sensor_12 DOUBLE PRECISION,
    sensor_13 DOUBLE PRECISION, sensor_14 DOUBLE PRECISION, sensor_15 DOUBLE PRECISION,
    sensor_16 DOUBLE PRECISION, sensor_17 DOUBLE PRECISION, sensor_18 DOUBLE PRECISION,
    sensor_19 DOUBLE PRECISION, sensor_20 DOUBLE PRECISION, sensor_21 DOUBLE PRECISION,
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (batch_id, unit_id, cycle)
);
CREATE INDEX IF NOT EXISTS idx_raw_unit_cycle ON raw.sensor_readings (unit_id, cycle);
CREATE INDEX IF NOT EXISTS idx_raw_dataset_batch ON raw.sensor_readings (dataset, batch_id);

-- Ground truth RUL at the last observed cycle of the operating fleet (test_FD001 / RUL_FD001).
CREATE TABLE IF NOT EXISTS raw.rul_ground_truth (
    batch_id   BIGINT  NOT NULL REFERENCES raw.load_batches (batch_id),
    dataset    TEXT    NOT NULL,
    unit_id    INTEGER NOT NULL,
    true_rul   INTEGER NOT NULL,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset, unit_id)
);

-- =====================================================================
-- CLEANED layer: deduplicated, validated, constant sensors removed
-- =====================================================================
DROP TABLE IF EXISTS cleaned.sensor_readings CASCADE;
CREATE TABLE cleaned.sensor_readings (
    dataset          TEXT    NOT NULL,
    unit_id          INTEGER NOT NULL,
    cycle            INTEGER NOT NULL,
    op_setting_1     DOUBLE PRECISION,
    op_setting_2     DOUBLE PRECISION,
    op_setting_3     DOUBLE PRECISION,
    sensor_2  DOUBLE PRECISION, sensor_3  DOUBLE PRECISION, sensor_4  DOUBLE PRECISION,
    sensor_7  DOUBLE PRECISION, sensor_8  DOUBLE PRECISION, sensor_9  DOUBLE PRECISION,
    sensor_11 DOUBLE PRECISION, sensor_12 DOUBLE PRECISION, sensor_13 DOUBLE PRECISION,
    sensor_14 DOUBLE PRECISION, sensor_15 DOUBLE PRECISION, sensor_17 DOUBLE PRECISION,
    sensor_20 DOUBLE PRECISION, sensor_21 DOUBLE PRECISION,
    is_outlier       BOOLEAN NOT NULL DEFAULT FALSE,
    source_batch_id  BIGINT  NOT NULL,
    cleaned_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset, unit_id, cycle)
);

CREATE TABLE IF NOT EXISTS cleaned.cleaning_log (
    run_id         TEXT    NOT NULL,
    step_no        INTEGER NOT NULL,
    step           TEXT    NOT NULL,
    rule           TEXT    NOT NULL,
    rows_before    INTEGER NOT NULL,
    rows_after     INTEGER NOT NULL,
    rows_affected  INTEGER NOT NULL,
    run_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, step_no)
);

CREATE TABLE IF NOT EXISTS cleaned.quality_report (
    run_id        TEXT NOT NULL,
    layer         TEXT NOT NULL,
    completeness  NUMERIC(6, 3),
    uniqueness    NUMERIC(6, 3),
    validity      NUMERIC(6, 3),
    consistency   NUMERIC(6, 3),
    timeliness    NUMERIC(6, 3),
    overall       NUMERIC(6, 3),
    measured_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, layer)
);

-- =====================================================================
-- FEATURES layer: RUL, target and computed features (rolling, deltas)
-- =====================================================================
DROP TABLE IF EXISTS features.engine_features CASCADE;
CREATE TABLE features.engine_features (
    dataset             TEXT    NOT NULL,
    unit_id             INTEGER NOT NULL,
    cycle               INTEGER NOT NULL,
    rul                 INTEGER NOT NULL,
    will_fail_within_7  SMALLINT NOT NULL CHECK (will_fail_within_7 IN (0, 1)),
    op_setting_1        DOUBLE PRECISION,
    op_setting_2        DOUBLE PRECISION,
    sensor_2  DOUBLE PRECISION, sensor_3  DOUBLE PRECISION, sensor_4  DOUBLE PRECISION,
    sensor_7  DOUBLE PRECISION, sensor_8  DOUBLE PRECISION, sensor_9  DOUBLE PRECISION,
    sensor_11 DOUBLE PRECISION, sensor_12 DOUBLE PRECISION, sensor_13 DOUBLE PRECISION,
    sensor_14 DOUBLE PRECISION, sensor_15 DOUBLE PRECISION, sensor_17 DOUBLE PRECISION,
    sensor_20 DOUBLE PRECISION, sensor_21 DOUBLE PRECISION,
    sensor_2_roll_mean_5  DOUBLE PRECISION, sensor_3_roll_mean_5  DOUBLE PRECISION,
    sensor_4_roll_mean_5  DOUBLE PRECISION, sensor_7_roll_mean_5  DOUBLE PRECISION,
    sensor_11_roll_mean_5 DOUBLE PRECISION, sensor_12_roll_mean_5 DOUBLE PRECISION,
    sensor_15_roll_mean_5 DOUBLE PRECISION, sensor_17_roll_mean_5 DOUBLE PRECISION,
    sensor_2_roll_std_5   DOUBLE PRECISION, sensor_4_roll_std_5   DOUBLE PRECISION,
    sensor_11_roll_std_5  DOUBLE PRECISION,
    sensor_2_delta  DOUBLE PRECISION, sensor_4_delta  DOUBLE PRECISION,
    sensor_11_delta DOUBLE PRECISION, sensor_15_delta DOUBLE PRECISION,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset, unit_id, cycle)
);
CREATE INDEX IF NOT EXISTS idx_features_label ON features.engine_features (will_fail_within_7);

-- =====================================================================
-- ENRICHED layer: selected features + health indices + scraped reference
-- =====================================================================
DROP TABLE IF EXISTS enriched.dataset_reference CASCADE;
CREATE TABLE enriched.dataset_reference (
    dataset               TEXT PRIMARY KEY,
    fleet_train_units     INTEGER,
    fleet_test_units      INTEGER,
    n_conditions          INTEGER,
    operating_conditions  TEXT,
    n_fault_modes         INTEGER,
    fault_modes           TEXT,
    publisher             TEXT,
    catalog_modified      TEXT,
    source_url            TEXT NOT NULL,
    enrichment_source     TEXT NOT NULL,
    scraped_at            TIMESTAMPTZ NOT NULL
);

DROP TABLE IF EXISTS enriched.sensor_dictionary CASCADE;
CREATE TABLE enriched.sensor_dictionary (
    sensor          TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    description     TEXT NOT NULL,
    unit            TEXT,
    subsystem       TEXT NOT NULL,
    direction       SMALLINT NOT NULL,
    healthy_mean    DOUBLE PRECISION,
    healthy_std     DOUBLE PRECISION,
    selected        BOOLEAN NOT NULL,
    selection_note  TEXT
);

DROP TABLE IF EXISTS enriched.engine_features CASCADE;
CREATE TABLE enriched.engine_features (
    dataset             TEXT    NOT NULL,
    unit_id             INTEGER NOT NULL,
    cycle               INTEGER NOT NULL,
    rul                 INTEGER NOT NULL,
    will_fail_within_7  SMALLINT NOT NULL,
    sensor_2  DOUBLE PRECISION, sensor_3  DOUBLE PRECISION, sensor_4  DOUBLE PRECISION,
    sensor_7  DOUBLE PRECISION, sensor_8  DOUBLE PRECISION, sensor_9  DOUBLE PRECISION,
    sensor_11 DOUBLE PRECISION, sensor_12 DOUBLE PRECISION, sensor_13 DOUBLE PRECISION,
    sensor_15 DOUBLE PRECISION, sensor_17 DOUBLE PRECISION, sensor_20 DOUBLE PRECISION,
    sensor_21 DOUBLE PRECISION,
    sensor_2_roll_mean_5  DOUBLE PRECISION, sensor_3_roll_mean_5  DOUBLE PRECISION,
    sensor_4_roll_mean_5  DOUBLE PRECISION, sensor_7_roll_mean_5  DOUBLE PRECISION,
    sensor_11_roll_mean_5 DOUBLE PRECISION, sensor_12_roll_mean_5 DOUBLE PRECISION,
    sensor_15_roll_mean_5 DOUBLE PRECISION, sensor_17_roll_mean_5 DOUBLE PRECISION,
    sensor_2_roll_std_5   DOUBLE PRECISION, sensor_4_roll_std_5   DOUBLE PRECISION,
    sensor_11_roll_std_5  DOUBLE PRECISION,
    sensor_2_delta  DOUBLE PRECISION, sensor_4_delta  DOUBLE PRECISION,
    sensor_11_delta DOUBLE PRECISION, sensor_15_delta DOUBLE PRECISION,
    thermal_health_index   DOUBLE PRECISION,
    pressure_health_index  DOUBLE PRECISION,
    speed_health_index     DOUBLE PRECISION,
    flow_health_index      DOUBLE PRECISION,
    fault_modes            TEXT,
    operating_conditions   TEXT,
    n_fault_modes          INTEGER,
    n_conditions           INTEGER,
    fleet_train_units      INTEGER,
    enriched_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset, unit_id, cycle)
);

-- =====================================================================
-- FEATURE STORE (offline): entity x event, registry of features
-- =====================================================================
CREATE TABLE IF NOT EXISTS feature_store.feature_registry (
    feature_name    TEXT PRIMARY KEY,
    dtype           TEXT NOT NULL DEFAULT 'double precision',
    description     TEXT NOT NULL,
    source_layer    TEXT NOT NULL,
    transformation  TEXT NOT NULL,
    entity          TEXT NOT NULL DEFAULT 'engine',
    version         INTEGER NOT NULL DEFAULT 1,
    owner           TEXT NOT NULL DEFAULT 'ml-team',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feature_store.engine_features_offline (
    entity_id        TEXT    NOT NULL,
    event_cycle      INTEGER NOT NULL,
    sensor_2  DOUBLE PRECISION, sensor_3  DOUBLE PRECISION, sensor_4  DOUBLE PRECISION,
    sensor_7  DOUBLE PRECISION, sensor_8  DOUBLE PRECISION, sensor_9  DOUBLE PRECISION,
    sensor_11 DOUBLE PRECISION, sensor_12 DOUBLE PRECISION, sensor_13 DOUBLE PRECISION,
    sensor_15 DOUBLE PRECISION, sensor_17 DOUBLE PRECISION, sensor_20 DOUBLE PRECISION,
    sensor_21 DOUBLE PRECISION,
    sensor_2_roll_mean_5  DOUBLE PRECISION, sensor_3_roll_mean_5  DOUBLE PRECISION,
    sensor_4_roll_mean_5  DOUBLE PRECISION, sensor_7_roll_mean_5  DOUBLE PRECISION,
    sensor_11_roll_mean_5 DOUBLE PRECISION, sensor_12_roll_mean_5 DOUBLE PRECISION,
    sensor_15_roll_mean_5 DOUBLE PRECISION, sensor_17_roll_mean_5 DOUBLE PRECISION,
    sensor_2_roll_std_5   DOUBLE PRECISION, sensor_4_roll_std_5   DOUBLE PRECISION,
    sensor_11_roll_std_5  DOUBLE PRECISION,
    sensor_2_delta  DOUBLE PRECISION, sensor_4_delta  DOUBLE PRECISION,
    sensor_11_delta DOUBLE PRECISION, sensor_15_delta DOUBLE PRECISION,
    thermal_health_index   DOUBLE PRECISION,
    pressure_health_index  DOUBLE PRECISION,
    speed_health_index     DOUBLE PRECISION,
    flow_health_index      DOUBLE PRECISION,
    feature_version  INTEGER NOT NULL DEFAULT 1,
    source           TEXT    NOT NULL DEFAULT 'batch' CHECK (source IN ('batch', 'stream')),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (entity_id, event_cycle)
);
CREATE INDEX IF NOT EXISTS idx_fs_offline_source ON feature_store.engine_features_offline (source);
