-- Predictive Maintenance schemas and core tables
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS feature_store;

-- Raw layer: as-is NASA C-MAPSS rows
DROP TABLE IF EXISTS raw.sensor_readings CASCADE;
CREATE TABLE raw.sensor_readings (
    id              BIGSERIAL PRIMARY KEY,
    dataset         TEXT NOT NULL DEFAULT 'FD001',
    unit_id         INTEGER NOT NULL,
    cycle           INTEGER NOT NULL,
    op_setting_1    DOUBLE PRECISION,
    op_setting_2    DOUBLE PRECISION,
    op_setting_3    DOUBLE PRECISION,
    sensor_1        DOUBLE PRECISION,
    sensor_2        DOUBLE PRECISION,
    sensor_3        DOUBLE PRECISION,
    sensor_4        DOUBLE PRECISION,
    sensor_5        DOUBLE PRECISION,
    sensor_6        DOUBLE PRECISION,
    sensor_7        DOUBLE PRECISION,
    sensor_8        DOUBLE PRECISION,
    sensor_9        DOUBLE PRECISION,
    sensor_10       DOUBLE PRECISION,
    sensor_11       DOUBLE PRECISION,
    sensor_12       DOUBLE PRECISION,
    sensor_13       DOUBLE PRECISION,
    sensor_14       DOUBLE PRECISION,
    sensor_15       DOUBLE PRECISION,
    sensor_16       DOUBLE PRECISION,
    sensor_17       DOUBLE PRECISION,
    sensor_18       DOUBLE PRECISION,
    sensor_19       DOUBLE PRECISION,
    sensor_20       DOUBLE PRECISION,
    sensor_21       DOUBLE PRECISION,
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (dataset, unit_id, cycle)
);

CREATE INDEX IF NOT EXISTS idx_raw_unit_cycle ON raw.sensor_readings (unit_id, cycle);

-- Cleaned layer
DROP TABLE IF EXISTS cleaned.sensor_readings CASCADE;
CREATE TABLE cleaned.sensor_readings (
    id              BIGSERIAL PRIMARY KEY,
    dataset         TEXT NOT NULL DEFAULT 'FD001',
    unit_id         INTEGER NOT NULL,
    cycle           INTEGER NOT NULL,
    op_setting_1    DOUBLE PRECISION,
    op_setting_2    DOUBLE PRECISION,
    op_setting_3    DOUBLE PRECISION,
    sensor_2        DOUBLE PRECISION,
    sensor_3        DOUBLE PRECISION,
    sensor_4        DOUBLE PRECISION,
    sensor_7        DOUBLE PRECISION,
    sensor_8        DOUBLE PRECISION,
    sensor_9        DOUBLE PRECISION,
    sensor_11       DOUBLE PRECISION,
    sensor_12       DOUBLE PRECISION,
    sensor_13       DOUBLE PRECISION,
    sensor_14       DOUBLE PRECISION,
    sensor_15       DOUBLE PRECISION,
    sensor_17       DOUBLE PRECISION,
    sensor_20       DOUBLE PRECISION,
    sensor_21       DOUBLE PRECISION,
    is_outlier      BOOLEAN NOT NULL DEFAULT FALSE,
    cleaned_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (dataset, unit_id, cycle)
);

-- Features layer (ML-ready)
DROP TABLE IF EXISTS features.engine_features CASCADE;
CREATE TABLE features.engine_features (
    id              BIGSERIAL PRIMARY KEY,
    dataset         TEXT NOT NULL DEFAULT 'FD001',
    unit_id         INTEGER NOT NULL,
    cycle           INTEGER NOT NULL,
    rul             INTEGER NOT NULL,
    will_fail_within_7 INTEGER NOT NULL,
    op_setting_1    DOUBLE PRECISION,
    op_setting_2    DOUBLE PRECISION,
    sensor_2        DOUBLE PRECISION,
    sensor_3        DOUBLE PRECISION,
    sensor_4        DOUBLE PRECISION,
    sensor_7        DOUBLE PRECISION,
    sensor_8        DOUBLE PRECISION,
    sensor_9        DOUBLE PRECISION,
    sensor_11       DOUBLE PRECISION,
    sensor_12       DOUBLE PRECISION,
    sensor_13       DOUBLE PRECISION,
    sensor_14       DOUBLE PRECISION,
    sensor_15       DOUBLE PRECISION,
    sensor_17       DOUBLE PRECISION,
    sensor_20       DOUBLE PRECISION,
    sensor_21       DOUBLE PRECISION,
    sensor_2_roll_mean_5  DOUBLE PRECISION,
    sensor_3_roll_mean_5  DOUBLE PRECISION,
    sensor_4_roll_mean_5  DOUBLE PRECISION,
    sensor_7_roll_mean_5  DOUBLE PRECISION,
    sensor_11_roll_mean_5 DOUBLE PRECISION,
    sensor_12_roll_mean_5 DOUBLE PRECISION,
    sensor_15_roll_mean_5 DOUBLE PRECISION,
    sensor_17_roll_mean_5 DOUBLE PRECISION,
    sensor_2_roll_std_5   DOUBLE PRECISION,
    sensor_4_roll_std_5   DOUBLE PRECISION,
    sensor_11_roll_std_5  DOUBLE PRECISION,
    sensor_2_delta        DOUBLE PRECISION,
    sensor_4_delta        DOUBLE PRECISION,
    sensor_11_delta       DOUBLE PRECISION,
    sensor_15_delta       DOUBLE PRECISION,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (dataset, unit_id, cycle)
);

CREATE INDEX IF NOT EXISTS idx_features_label ON features.engine_features (will_fail_within_7);
CREATE INDEX IF NOT EXISTS idx_features_unit ON features.engine_features (unit_id, cycle);

-- Enriched layer
DROP TABLE IF EXISTS enriched.engine_features CASCADE;
CREATE TABLE enriched.engine_features (
    LIKE features.engine_features INCLUDING ALL
);

ALTER TABLE enriched.engine_features
    ADD COLUMN IF NOT EXISTS dataset_source TEXT,
    ADD COLUMN IF NOT EXISTS sensor_domain_note TEXT,
    ADD COLUMN IF NOT EXISTS enrichment_url TEXT,
    ADD COLUMN IF NOT EXISTS enriched_at TIMESTAMPTZ DEFAULT NOW();

-- Offline feature store (entity key = unit_id, event timestamp = cycle as proxy ts)
DROP TABLE IF EXISTS feature_store.offline_features CASCADE;
CREATE TABLE feature_store.offline_features (
    entity_id       TEXT NOT NULL,
    event_cycle     INTEGER NOT NULL,
    feature_name    TEXT NOT NULL,
    feature_value   DOUBLE PRECISION,
    feature_ts      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (entity_id, event_cycle, feature_name)
);

CREATE INDEX IF NOT EXISTS idx_fs_entity ON feature_store.offline_features (entity_id);
