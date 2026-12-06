-- Predictive maintenance of access switches: logical data layers (lesson 70) in PostgreSQL.
-- RAW and FEATURE_STORE are persistent (append/upsert); CLEANED, FEATURES, ENRICHED are
-- derived and rebuilt by the ETL, so they are re-created on every schema apply.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS feature_store;
CREATE SCHEMA IF NOT EXISTS mart;

-- =====================================================================
-- RAW layer: data "as is" from the poller, inventory and service desk,
-- immutable (triggers in layers.sql); duplicates and glitches are kept.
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

CREATE TABLE IF NOT EXISTS raw.device_inventory (
    id                  BIGSERIAL PRIMARY KEY,
    batch_id            BIGINT  NOT NULL REFERENCES raw.load_batches (batch_id),
    device_id           INTEGER NOT NULL,
    hostname            TEXT,
    site_id             INTEGER,
    model               TEXT,
    site_type           TEXT,
    install_date        DATE,
    decommission_date   DATE,
    uplink_type         TEXT,
    ring_member         BOOLEAN,
    has_ups             BOOLEAN,
    grounding_ok        BOOLEAN,
    outdoor_links       INTEGER,
    replaced_device_id  INTEGER,
    loaded_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw.switch_telemetry (
    id         BIGSERIAL PRIMARY KEY,
    batch_id   BIGINT  NOT NULL REFERENCES raw.load_batches (batch_id),
    dataset    TEXT    NOT NULL,
    device_id  INTEGER NOT NULL,
    obs_date   DATE    NOT NULL,
    firmware   TEXT,
    temp_c DOUBLE PRECISION, cpu_avg_pct DOUBLE PRECISION, cpu_max_pct DOUBLE PRECISION,
    mem_used_pct DOUBLE PRECISION, uptime_h DOUBLE PRECISION, reboots DOUBLE PRECISION,
    port_flaps DOUBLE PRECISION, uplink_flaps DOUBLE PRECISION, storm_events DOUBLE PRECISION,
    crc_errors DOUBLE PRECISION, cable_faults DOUBLE PRECISION, stp_changes DOUBLE PRECISION,
    uplink_util_avg_pct DOUBLE PRECISION, uplink_util_max_pct DOUBLE PRECISION, sfp_rx_dbm DOUBLE PRECISION,
    sfp_tx_dbm DOUBLE PRECISION, poll_success_pct DOUBLE PRECISION,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_raw_tel_device_date ON raw.switch_telemetry (device_id, obs_date);
CREATE INDEX IF NOT EXISTS idx_raw_tel_dataset_batch ON raw.switch_telemetry (dataset, batch_id);

-- Service desk tickets: emergency visits with a replaced switch or SFP module (the target source).
CREATE TABLE IF NOT EXISTS raw.failure_tickets (
    id            BIGSERIAL PRIMARY KEY,
    batch_id      BIGINT  NOT NULL REFERENCES raw.load_batches (batch_id),
    dataset       TEXT    NOT NULL,
    ticket_id     TEXT    NOT NULL,
    device_id     INTEGER NOT NULL,
    hostname      TEXT,
    failure_date  DATE    NOT NULL,
    failure_mode  TEXT,
    action        TEXT,
    description   TEXT,
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =====================================================================
-- CLEANED layer: deduplicated, validated, normalized categories, imputed
-- =====================================================================
DROP TABLE IF EXISTS cleaned.device_inventory CASCADE;
CREATE TABLE cleaned.device_inventory (
    device_id           INTEGER PRIMARY KEY,
    hostname            TEXT    NOT NULL,
    site_id             INTEGER NOT NULL,
    vendor              TEXT    NOT NULL,
    model               TEXT    NOT NULL,
    site_type           TEXT    NOT NULL CHECK (site_type IN ('attic', 'stairwell', 'basement', 'node_room')),
    install_date        DATE    NOT NULL,
    decommission_date   DATE,
    uplink_fiber        BOOLEAN NOT NULL,
    ring_member         BOOLEAN NOT NULL,
    has_ups             BOOLEAN NOT NULL,
    grounding_ok        BOOLEAN NOT NULL,
    outdoor_links       INTEGER NOT NULL,
    replaced_device_id  INTEGER
);

DROP TABLE IF EXISTS cleaned.switch_telemetry CASCADE;
CREATE TABLE cleaned.switch_telemetry (
    dataset          TEXT    NOT NULL,
    device_id        INTEGER NOT NULL,
    obs_date         DATE    NOT NULL,
    day_no           INTEGER NOT NULL,
    firmware         TEXT,
    temp_c DOUBLE PRECISION, cpu_avg_pct DOUBLE PRECISION, cpu_max_pct DOUBLE PRECISION,
    mem_used_pct DOUBLE PRECISION, uptime_h DOUBLE PRECISION, reboots DOUBLE PRECISION,
    port_flaps DOUBLE PRECISION, uplink_flaps DOUBLE PRECISION, storm_events DOUBLE PRECISION,
    crc_errors DOUBLE PRECISION, cable_faults DOUBLE PRECISION, stp_changes DOUBLE PRECISION,
    uplink_util_avg_pct DOUBLE PRECISION, uplink_util_max_pct DOUBLE PRECISION, sfp_rx_dbm DOUBLE PRECISION,
    sfp_tx_dbm DOUBLE PRECISION, poll_success_pct DOUBLE PRECISION,
    is_outlier       BOOLEAN NOT NULL DEFAULT FALSE,
    source_batch_id  BIGINT  NOT NULL,
    cleaned_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (device_id, obs_date)
);
CREATE INDEX IF NOT EXISTS idx_cleaned_tel_dataset ON cleaned.switch_telemetry (dataset, obs_date);

DROP TABLE IF EXISTS cleaned.failure_tickets CASCADE;
CREATE TABLE cleaned.failure_tickets (
    ticket_id     TEXT    PRIMARY KEY,
    dataset       TEXT    NOT NULL,
    device_id     INTEGER NOT NULL,
    hostname      TEXT,
    failure_date  DATE    NOT NULL,
    failure_mode  TEXT    NOT NULL CHECK (failure_mode IN ('psu', 'thermal', 'port_surge', 'optics', 'unknown')),
    action        TEXT    NOT NULL,
    description   TEXT
);

CREATE TABLE IF NOT EXISTS cleaned.cleaning_log (
    run_id         TEXT    NOT NULL,
    step_no        INTEGER NOT NULL,
    table_name     TEXT    NOT NULL,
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
-- FEATURES layer: label (days to the next failure ticket), imputed metrics,
-- 7/30-day windows, trends and static device attributes
-- =====================================================================
DROP TABLE IF EXISTS features.device_daily CASCADE;
CREATE TABLE features.device_daily (
    dataset             TEXT    NOT NULL,
    device_id           INTEGER NOT NULL,
    obs_date            DATE    NOT NULL,
    day_no              INTEGER NOT NULL,
    days_to_failure     INTEGER,
    will_fail_within_7  SMALLINT CHECK (will_fail_within_7 IN (0, 1)),
    label_status        TEXT    NOT NULL CHECK (label_status IN ('known', 'censored')),
    model               TEXT    NOT NULL,
    site_type           TEXT    NOT NULL,
    temp_c DOUBLE PRECISION, cpu_avg_pct DOUBLE PRECISION, cpu_max_pct DOUBLE PRECISION,
    mem_used_pct DOUBLE PRECISION, uptime_h DOUBLE PRECISION, reboots DOUBLE PRECISION,
    port_flaps DOUBLE PRECISION, uplink_flaps DOUBLE PRECISION, storm_events DOUBLE PRECISION,
    crc_errors DOUBLE PRECISION, cable_faults DOUBLE PRECISION, stp_changes DOUBLE PRECISION,
    uplink_util_avg_pct DOUBLE PRECISION, uplink_util_max_pct DOUBLE PRECISION, sfp_rx_dbm DOUBLE PRECISION,
    sfp_tx_dbm DOUBLE PRECISION, poll_success_pct DOUBLE PRECISION,
    uptime_days_log DOUBLE PRECISION, reboots_7d DOUBLE PRECISION, port_flaps_7d_log DOUBLE PRECISION,
    uplink_flaps_7d DOUBLE PRECISION, storm_events_7d_log DOUBLE PRECISION, crc_errors_7d_log DOUBLE PRECISION,
    cable_fault_days_7d DOUBLE PRECISION, stp_changes_7d DOUBLE PRECISION, temp_max_7d DOUBLE PRECISION,
    temp_trend_7d DOUBLE PRECISION, cpu_max_7d DOUBLE PRECISION, poll_loss_7d DOUBLE PRECISION,
    util_max_7d DOUBLE PRECISION, rx_drop_30d DOUBLE PRECISION, tx_drop_30d DOUBLE PRECISION,
    rx_trend_7d DOUBLE PRECISION, age_years DOUBLE PRECISION, outdoor_links DOUBLE PRECISION,
    no_grounding DOUBLE PRECISION, has_ups DOUBLE PRECISION, ring_member DOUBLE PRECISION,
    uplink_fiber DOUBLE PRECISION, site_attic DOUBLE PRECISION, site_basement DOUBLE PRECISION,
    site_node_room DOUBLE PRECISION, temp_available DOUBLE PRECISION, rx_available DOUBLE PRECISION,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (device_id, obs_date)
);
CREATE INDEX IF NOT EXISTS idx_features_label ON features.device_daily (will_fail_within_7);

-- =====================================================================
-- ENRICHED layer: scraped vendor specs and weather, health indices,
-- anomaly counts and the selected feature set
-- =====================================================================
DROP TABLE IF EXISTS enriched.model_specs CASCADE;
CREATE TABLE enriched.model_specs (
    model              TEXT PRIMARY KEY,
    vendor             TEXT NOT NULL,
    source_url         TEXT,
    spec_temp_min_c    DOUBLE PRECISION,
    spec_temp_max_c    DOUBLE PRECISION NOT NULL,
    mtbf_hours         DOUBLE PRECISION,
    power_w            DOUBLE PRECISION,
    fanless            BOOLEAN NOT NULL,
    cable_diag         BOOLEAN NOT NULL,
    ddm                BOOLEAN NOT NULL,
    enrichment_source  TEXT NOT NULL,
    scraped_at         TIMESTAMPTZ NOT NULL
);

DROP TABLE IF EXISTS enriched.weather_daily CASCADE;
CREATE TABLE enriched.weather_daily (
    date               DATE PRIMARY KEY,
    temp_max_c         DOUBLE PRECISION,
    temp_min_c         DOUBLE PRECISION,
    precip_mm          DOUBLE PRECISION,
    wind_gust_kmh      DOUBLE PRECISION,
    weather_code       INTEGER,
    thunderstorm       BOOLEAN NOT NULL,
    enrichment_source  TEXT NOT NULL,
    scraped_at         TIMESTAMPTZ NOT NULL
);

DROP TABLE IF EXISTS enriched.metric_dictionary CASCADE;
CREATE TABLE enriched.metric_dictionary (
    metric          TEXT PRIMARY KEY,
    description     TEXT NOT NULL,
    unit            TEXT,
    subsystem       TEXT NOT NULL,
    kind            TEXT NOT NULL CHECK (kind IN ('gauge', 'counter')),
    source          TEXT NOT NULL,
    valid_min       DOUBLE PRECISION NOT NULL,
    valid_max       DOUBLE PRECISION NOT NULL,
    fleet_median    DOUBLE PRECISION,
    selected        BOOLEAN NOT NULL,
    selection_note  TEXT
);

DROP TABLE IF EXISTS enriched.device_daily CASCADE;
CREATE TABLE enriched.device_daily (
    dataset             TEXT    NOT NULL,
    entity_id           TEXT    NOT NULL,
    device_id           INTEGER NOT NULL,
    obs_date            DATE    NOT NULL,
    days_to_failure     INTEGER,
    will_fail_within_7  SMALLINT,
    label_status        TEXT    NOT NULL,
    model               TEXT    NOT NULL,
    site_type           TEXT    NOT NULL,
    spec_temp_max_c     DOUBLE PRECISION,
    temp_c DOUBLE PRECISION, cpu_avg_pct DOUBLE PRECISION, cpu_max_pct DOUBLE PRECISION,
    mem_used_pct DOUBLE PRECISION, uptime_h DOUBLE PRECISION, reboots DOUBLE PRECISION,
    port_flaps DOUBLE PRECISION, uplink_flaps DOUBLE PRECISION, storm_events DOUBLE PRECISION,
    crc_errors DOUBLE PRECISION, cable_faults DOUBLE PRECISION, stp_changes DOUBLE PRECISION,
    uplink_util_avg_pct DOUBLE PRECISION, uplink_util_max_pct DOUBLE PRECISION, sfp_rx_dbm DOUBLE PRECISION,
    sfp_tx_dbm DOUBLE PRECISION, poll_success_pct DOUBLE PRECISION,
    uptime_days_log DOUBLE PRECISION, reboots_7d DOUBLE PRECISION, port_flaps_7d_log DOUBLE PRECISION,
    uplink_flaps_7d DOUBLE PRECISION, storm_events_7d_log DOUBLE PRECISION, crc_errors_7d_log DOUBLE PRECISION,
    cable_fault_days_7d DOUBLE PRECISION, stp_changes_7d DOUBLE PRECISION, temp_max_7d DOUBLE PRECISION,
    temp_trend_7d DOUBLE PRECISION, cpu_max_7d DOUBLE PRECISION, poll_loss_7d DOUBLE PRECISION,
    rx_drop_30d DOUBLE PRECISION, tx_drop_30d DOUBLE PRECISION, rx_trend_7d DOUBLE PRECISION,
    age_years DOUBLE PRECISION, outdoor_links DOUBLE PRECISION, no_grounding DOUBLE PRECISION,
    has_ups DOUBLE PRECISION, ring_member DOUBLE PRECISION, uplink_fiber DOUBLE PRECISION,
    site_attic DOUBLE PRECISION, site_basement DOUBLE PRECISION, site_node_room DOUBLE PRECISION,
    temp_available DOUBLE PRECISION, rx_available DOUBLE PRECISION, fanless DOUBLE PRECISION,
    temp_margin_c DOUBLE PRECISION, outdoor_temp_max_c DOUBLE PRECISION, thunder_3d DOUBLE PRECISION,
    thunder_days_30d DOUBLE PRECISION, power_health_index DOUBLE PRECISION, thermal_health_index DOUBLE PRECISION,
    ports_health_index DOUBLE PRECISION, optics_health_index DOUBLE PRECISION, anomaly_count DOUBLE PRECISION,
    anomaly_count_7d DOUBLE PRECISION,
    enriched_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (device_id, obs_date)
);
CREATE INDEX IF NOT EXISTS idx_enriched_dataset ON enriched.device_daily (dataset, obs_date);

-- =====================================================================
-- FEATURE STORE (offline): entity (switch) x event date, registry of features
-- =====================================================================
CREATE TABLE IF NOT EXISTS feature_store.feature_registry (
    feature_name    TEXT PRIMARY KEY,
    feature_group   TEXT NOT NULL,
    dtype           TEXT NOT NULL DEFAULT 'double precision',
    description     TEXT NOT NULL,
    source_layer    TEXT NOT NULL,
    transformation  TEXT NOT NULL,
    entity          TEXT NOT NULL DEFAULT 'switch',
    version         INTEGER NOT NULL DEFAULT 1,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    owner           TEXT NOT NULL DEFAULT 'ml-team',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feature_store.device_features_offline (
    entity_id   TEXT NOT NULL,
    event_date  DATE NOT NULL,
    cpu_avg_pct DOUBLE PRECISION, uplink_util_avg_pct DOUBLE PRECISION, poll_success_pct DOUBLE PRECISION,
    sfp_rx_dbm DOUBLE PRECISION, uptime_days_log DOUBLE PRECISION, reboots_7d DOUBLE PRECISION,
    port_flaps_7d_log DOUBLE PRECISION, uplink_flaps_7d DOUBLE PRECISION, storm_events_7d_log DOUBLE PRECISION,
    crc_errors_7d_log DOUBLE PRECISION, cable_fault_days_7d DOUBLE PRECISION, stp_changes_7d DOUBLE PRECISION,
    temp_max_7d DOUBLE PRECISION, temp_trend_7d DOUBLE PRECISION, cpu_max_7d DOUBLE PRECISION,
    poll_loss_7d DOUBLE PRECISION, rx_drop_30d DOUBLE PRECISION, tx_drop_30d DOUBLE PRECISION,
    rx_trend_7d DOUBLE PRECISION, age_years DOUBLE PRECISION, outdoor_links DOUBLE PRECISION,
    no_grounding DOUBLE PRECISION, has_ups DOUBLE PRECISION, ring_member DOUBLE PRECISION,
    uplink_fiber DOUBLE PRECISION, site_attic DOUBLE PRECISION, site_basement DOUBLE PRECISION,
    site_node_room DOUBLE PRECISION, temp_available DOUBLE PRECISION, rx_available DOUBLE PRECISION,
    fanless DOUBLE PRECISION, temp_margin_c DOUBLE PRECISION, outdoor_temp_max_c DOUBLE PRECISION,
    thunder_3d DOUBLE PRECISION, thunder_days_30d DOUBLE PRECISION, power_health_index DOUBLE PRECISION,
    thermal_health_index DOUBLE PRECISION, ports_health_index DOUBLE PRECISION, optics_health_index DOUBLE PRECISION,
    anomaly_count DOUBLE PRECISION, anomaly_count_7d DOUBLE PRECISION,
    feature_version  INTEGER NOT NULL DEFAULT 1,
    source           TEXT    NOT NULL DEFAULT 'batch' CHECK (source IN ('batch', 'stream')),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (entity_id, event_date)
);
CREATE INDEX IF NOT EXISTS idx_fs_offline_source ON feature_store.device_features_offline (source);
