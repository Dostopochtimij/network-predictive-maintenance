-- Triggers, PL/pgSQL functions, views and the aggregated layer (data mart).

-- ---------------------------------------------------------------------
-- RAW immutability: only INSERT is allowed (lessons 16-17, triggers)
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION raw.forbid_modification()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'RAW layer is immutable: % on %.% is not allowed', TG_OP, TG_TABLE_SCHEMA, TG_TABLE_NAME;
END;
$$;

DO $$
DECLARE
    t TEXT;
BEGIN
    FOREACH t IN ARRAY ARRAY['load_batches', 'device_inventory', 'switch_telemetry', 'failure_tickets'] LOOP
        EXECUTE format('DROP TRIGGER IF EXISTS trg_%s_immutable ON raw.%I', t, t);
        EXECUTE format(
            'CREATE TRIGGER trg_%s_immutable BEFORE UPDATE OR DELETE ON raw.%I '
            'FOR EACH ROW EXECUTE FUNCTION raw.forbid_modification()', t, t);
        EXECUTE format('DROP TRIGGER IF EXISTS trg_%s_no_truncate ON raw.%I', t, t);
        EXECUTE format(
            'CREATE TRIGGER trg_%s_no_truncate BEFORE TRUNCATE ON raw.%I '
            'FOR EACH STATEMENT EXECUTE FUNCTION raw.forbid_modification()', t, t);
    END LOOP;
END;
$$;

-- ---------------------------------------------------------------------
-- Feature store: updated_at maintenance
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION feature_store.touch_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at := NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_fs_offline_touch ON feature_store.device_features_offline;
CREATE TRIGGER trg_fs_offline_touch
    BEFORE UPDATE ON feature_store.device_features_offline
    FOR EACH ROW EXECUTE FUNCTION feature_store.touch_updated_at();

DROP TRIGGER IF EXISTS trg_fs_registry_touch ON feature_store.feature_registry;
CREATE TRIGGER trg_fs_registry_touch
    BEFORE UPDATE ON feature_store.feature_registry
    FOR EACH ROW EXECUTE FUNCTION feature_store.touch_updated_at();

-- ---------------------------------------------------------------------
-- Historical backfill of the offline feature store from the enriched layer
-- (dynamic SQL, lessons 18-19): the column list is taken from the active
-- features of the registry, so a new feature needs no change of this function.
-- Idempotent (upsert); optional dataset and date range for incremental reloads.
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION feature_store.backfill_offline(
    p_dataset   TEXT DEFAULT NULL,
    p_from_date DATE DEFAULT NULL,
    p_to_date   DATE DEFAULT NULL
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    cols     TEXT;
    updates  TEXT;
    affected INTEGER;
BEGIN
    SELECT string_agg(quote_ident(feature_name), ', ' ORDER BY feature_name),
           string_agg(format('%1$I = EXCLUDED.%1$I', feature_name), ', ' ORDER BY feature_name)
      INTO cols, updates
      FROM feature_store.feature_registry
     WHERE is_active;
    IF cols IS NULL THEN
        RAISE EXCEPTION 'Feature registry has no active features';
    END IF;

    EXECUTE format(
        'INSERT INTO feature_store.device_features_offline AS fs (entity_id, event_date, %1$s, source)
         SELECT e.entity_id, e.obs_date, %1$s, ''batch''
           FROM enriched.device_daily e
          WHERE ($1 IS NULL OR e.dataset = $1)
            AND ($2 IS NULL OR e.obs_date >= $2)
            AND ($3 IS NULL OR e.obs_date <= $3)
         ON CONFLICT (entity_id, event_date) DO UPDATE SET %2$s, source = ''batch''',
        cols, updates)
    USING p_dataset, p_from_date, p_to_date;

    GET DIAGNOSTICS affected = ROW_COUNT;
    RETURN affected;
END;
$$;

-- History of a single registered feature for an entity.
CREATE OR REPLACE FUNCTION feature_store.get_feature_history(
    p_entity_id TEXT,
    p_feature   TEXT,
    p_from_date DATE DEFAULT NULL
)
RETURNS TABLE (event_date DATE, feature_value DOUBLE PRECISION)
LANGUAGE plpgsql
AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM feature_store.feature_registry WHERE feature_name = p_feature) THEN
        RAISE EXCEPTION 'Unknown feature: %', p_feature;
    END IF;
    RETURN QUERY EXECUTE format(
        'SELECT event_date, %I FROM feature_store.device_features_offline
          WHERE entity_id = $1 AND ($2 IS NULL OR event_date >= $2)
          ORDER BY event_date',
        p_feature
    ) USING p_entity_id, p_from_date;
END;
$$;

-- Latest feature vector per entity: source for online (Redis) materialization.
CREATE OR REPLACE VIEW feature_store.v_latest_features AS
SELECT DISTINCT ON (entity_id) *
FROM feature_store.device_features_offline
ORDER BY entity_id, event_date DESC;

-- ---------------------------------------------------------------------
-- AGGREGATED layer (data mart, lessons 13-14)
-- ---------------------------------------------------------------------

-- Health snapshot: the latest day of every device, status by anomaly count (rule-based monitoring).
-- Thresholds from the 2025 healthy days: >= 12 is exceeded on ~11% of them, >= 20 on ~2%.
DROP MATERIALIZED VIEW IF EXISTS mart.device_health_snapshot CASCADE;
CREATE MATERIALIZED VIEW mart.device_health_snapshot AS
SELECT DISTINCT ON (e.device_id)
       e.device_id,
       e.entity_id,
       i.hostname,
       e.model,
       e.site_type,
       e.dataset,
       e.obs_date                                    AS last_seen,
       ROUND(e.age_years::NUMERIC, 1)                AS age_years,
       ROUND(e.power_health_index::NUMERIC, 2)       AS power_hi,
       ROUND(e.thermal_health_index::NUMERIC, 2)     AS thermal_hi,
       ROUND(e.ports_health_index::NUMERIC, 2)       AS ports_hi,
       ROUND(e.optics_health_index::NUMERIC, 2)      AS optics_hi,
       e.anomaly_count_7d,
       CASE
           WHEN e.anomaly_count_7d >= 20 THEN 'critical'
           WHEN e.anomaly_count_7d >= 12 THEN 'warning'
           ELSE 'normal'
       END                                           AS health_status,
       i.decommission_date
FROM enriched.device_daily e
JOIN cleaned.device_inventory i USING (device_id)
ORDER BY e.device_id, e.obs_date DESC;

CREATE UNIQUE INDEX IF NOT EXISTS idx_mart_device_health ON mart.device_health_snapshot (device_id);

-- Annualized failure rate (AFR) by model and placement for the history period.
CREATE OR REPLACE VIEW mart.v_model_reliability AS
WITH exposure AS (
    SELECT e.model, e.site_type, COUNT(*) / 365.25 AS device_years, COUNT(DISTINCT e.device_id) AS devices
    FROM enriched.device_daily e
    WHERE e.dataset = 'HIST'
    GROUP BY e.model, e.site_type
),
failures AS (
    SELECT i.model, i.site_type, COUNT(*) AS failures,
           COUNT(*) FILTER (WHERE t.failure_mode = 'psu')        AS psu,
           COUNT(*) FILTER (WHERE t.failure_mode = 'thermal')    AS thermal,
           COUNT(*) FILTER (WHERE t.failure_mode = 'port_surge') AS port_surge,
           COUNT(*) FILTER (WHERE t.failure_mode = 'optics')     AS optics
    FROM cleaned.failure_tickets t
    JOIN cleaned.device_inventory i USING (device_id)
    WHERE t.dataset = 'HIST'
    GROUP BY i.model, i.site_type
)
SELECT x.model, x.site_type, x.devices,
       ROUND(x.device_years::NUMERIC, 1)                                       AS device_years,
       COALESCE(f.failures, 0)                                                 AS failures,
       ROUND((100.0 * COALESCE(f.failures, 0) / NULLIF(x.device_years, 0))::NUMERIC, 1) AS afr_pct,
       COALESCE(f.psu, 0) AS psu, COALESCE(f.thermal, 0) AS thermal,
       COALESCE(f.port_surge, 0) AS port_surge, COALESCE(f.optics, 0) AS optics
FROM exposure x
LEFT JOIN failures f USING (model, site_type);

-- How early the rule-based anomaly status warns before a failure ticket.
CREATE OR REPLACE VIEW mart.v_failure_warning_lead AS
SELECT t.ticket_id, t.device_id, t.failure_date, t.failure_mode,
       MIN(e.obs_date) FILTER (WHERE e.anomaly_count_7d >= 12) AS first_warning,
       t.failure_date - MIN(e.obs_date) FILTER (WHERE e.anomaly_count_7d >= 12) AS warning_lead_days
FROM cleaned.failure_tickets t
JOIN enriched.device_daily e
  ON e.device_id = t.device_id
 AND e.obs_date BETWEEN t.failure_date - 30 AND t.failure_date - 1
GROUP BY t.ticket_id, t.device_id, t.failure_date, t.failure_mode;

CREATE OR REPLACE VIEW mart.v_fleet_health_overview AS
SELECT CASE WHEN GROUPING(failure_mode) = 1 THEN 'ALL' ELSE failure_mode END AS failure_mode,
       COUNT(*)                                                         AS failures,
       ROUND(AVG(warning_lead_days), 1)                                 AS avg_warning_lead_days,
       ROUND(100.0 * AVG((COALESCE(warning_lead_days, 0) >= 7)::INT), 1) AS pct_warned_7_days_ahead
FROM mart.v_failure_warning_lead
GROUP BY ROLLUP (failure_mode)
ORDER BY GROUPING(failure_mode), failure_mode;

CREATE OR REPLACE FUNCTION mart.refresh_all()
RETURNS VOID
LANGUAGE plpgsql
AS $$
BEGIN
    REFRESH MATERIALIZED VIEW CONCURRENTLY mart.device_health_snapshot;
END;
$$;
