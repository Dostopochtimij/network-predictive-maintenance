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

DROP TRIGGER IF EXISTS trg_raw_readings_immutable ON raw.sensor_readings;
CREATE TRIGGER trg_raw_readings_immutable
    BEFORE UPDATE OR DELETE ON raw.sensor_readings
    FOR EACH ROW EXECUTE FUNCTION raw.forbid_modification();

DROP TRIGGER IF EXISTS trg_raw_readings_no_truncate ON raw.sensor_readings;
CREATE TRIGGER trg_raw_readings_no_truncate
    BEFORE TRUNCATE ON raw.sensor_readings
    FOR EACH STATEMENT EXECUTE FUNCTION raw.forbid_modification();

DROP TRIGGER IF EXISTS trg_raw_truth_immutable ON raw.rul_ground_truth;
CREATE TRIGGER trg_raw_truth_immutable
    BEFORE UPDATE OR DELETE ON raw.rul_ground_truth
    FOR EACH ROW EXECUTE FUNCTION raw.forbid_modification();

DROP TRIGGER IF EXISTS trg_raw_batches_immutable ON raw.load_batches;
CREATE TRIGGER trg_raw_batches_immutable
    BEFORE UPDATE OR DELETE ON raw.load_batches
    FOR EACH ROW EXECUTE FUNCTION raw.forbid_modification();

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

DROP TRIGGER IF EXISTS trg_fs_offline_touch ON feature_store.engine_features_offline;
CREATE TRIGGER trg_fs_offline_touch
    BEFORE UPDATE ON feature_store.engine_features_offline
    FOR EACH ROW EXECUTE FUNCTION feature_store.touch_updated_at();

DROP TRIGGER IF EXISTS trg_fs_registry_touch ON feature_store.feature_registry;
CREATE TRIGGER trg_fs_registry_touch
    BEFORE UPDATE ON feature_store.feature_registry
    FOR EACH ROW EXECUTE FUNCTION feature_store.touch_updated_at();

-- ---------------------------------------------------------------------
-- Historical backfill of the offline feature store from the enriched layer.
-- Idempotent (upsert), supports a cycle range for incremental reloads.
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION feature_store.backfill_offline(
    p_dataset    TEXT    DEFAULT 'FD001',
    p_from_cycle INTEGER DEFAULT 1,
    p_to_cycle   INTEGER DEFAULT NULL
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    affected INTEGER;
BEGIN
    INSERT INTO feature_store.engine_features_offline AS fs (
        entity_id, event_cycle,
        sensor_2, sensor_3, sensor_4, sensor_7, sensor_8, sensor_9, sensor_11, sensor_12,
        sensor_13, sensor_15, sensor_17, sensor_20, sensor_21,
        sensor_2_roll_mean_5, sensor_3_roll_mean_5, sensor_4_roll_mean_5, sensor_7_roll_mean_5,
        sensor_11_roll_mean_5, sensor_12_roll_mean_5, sensor_15_roll_mean_5, sensor_17_roll_mean_5,
        sensor_2_roll_std_5, sensor_4_roll_std_5, sensor_11_roll_std_5,
        sensor_2_delta, sensor_4_delta, sensor_11_delta, sensor_15_delta,
        thermal_health_index, pressure_health_index, speed_health_index, flow_health_index,
        source
    )
    SELECT
        e.dataset || ':' || e.unit_id, e.cycle,
        e.sensor_2, e.sensor_3, e.sensor_4, e.sensor_7, e.sensor_8, e.sensor_9, e.sensor_11, e.sensor_12,
        e.sensor_13, e.sensor_15, e.sensor_17, e.sensor_20, e.sensor_21,
        e.sensor_2_roll_mean_5, e.sensor_3_roll_mean_5, e.sensor_4_roll_mean_5, e.sensor_7_roll_mean_5,
        e.sensor_11_roll_mean_5, e.sensor_12_roll_mean_5, e.sensor_15_roll_mean_5, e.sensor_17_roll_mean_5,
        e.sensor_2_roll_std_5, e.sensor_4_roll_std_5, e.sensor_11_roll_std_5,
        e.sensor_2_delta, e.sensor_4_delta, e.sensor_11_delta, e.sensor_15_delta,
        e.thermal_health_index, e.pressure_health_index, e.speed_health_index, e.flow_health_index,
        'batch'
    FROM enriched.engine_features e
    WHERE e.dataset = p_dataset
      AND e.cycle >= p_from_cycle
      AND (p_to_cycle IS NULL OR e.cycle <= p_to_cycle)
    ON CONFLICT (entity_id, event_cycle) DO UPDATE SET
        sensor_2 = EXCLUDED.sensor_2, sensor_3 = EXCLUDED.sensor_3, sensor_4 = EXCLUDED.sensor_4,
        sensor_7 = EXCLUDED.sensor_7, sensor_8 = EXCLUDED.sensor_8, sensor_9 = EXCLUDED.sensor_9,
        sensor_11 = EXCLUDED.sensor_11, sensor_12 = EXCLUDED.sensor_12, sensor_13 = EXCLUDED.sensor_13,
        sensor_15 = EXCLUDED.sensor_15, sensor_17 = EXCLUDED.sensor_17, sensor_20 = EXCLUDED.sensor_20,
        sensor_21 = EXCLUDED.sensor_21,
        sensor_2_roll_mean_5 = EXCLUDED.sensor_2_roll_mean_5, sensor_3_roll_mean_5 = EXCLUDED.sensor_3_roll_mean_5,
        sensor_4_roll_mean_5 = EXCLUDED.sensor_4_roll_mean_5, sensor_7_roll_mean_5 = EXCLUDED.sensor_7_roll_mean_5,
        sensor_11_roll_mean_5 = EXCLUDED.sensor_11_roll_mean_5, sensor_12_roll_mean_5 = EXCLUDED.sensor_12_roll_mean_5,
        sensor_15_roll_mean_5 = EXCLUDED.sensor_15_roll_mean_5, sensor_17_roll_mean_5 = EXCLUDED.sensor_17_roll_mean_5,
        sensor_2_roll_std_5 = EXCLUDED.sensor_2_roll_std_5, sensor_4_roll_std_5 = EXCLUDED.sensor_4_roll_std_5,
        sensor_11_roll_std_5 = EXCLUDED.sensor_11_roll_std_5,
        sensor_2_delta = EXCLUDED.sensor_2_delta, sensor_4_delta = EXCLUDED.sensor_4_delta,
        sensor_11_delta = EXCLUDED.sensor_11_delta, sensor_15_delta = EXCLUDED.sensor_15_delta,
        thermal_health_index = EXCLUDED.thermal_health_index,
        pressure_health_index = EXCLUDED.pressure_health_index,
        speed_health_index = EXCLUDED.speed_health_index,
        flow_health_index = EXCLUDED.flow_health_index,
        source = 'batch';

    GET DIAGNOSTICS affected = ROW_COUNT;
    RETURN affected;
END;
$$;

-- History of a single feature for an entity (dynamic SQL, lessons 18-19).
CREATE OR REPLACE FUNCTION feature_store.get_feature_history(p_entity_id TEXT, p_feature TEXT)
RETURNS TABLE (event_cycle INTEGER, feature_value DOUBLE PRECISION)
LANGUAGE plpgsql
AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM feature_store.feature_registry WHERE feature_name = p_feature) THEN
        RAISE EXCEPTION 'Unknown feature: %', p_feature;
    END IF;
    RETURN QUERY EXECUTE format(
        'SELECT event_cycle, %I FROM feature_store.engine_features_offline WHERE entity_id = $1 ORDER BY event_cycle',
        p_feature
    ) USING p_entity_id;
END;
$$;

-- Latest feature vector per entity: source for online (Redis) materialization.
CREATE OR REPLACE VIEW feature_store.v_latest_features AS
SELECT DISTINCT ON (entity_id) *
FROM feature_store.engine_features_offline
ORDER BY entity_id, event_cycle DESC;

-- ---------------------------------------------------------------------
-- AGGREGATED layer (data mart, lessons 13-14): health snapshot per engine
-- ---------------------------------------------------------------------
DROP MATERIALIZED VIEW IF EXISTS mart.unit_health_snapshot CASCADE;
CREATE MATERIALIZED VIEW mart.unit_health_snapshot AS
WITH scored AS (
    SELECT e.*,
           AVG((thermal_health_index + pressure_health_index + speed_health_index + flow_health_index) / 4)
               OVER (PARTITION BY dataset, unit_id ORDER BY cycle ROWS BETWEEN 4 PRECEDING AND CURRENT ROW)
               AS total_hi_roll5,
           ROW_NUMBER() OVER (PARTITION BY dataset, unit_id ORDER BY cycle DESC) AS rn
    FROM enriched.engine_features e
),
milestones AS (
    SELECT dataset, unit_id,
           MAX(cycle)                                       AS total_cycles,
           MIN(cycle) FILTER (WHERE total_hi_roll5 >= 1.5)  AS first_warning_cycle,
           MIN(cycle) FILTER (WHERE total_hi_roll5 >= 3)    AS first_critical_cycle,
           SUM(will_fail_within_7)                          AS positive_cycles
    FROM scored
    GROUP BY dataset, unit_id
)
SELECT s.dataset,
       s.unit_id,
       m.total_cycles,
       ROUND(s.thermal_health_index::NUMERIC, 3)  AS thermal_hi,
       ROUND(s.pressure_health_index::NUMERIC, 3) AS pressure_hi,
       ROUND(s.speed_health_index::NUMERIC, 3)    AS speed_hi,
       ROUND(s.flow_health_index::NUMERIC, 3)     AS flow_hi,
       ROUND(s.total_hi_roll5::NUMERIC, 3)        AS total_hi_roll5,
       CASE
           WHEN s.total_hi_roll5 >= 3 THEN 'critical'
           WHEN s.total_hi_roll5 >= 1.5 THEN 'warning'
           ELSE 'normal'
       END                                        AS health_status,
       m.first_warning_cycle,
       m.first_critical_cycle,
       m.total_cycles - m.first_warning_cycle     AS warning_lead_cycles,
       m.total_cycles - m.first_critical_cycle    AS critical_lead_cycles,
       m.positive_cycles,
       s.fault_modes,
       s.operating_conditions
FROM scored s
JOIN milestones m USING (dataset, unit_id)
WHERE s.rn = 1;

CREATE UNIQUE INDEX IF NOT EXISTS idx_mart_unit_health ON mart.unit_health_snapshot (dataset, unit_id);

-- Fleet KPI: how early the unsupervised health index warns before failure.
CREATE OR REPLACE VIEW mart.v_fleet_health_overview AS
SELECT dataset,
       COUNT(*)                                             AS units,
       ROUND(AVG(total_cycles), 1)                          AS avg_life_cycles,
       ROUND(AVG(warning_lead_cycles), 1)                   AS avg_warning_lead_cycles,
       PERCENTILE_CONT(0.1) WITHIN GROUP (ORDER BY warning_lead_cycles) AS p10_warning_lead_cycles,
       ROUND(AVG(critical_lead_cycles), 1)                  AS avg_critical_lead_cycles,
       ROUND(100.0 * AVG((critical_lead_cycles >= 7)::INT), 1) AS pct_units_critical_7_cycles_ahead
FROM mart.unit_health_snapshot
GROUP BY dataset;

CREATE OR REPLACE FUNCTION mart.refresh_all()
RETURNS VOID
LANGUAGE plpgsql
AS $$
BEGIN
    REFRESH MATERIALIZED VIEW CONCURRENTLY mart.unit_health_snapshot;
END;
$$;
