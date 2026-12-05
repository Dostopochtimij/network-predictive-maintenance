-- Helper SQL for layer population and historical backfill into feature store

-- Compute max cycle per unit for RUL (reference view on cleaned)
CREATE OR REPLACE VIEW cleaned.v_unit_max_cycle AS
SELECT dataset, unit_id, MAX(cycle) AS max_cycle
FROM cleaned.sensor_readings
GROUP BY dataset, unit_id;

-- SQL function: backfill selected features into offline feature store from features layer
CREATE OR REPLACE FUNCTION feature_store.backfill_from_features(p_dataset TEXT DEFAULT 'FD001')
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    inserted_count INTEGER := 0;
BEGIN
    DELETE FROM feature_store.offline_features
    WHERE entity_id LIKE p_dataset || ':%';

    INSERT INTO feature_store.offline_features (entity_id, event_cycle, feature_name, feature_value)
    SELECT
        p_dataset || ':' || unit_id::TEXT AS entity_id,
        cycle AS event_cycle,
        feature_name,
        feature_value
    FROM features.engine_features f
    CROSS JOIN LATERAL (
        VALUES
            ('sensor_2', f.sensor_2),
            ('sensor_3', f.sensor_3),
            ('sensor_4', f.sensor_4),
            ('sensor_7', f.sensor_7),
            ('sensor_11', f.sensor_11),
            ('sensor_12', f.sensor_12),
            ('sensor_15', f.sensor_15),
            ('sensor_17', f.sensor_17),
            ('sensor_4_roll_mean_5', f.sensor_4_roll_mean_5),
            ('sensor_11_roll_mean_5', f.sensor_11_roll_mean_5),
            ('sensor_4_delta', f.sensor_4_delta),
            ('will_fail_within_7', f.will_fail_within_7::DOUBLE PRECISION)
    ) AS v(feature_name, feature_value)
    WHERE f.dataset = p_dataset
      AND feature_value IS NOT NULL;

    GET DIAGNOSTICS inserted_count = ROW_COUNT;
    RETURN inserted_count;
END;
$$;

-- Latest feature vector per entity (for online materialization)
CREATE OR REPLACE VIEW feature_store.v_latest_entity_features AS
SELECT DISTINCT ON (entity_id, feature_name)
    entity_id,
    event_cycle,
    feature_name,
    feature_value,
    feature_ts
FROM feature_store.offline_features
ORDER BY entity_id, feature_name, event_cycle DESC;
