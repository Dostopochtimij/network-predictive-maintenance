-- Analytical queries over the data layers (run after `python -m src.etl_pipeline`).
-- psql -h localhost -p 5433 -U pdm -d pdm -f sql/queries.sql

-- 1. RAW: load batches with checksums (lineage) and rows per dataset
SELECT batch_id, source_file, file_md5, file_size_bytes, row_count, loaded_at
FROM raw.load_batches
ORDER BY batch_id;

SELECT dataset, batch_id, COUNT(*) AS rows, COUNT(DISTINCT unit_id) AS units
FROM raw.sensor_readings
GROUP BY dataset, batch_id
ORDER BY batch_id;

-- 2. Row counts through the layers
SELECT 'raw' AS layer, COUNT(*) AS rows FROM raw.sensor_readings WHERE dataset = 'FD001'
UNION ALL SELECT 'cleaned', COUNT(*) FROM cleaned.sensor_readings
UNION ALL SELECT 'features', COUNT(*) FROM features.engine_features
UNION ALL SELECT 'enriched', COUNT(*) FROM enriched.engine_features
UNION ALL SELECT 'feature_store (batch)', COUNT(*) FROM feature_store.engine_features_offline WHERE source = 'batch'
UNION ALL SELECT 'feature_store (stream)', COUNT(*) FROM feature_store.engine_features_offline WHERE source = 'stream';

-- 3. Latest cleaning run and data quality per layer
SELECT step_no, step, rule, rows_before, rows_after, rows_affected
FROM cleaned.cleaning_log
WHERE run_id = (SELECT run_id FROM cleaned.cleaning_log ORDER BY run_at DESC LIMIT 1)
ORDER BY step_no;

SELECT layer, completeness, uniqueness, validity, consistency, timeliness, overall
FROM cleaned.quality_report
WHERE run_id = (SELECT run_id FROM cleaned.quality_report ORDER BY measured_at DESC LIMIT 1);

-- 4. Target balance and outliers as degradation signal
SELECT will_fail_within_7, COUNT(*) AS rows, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM features.engine_features
GROUP BY will_fail_within_7;

SELECT c.is_outlier,
       COUNT(*)                                   AS rows,
       ROUND(AVG(f.will_fail_within_7)::numeric, 3) AS positive_share,
       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f.rul) AS median_rul
FROM cleaned.sensor_readings c
JOIN features.engine_features f USING (dataset, unit_id, cycle)
GROUP BY c.is_outlier;

-- 5. Subsystem health indices by remaining useful life bucket (enriched layer)
SELECT CASE WHEN rul <= 7 THEN '0-7' WHEN rul <= 30 THEN '8-30' WHEN rul <= 100 THEN '31-100' ELSE '>100' END AS rul_bucket,
       COUNT(*) AS rows,
       ROUND(AVG(thermal_health_index)::numeric, 2)  AS thermal_hi,
       ROUND(AVG(pressure_health_index)::numeric, 2) AS pressure_hi,
       ROUND(AVG(speed_health_index)::numeric, 2)    AS speed_hi,
       ROUND(AVG(flow_health_index)::numeric, 2)     AS flow_hi
FROM enriched.engine_features
GROUP BY 1
ORDER BY MIN(rul);

-- 6. Feature store: registry, point history through the SQL function, latest vectors
SELECT feature_name, source_layer, transformation, version FROM feature_store.feature_registry ORDER BY feature_name;

SELECT * FROM feature_store.get_feature_history('FD001:1', 'speed_health_index') ORDER BY event_cycle DESC LIMIT 10;

SELECT entity_id, event_cycle, source, sensor_11, speed_health_index, updated_at
FROM feature_store.v_latest_features
ORDER BY speed_health_index DESC
LIMIT 10;

-- Historical (re)fill of the offline store for a cycle range (idempotent upsert)
-- SELECT feature_store.backfill_offline('FD001', 1, 50);

-- 7. Mart: fleet KPI and units currently in critical state
SELECT * FROM mart.v_fleet_health_overview;

SELECT unit_id, total_cycles, health_status, first_warning_cycle, first_critical_cycle, warning_lead_cycles, critical_lead_cycles
FROM mart.unit_health_snapshot
ORDER BY warning_lead_cycles
LIMIT 10;

-- 8. Streaming: operating fleet engines with the most recent stream updates
SELECT entity_id, MAX(event_cycle) AS last_cycle, COUNT(*) AS stream_rows, MAX(updated_at) AS last_update
FROM feature_store.engine_features_offline
WHERE source = 'stream'
GROUP BY entity_id
ORDER BY last_update DESC
LIMIT 10;
