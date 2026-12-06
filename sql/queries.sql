-- Analytical queries over the data layers of the switch fleet (run after `python -m src.etl_pipeline`).
-- psql -h localhost -p 5433 -U pdm -d pdm -f sql/queries.sql

-- 1. RAW: load batches with checksums (lineage) and rows per source
SELECT batch_id, source_system, source_file, file_md5, file_size_bytes, row_count, loaded_by, loaded_at
FROM raw.load_batches
ORDER BY batch_id;

SELECT dataset, batch_id, COUNT(*) AS rows, COUNT(DISTINCT device_id) AS devices,
       MIN(obs_date) AS first_day, MAX(obs_date) AS last_day
FROM raw.switch_telemetry
GROUP BY dataset, batch_id
ORDER BY batch_id;

-- 2. Row counts through the layers
SELECT 'raw.switch_telemetry' AS layer, COUNT(*) AS rows FROM raw.switch_telemetry
UNION ALL SELECT 'cleaned.switch_telemetry', COUNT(*) FROM cleaned.switch_telemetry
UNION ALL SELECT 'features.device_daily', COUNT(*) FROM features.device_daily
UNION ALL SELECT 'enriched.device_daily', COUNT(*) FROM enriched.device_daily
UNION ALL SELECT 'feature_store (batch)', COUNT(*) FROM feature_store.device_features_offline WHERE source = 'batch'
UNION ALL SELECT 'feature_store (stream)', COUNT(*) FROM feature_store.device_features_offline WHERE source = 'stream';

-- 3. Data quality issues of the RAW layer: duplicates, glitches, spelling variants
SELECT device_id, obs_date, COUNT(*) AS copies
FROM raw.switch_telemetry
GROUP BY device_id, obs_date
HAVING COUNT(*) > 1
ORDER BY copies DESC, device_id
LIMIT 10;

-- physical ranges as in src/data/columns.py (METRIC_RANGES)
SELECT 'temp_c out of [-30, 95]' AS issue, COUNT(*) FROM raw.switch_telemetry WHERE temp_c NOT BETWEEN -30 AND 95
UNION ALL SELECT 'negative crc_errors (counter reset)', COUNT(*) FROM raw.switch_telemetry WHERE crc_errors < 0
UNION ALL SELECT 'cpu_max_pct > 100', COUNT(*) FROM raw.switch_telemetry WHERE cpu_max_pct > 100
UNION ALL SELECT 'uptime_h overflow / negative', COUNT(*) FROM raw.switch_telemetry WHERE uptime_h < 0 OR uptime_h > 131400;

SELECT model, COUNT(*) AS rows FROM raw.device_inventory GROUP BY model ORDER BY model;

-- 4. Latest cleaning run and data quality per layer
SELECT table_name, step_no, step, rule, rows_before, rows_after, rows_affected
FROM cleaned.cleaning_log
WHERE run_id = (SELECT run_id FROM cleaned.cleaning_log ORDER BY run_at DESC LIMIT 1)
ORDER BY step_no;

SELECT layer, completeness, uniqueness, validity, consistency, timeliness, overall
FROM cleaned.quality_report
WHERE run_id = (SELECT run_id FROM cleaned.quality_report ORDER BY measured_at DESC LIMIT 1);

-- 5. Target balance (censored rows: the outcome is not known yet)
SELECT dataset, label_status, will_fail_within_7, COUNT(*) AS rows,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY dataset), 3) AS pct
FROM features.device_daily
GROUP BY dataset, label_status, will_fail_within_7
ORDER BY dataset, label_status, will_fail_within_7;

-- 6. Failure precursors: average signals by days to the failure ticket
SELECT CASE WHEN days_to_failure <= 7 THEN '1-7' WHEN days_to_failure <= 14 THEN '8-14'
            WHEN days_to_failure <= 30 THEN '15-30' ELSE 'no failure / >30' END AS days_to_failure,
       COUNT(*)                                        AS rows,
       ROUND(AVG(reboots_7d)::NUMERIC, 2)              AS reboots_7d,
       ROUND(AVG(port_flaps_7d_log)::NUMERIC, 2)       AS port_flaps_7d_log,
       ROUND(AVG(crc_errors_7d_log)::NUMERIC, 2)       AS crc_errors_7d_log,
       ROUND(AVG(temp_max_7d)::NUMERIC, 1)             AS temp_max_7d,
       ROUND(AVG(rx_drop_30d)::NUMERIC, 2)             AS rx_drop_30d,
       ROUND(AVG(anomaly_count_7d)::NUMERIC, 1)        AS anomaly_count_7d
FROM enriched.device_daily
WHERE dataset = 'HIST'
GROUP BY 1
ORDER BY MIN(COALESCE(days_to_failure, 1000));

-- 7. Thunderstorms and port surges (web enrichment: Open-Meteo weather codes 95/96/99)
SELECT w.thunderstorm, COUNT(*) AS device_days,
       COUNT(t.ticket_id) FILTER (WHERE t.failure_mode = 'port_surge') AS surge_failures_within_7d
FROM enriched.device_daily e
JOIN enriched.weather_daily w ON w.date = e.obs_date
LEFT JOIN cleaned.failure_tickets t ON t.device_id = e.device_id AND t.failure_date BETWEEN e.obs_date + 1 AND e.obs_date + 7
WHERE e.dataset = 'HIST' AND e.outdoor_links > 0
GROUP BY w.thunderstorm;

-- 8. Feature store: registry, point history through the SQL function, latest vectors
SELECT feature_group, feature_name, source_layer, transformation, version, is_active
FROM feature_store.feature_registry
ORDER BY feature_group, feature_name;

SELECT * FROM feature_store.get_feature_history('SW-0017', 'anomaly_count_7d', DATE '2025-12-01');

SELECT entity_id, event_date, source, anomaly_count_7d, ports_health_index, power_health_index, updated_at
FROM feature_store.v_latest_features
ORDER BY anomaly_count_7d DESC
LIMIT 10;

-- Historical (re)fill of the offline store for a date range (idempotent upsert)
-- SELECT feature_store.backfill_offline('HIST', DATE '2025-12-01', DATE '2025-12-31');

-- 9. Mart: reliability by model and placement, fleet KPI, switches in critical state
SELECT * FROM mart.v_model_reliability ORDER BY afr_pct DESC;

SELECT * FROM mart.v_fleet_health_overview;

SELECT entity_id, hostname, model, site_type, last_seen, anomaly_count_7d, power_hi, thermal_hi, ports_hi, optics_hi
FROM mart.device_health_snapshot
WHERE health_status = 'critical' AND decommission_date IS NULL
ORDER BY anomaly_count_7d DESC
LIMIT 10;

-- 10. Streaming: switches with the most recent stream updates (January 2026 replay)
SELECT entity_id, MAX(event_date) AS last_day, COUNT(*) AS stream_rows, MAX(updated_at) AS last_update
FROM feature_store.device_features_offline
WHERE source = 'stream'
GROUP BY entity_id
ORDER BY last_update DESC
LIMIT 10;
