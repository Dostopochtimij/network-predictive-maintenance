-- Useful analytical queries

-- Class balance in features layer
SELECT will_fail_within_7, COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM features.engine_features
GROUP BY will_fail_within_7
ORDER BY will_fail_within_7;

-- Units with shortest RUL at end of life (all end at RUL=0 by construction)
SELECT unit_id, MAX(cycle) AS life_cycles
FROM features.engine_features
GROUP BY unit_id
ORDER BY life_cycles
LIMIT 10;

-- Correlation proxy: average sensor_11 near failure vs healthy
SELECT will_fail_within_7,
       AVG(sensor_11) AS avg_s11,
       AVG(sensor_4) AS avg_s4,
       AVG(sensor_15) AS avg_s15
FROM features.engine_features
GROUP BY will_fail_within_7;

-- Feature store coverage
SELECT feature_name, COUNT(*) AS n_rows, COUNT(DISTINCT entity_id) AS n_entities
FROM feature_store.offline_features
GROUP BY feature_name
ORDER BY feature_name;

-- Latest cycle snapshot for online serving check
SELECT entity_id, event_cycle, feature_name, feature_value
FROM feature_store.v_latest_entity_features
WHERE entity_id = 'FD001:1'
ORDER BY feature_name;
