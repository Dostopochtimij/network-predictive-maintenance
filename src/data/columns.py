"""Column definitions for NASA C-MAPSS."""

RAW_COLUMNS = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

# Constant / low-variance sensors often dropped for FD001
SENSORS_DROP = {
    "sensor_1",
    "sensor_5",
    "sensor_6",
    "sensor_10",
    "sensor_16",
    "sensor_18",
    "sensor_19",
}

SENSOR_COLUMNS_USEFUL = [f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" not in SENSORS_DROP]

FEATURE_COLUMNS = [
    "op_setting_1",
    "op_setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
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

TARGET_COLUMN = "will_fail_within_7"

ROLL_SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_17"]
DELTA_SENSORS = ["sensor_2", "sensor_4", "sensor_11", "sensor_15"]
