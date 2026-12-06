"""Column definitions, sensor dictionary and feature selection for NASA C-MAPSS FD001."""

from __future__ import annotations

RAW_COLUMNS = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

# Sensor dictionary: Saxena et al., "Damage Propagation Modeling for Aircraft Engine
# Run-to-Failure Simulation", PHM08, Table 2. direction=+1 if the reading grows as the
# HPC degrades, -1 if it falls, 0 if constant in FD001.
SENSOR_DICTIONARY: dict[str, dict] = {
    "sensor_1": {"symbol": "T2", "description": "Total temperature at fan inlet", "unit": "°R", "subsystem": "inlet", "direction": 0},
    "sensor_2": {"symbol": "T24", "description": "Total temperature at LPC outlet", "unit": "°R", "subsystem": "thermal", "direction": 1},
    "sensor_3": {"symbol": "T30", "description": "Total temperature at HPC outlet", "unit": "°R", "subsystem": "thermal", "direction": 1},
    "sensor_4": {"symbol": "T50", "description": "Total temperature at LPT outlet", "unit": "°R", "subsystem": "thermal", "direction": 1},
    "sensor_5": {"symbol": "P2", "description": "Pressure at fan inlet", "unit": "psia", "subsystem": "inlet", "direction": 0},
    "sensor_6": {"symbol": "P15", "description": "Total pressure in bypass-duct", "unit": "psia", "subsystem": "inlet", "direction": 0},
    "sensor_7": {"symbol": "P30", "description": "Total pressure at HPC outlet", "unit": "psia", "subsystem": "pressure", "direction": -1},
    "sensor_8": {"symbol": "Nf", "description": "Physical fan speed", "unit": "rpm", "subsystem": "speed", "direction": 1},
    "sensor_9": {"symbol": "Nc", "description": "Physical core speed", "unit": "rpm", "subsystem": "speed", "direction": 1},
    "sensor_10": {"symbol": "epr", "description": "Engine pressure ratio (P50/P2)", "unit": "-", "subsystem": "inlet", "direction": 0},
    "sensor_11": {"symbol": "Ps30", "description": "Static pressure at HPC outlet", "unit": "psia", "subsystem": "pressure", "direction": 1},
    "sensor_12": {"symbol": "phi", "description": "Ratio of fuel flow to Ps30", "unit": "pps/psi", "subsystem": "pressure", "direction": -1},
    "sensor_13": {"symbol": "NRf", "description": "Corrected fan speed", "unit": "rpm", "subsystem": "speed", "direction": 1},
    "sensor_14": {"symbol": "NRc", "description": "Corrected core speed", "unit": "rpm", "subsystem": "speed", "direction": 1},
    "sensor_15": {"symbol": "BPR", "description": "Bypass ratio", "unit": "-", "subsystem": "flow", "direction": 1},
    "sensor_16": {"symbol": "farB", "description": "Burner fuel-air ratio", "unit": "-", "subsystem": "inlet", "direction": 0},
    "sensor_17": {"symbol": "htBleed", "description": "Bleed enthalpy", "unit": "-", "subsystem": "flow", "direction": 1},
    "sensor_18": {"symbol": "Nf_dmd", "description": "Demanded fan speed", "unit": "rpm", "subsystem": "inlet", "direction": 0},
    "sensor_19": {"symbol": "PCNfR_dmd", "description": "Demanded corrected fan speed", "unit": "rpm", "subsystem": "inlet", "direction": 0},
    "sensor_20": {"symbol": "W31", "description": "HPT coolant bleed", "unit": "lbm/s", "subsystem": "flow", "direction": -1},
    "sensor_21": {"symbol": "W32", "description": "LPT coolant bleed", "unit": "lbm/s", "subsystem": "flow", "direction": -1},
}

# Constant in FD001 (single operating regime): no information, removed in the cleaned layer.
SENSORS_DROP = {"sensor_1", "sensor_5", "sensor_6", "sensor_10", "sensor_16", "sensor_18", "sensor_19"}

SENSOR_COLUMNS_USEFUL = [f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" not in SENSORS_DROP]

# Feature selection for the enriched layer (justified in notebooks/01_data_preparation.ipynb):
# op_setting_1/2 have |r| < 0.01 with the target in FD001; sensor_14 duplicates sensor_9 (r = 0.96).
SELECTION_DROPPED = {
    "op_setting_1": "no relation to target (|r| < 0.01), operating noise in a single regime",
    "op_setting_2": "no relation to target (|r| < 0.01), operating noise in a single regime",
    "sensor_14": "collinear with sensor_9 (r = 0.96), weaker correlation with target",
}

BASE_SENSORS = [c for c in SENSOR_COLUMNS_USEFUL if c not in SELECTION_DROPPED]

ROLL_SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_17"]
ROLL_STD_SENSORS = ["sensor_2", "sensor_4", "sensor_11"]
DELTA_SENSORS = ["sensor_2", "sensor_4", "sensor_11", "sensor_15"]
ROLL_WINDOW = 5

SUBSYSTEMS = ["thermal", "pressure", "speed", "flow"]
HEALTH_INDEX_COLUMNS = [f"{s}_health_index" for s in SUBSYSTEMS]

ROLLING_COLUMNS = (
    [f"{c}_roll_mean_{ROLL_WINDOW}" for c in ROLL_SENSORS]
    + [f"{c}_roll_std_{ROLL_WINDOW}" for c in ROLL_STD_SENSORS]
    + [f"{c}_delta" for c in DELTA_SENSORS]
)

FEATURE_COLUMNS = BASE_SENSORS + ROLLING_COLUMNS + HEALTH_INDEX_COLUMNS

# Baseline feature set for hypothesis H1 (raw sensors only, no engineered features).
RAW_FEATURE_COLUMNS = list(BASE_SENSORS)

TARGET_COLUMN = "will_fail_within_7"

# Reference attributes scraped from the data.gov catalog entry and joined in the enriched layer.
REFERENCE_COLUMNS = ["fault_modes", "operating_conditions", "n_fault_modes", "n_conditions", "fleet_train_units"]


def feature_description(name: str) -> str:
    """Human-readable description used by the feature registry and the data catalog."""
    if name in SENSOR_DICTIONARY:
        meta = SENSOR_DICTIONARY[name]
        return f"{meta['symbol']}: {meta['description']}, {meta['unit']}"
    if name.endswith("_health_index"):
        sub = name.replace("_health_index", "")
        members = [SENSOR_DICTIONARY[s]["symbol"] for s in BASE_SENSORS if SENSOR_DICTIONARY[s]["subsystem"] == sub]
        return f"Signed deviation of {sub} subsystem ({', '.join(members)}) from the healthy fleet reference, in std units"
    for suffix, label in ((f"_roll_mean_{ROLL_WINDOW}", "rolling mean"), (f"_roll_std_{ROLL_WINDOW}", "rolling std"), ("_delta", "cycle-to-cycle change")):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            window = f" over {ROLL_WINDOW} cycles" if "roll" in suffix else ""
            return f"{label}{window} of {SENSOR_DICTIONARY[base]['symbol']}"
    return name
