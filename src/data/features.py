"""Cleaning, labelling and feature engineering for switch failure prediction.

Batch ETL: `clean_telemetry` + `compute_features` (+ health indices) over the whole fleet.
Online path (Kafka consumer / API): `latest_device_features` over the last HISTORY_WINDOW
readings of one device gives the same vector as the batch code (tests compare both), so
training and serving features are identical.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.data.catalog import MODEL_CATALOG, SITE_TYPES
from src.data.columns import (
    ANOMALY_Z,
    COUNTER_METRICS,
    GAUGE_METRICS,
    HEALTH_INDEX_MEMBERS,
    LONG_WINDOW,
    METRIC_RANGES,
    METRICS,
    ROLL_WINDOW,
    STRUCTURAL_METRICS,
    TARGET_COLUMN,
)
from src.utils.config import settings

REFERENCE_STATS_PATH = "models/reference_stats.json"
FFILL_LIMIT = 3

DEVICE_ATTRIBUTES = [
    "device_id", "model", "site_type", "install_date", "uplink_fiber", "ring_member", "has_ups",
    "grounding_ok", "outdoor_links", "fanless", "spec_temp_max_c",
]


@dataclass
class CleaningLog:
    """Journal of cleaning steps (rows before/after and affected), stored in cleaned.cleaning_log."""

    steps: list[dict] = field(default_factory=list)

    def add(self, step: str, rule: str, before: int, after: int, affected: int, table: str = "switch_telemetry") -> None:
        self.steps.append(
            {"step_no": len(self.steps) + 1, "table_name": table, "step": step, "rule": rule, "rows_before": before, "rows_after": after, "rows_affected": int(affected)}
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


# --------------------------------------------------------------------------- categorical values

_MODEL_KEYS = {re.sub(r"[^0-9A-Z/]", "", m.upper()): m for m in MODEL_CATALOG}
_SITE_ALIASES = {
    "attic": "attic", "чердак": "attic",
    "stairwell": "stairwell", "подъезд": "stairwell",
    "basement": "basement", "подвал": "basement",
    "node_room": "node_room", "узел связи": "node_room",
}
_FAILURE_ALIASES = {
    "psu": "psu", "бп": "psu", "питание": "psu", "блок питания": "psu",
    "thermal": "thermal", "перегрев": "thermal", "вентилятор": "thermal",
    "port_surge": "port_surge", "гроза": "port_surge", "surge": "port_surge", "пробой портов": "port_surge",
    "optics": "optics", "sfp": "optics", "оптика": "optics", "деградация sfp": "optics",
    "unknown": "unknown", "не установлено": "unknown", "н/д": "unknown",
}


def normalize_model(value: str) -> str | None:
    """'d-link des3200-28 ' -> 'DES-3200-28' (vendor prefix, case, hyphens, spaces)."""
    key = re.sub(r"^(D-?LINK|TP-?LINK)", "", re.sub(r"\s+", "", str(value).upper()))
    return _MODEL_KEYS.get(re.sub(r"[^0-9A-Z/]", "", key))


def normalize_site_type(value: str) -> str | None:
    return _SITE_ALIASES.get(str(value).strip().lower())


def normalize_failure_mode(value: str) -> str:
    return _FAILURE_ALIASES.get(str(value).strip().lower(), "unknown")


def canonical_firmware(series: pd.Series) -> pd.Series:
    """'v4.39.b008' / '439B008' -> '4.39.B008': the most frequent spelling of the same version."""
    key = series.astype(str).str.upper().str.replace(r"^V", "", regex=True).str.replace(r"[^0-9A-Z]", "", regex=True)
    canonical = series.groupby(key).agg(lambda s: s.value_counts().index[0])
    return key.map(canonical)


# --------------------------------------------------------------------------- inventory and tickets


def clean_inventory(inv: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    log = log if log is not None else CleaningLog()
    out = inv.copy()
    n = len(out)
    out = out.drop_duplicates(subset=["device_id"], keep="last")
    log.add("deduplication", "unique device_id, keep last export", n, len(out), n - len(out), "device_inventory")

    raw_model, raw_site = out["model"].astype(str), out["site_type"].astype(str)
    out["model"] = raw_model.map(normalize_model)
    out["site_type"] = raw_site.map(normalize_site_type)
    changed = int(((out["model"] != raw_model) | (out["site_type"] != raw_site)).sum())
    log.add("categorical_normalization", "model: vendor prefix/case/hyphen; site_type: ru/en aliases", len(out), len(out), changed, "device_inventory")

    n = len(out)
    out = out.dropna(subset=["model", "site_type"])
    log.add("validation", "known model and site type", n, len(out), n - len(out), "device_inventory")

    out["vendor"] = out["model"].map(lambda m: MODEL_CATALOG[m]["vendor"])
    out["install_date"] = pd.to_datetime(out["install_date"]).dt.date
    out["decommission_date"] = pd.to_datetime(out["decommission_date"]).dt.date
    out["decommission_date"] = out["decommission_date"].where(out["decommission_date"].notna(), None)
    out["uplink_fiber"] = out["uplink_type"].astype(str).str.lower().eq("fiber")
    for col in ("ring_member", "has_ups", "grounding_ok"):
        out[col] = out[col].astype(str).str.lower().isin(["true", "1", "yes"])
    out["replaced_device_id"] = pd.to_numeric(out["replaced_device_id"], errors="coerce").astype("Int64")
    cols = ["device_id", "hostname", "site_id", "vendor", "model", "site_type", "install_date", "decommission_date",
            "uplink_fiber", "ring_member", "has_ups", "grounding_ok", "outdoor_links", "replaced_device_id"]
    return out[cols].sort_values("device_id").reset_index(drop=True)


def clean_tickets(tickets: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    log = log if log is not None else CleaningLog()
    out = tickets.copy()
    n = len(out)
    out = out.drop_duplicates(subset=["ticket_id"], keep="last")
    log.add("deduplication", "unique ticket_id", n, len(out), n - len(out), "failure_tickets")
    raw = out["failure_mode"].astype(str)
    out["failure_mode"] = raw.map(normalize_failure_mode)
    log.add("categorical_normalization", "free-text failure mode -> psu/thermal/port_surge/optics/unknown", len(out), len(out), int((out["failure_mode"] != raw).sum()), "failure_tickets")
    out["failure_date"] = pd.to_datetime(out["failure_date"]).dt.date
    return out.sort_values(["failure_date", "ticket_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------- telemetry


def compute_metric_reference(tel: pd.DataFrame) -> dict:
    """Medians of every metric per model and for the whole fleet (label-free, valid values only)."""
    per_model = {
        model: {m: (None if pd.isna(v) else float(v)) for m, v in grp[METRICS].median().items()}
        for model, grp in tel.groupby("model")
    }
    fleet = {m: float(v) for m, v in tel[METRICS].median().items()}
    return {"metrics": per_model, "metrics_fleet": fleet}


def _supported(df: pd.DataFrame, metric: str) -> pd.Series:
    """The device can report the metric: model capability, and a fiber uplink for DDM values."""
    capability = STRUCTURAL_METRICS[metric]
    supported = df["model"].map({m: bool(spec.get(capability)) for m, spec in MODEL_CATALOG.items()}).fillna(False).astype(bool)
    if metric.startswith("sfp_") and "uplink_fiber" in df.columns:
        supported &= df["uplink_fiber"].astype(bool)
    return supported


def impute_metrics(df: pd.DataFrame, reference: dict, structural: bool = False) -> pd.DataFrame:
    """Missing values: forward fill within a device (gaps up to FFILL_LIMIT readings) for gauges,
    zero for event counters, then the median of the model. With `structural=True` the
    structurally absent metrics (no sensor / no DDM) get the fleet median (neutral value)."""
    out = df.sort_values(["device_id", "obs_date"]).copy()
    medians = pd.DataFrame(reference["metrics"]).T.astype(float)
    measured_gauges = [c for c in GAUGE_METRICS if c not in STRUCTURAL_METRICS]
    out[measured_gauges] = out.groupby("device_id")[measured_gauges].ffill(limit=FFILL_LIMIT)
    for col in measured_gauges:
        out[col] = out[col].fillna(out["model"].map(medians[col])).fillna(reference["metrics_fleet"][col])
    counters = [c for c in COUNTER_METRICS if c not in STRUCTURAL_METRICS]
    out[counters] = out[counters].fillna(0)
    for col in STRUCTURAL_METRICS:
        supported = _supported(out, col)
        filled = out.groupby("device_id")[col].ffill(limit=FFILL_LIMIT)
        out[col] = filled.where(~supported | filled.notna(), out["model"].map(medians[col]))
        if structural:
            neutral = 0.0 if col in COUNTER_METRICS else reference["metrics_fleet"][col]
            out[col] = out[col].fillna(neutral)
    return out


def clean_telemetry(
    tel: pd.DataFrame, inventory: pd.DataFrame, log: CleaningLog | None = None, reference: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """Deduplication, referential/period validation, firmware normalization, invalid values,
    missing values, outlier flags. Returns the cleaned table and the metric reference."""
    log = log if log is not None else CleaningLog()
    out = tel.copy()
    out["obs_date"] = pd.to_datetime(out["obs_date"]).dt.date

    n = len(out)
    out = out.drop_duplicates(subset=["device_id", "obs_date"], keep="last")
    log.add("deduplication", "unique (device_id, obs_date), keep last poller write", n, len(out), n - len(out))

    n = len(out)
    inv = inventory.set_index("device_id")
    known = out["device_id"].isin(inv.index)
    out = out[known]
    installed = out["device_id"].map(inv["install_date"])
    removed = out["device_id"].map(inv["decommission_date"])
    in_life = (out["obs_date"] >= installed) & (removed.isna() | (out["obs_date"] < removed.fillna(date.max)))
    out = out[in_life]
    log.add("validation", "device in inventory, install_date <= obs_date < decommission_date", n, len(out), n - len(out))

    raw_fw = out["firmware"].astype(str)
    out["firmware"] = canonical_firmware(raw_fw)
    log.add("categorical_normalization", "firmware: case, 'v' prefix, dots -> canonical version", len(out), len(out), int((out["firmware"] != raw_fw).sum()))

    invalid = 0
    for col in METRICS:
        lo, hi = METRIC_RANGES[col]
        bad = out[col].notna() & ~out[col].between(lo, hi)
        invalid += int(bad.sum())
        out.loc[bad, col] = np.nan
    log.add("invalid_values", "outside physical range (sensor glitch, counter reset/overflow) -> NULL", len(out), len(out), invalid)

    out = out.merge(inventory[["device_id", "model", "uplink_fiber"]], on="device_id", how="left")
    if reference is None:
        reference = compute_metric_reference(out)
    structural = sum(int((out[col].isna() & ~_supported(out, col)).sum()) for col in STRUCTURAL_METRICS)
    n_missing = int(out[METRICS].isna().sum().sum()) - structural
    out = impute_metrics(out, reference)
    log.add("missing_values", f"gauges: ffill within device (limit {FFILL_LIMIT}) then model median; counters: 0; structural NULL kept ({structural} cells)", len(out), len(out), n_missing)

    flagged = pd.Series(False, index=out.index)
    for col in ("temp_c", "cpu_avg_pct", "poll_success_pct", "sfp_rx_dbm"):
        q1, q3 = out[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged |= (out[col] < q1 - 3 * iqr) | (out[col] > q3 + 3 * iqr)
    for col in ("reboots", "port_flaps", "uplink_flaps", "storm_events", "crc_errors", "cable_faults", "stp_changes"):
        flagged |= out[col] > out[col].quantile(0.995)
    out["is_outlier"] = flagged.to_numpy()
    log.add("outliers_flag", "gauges outside 3*IQR, counters above p99.5 (kept as failure precursors)", len(out), len(out), int(flagged.sum()))

    out["day_no"] = (pd.to_datetime(out["obs_date"]) - pd.Timestamp("2025-01-01")).dt.days + 1
    cols = ["device_id", "obs_date", "day_no", "firmware", *METRICS, "is_outlier"]
    return out[cols].sort_values(["device_id", "obs_date"]).reset_index(drop=True), reference


# --------------------------------------------------------------------------- features


def device_attributes(inventory: pd.DataFrame, specs: pd.DataFrame) -> pd.DataFrame:
    """Static attributes of every device joined with the scraped vendor specifications."""
    spec = specs[["model", "fanless", "spec_temp_max_c"]]
    return inventory.merge(spec, on="model", how="left")[DEVICE_ATTRIBUTES]


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Calendar-based weather features (the same for every device on a date)."""
    w = weather.sort_values("date").set_index(pd.to_datetime(weather.sort_values("date")["date"]))
    thunder = w["thunderstorm"].astype(bool).astype(float).asfreq("D", fill_value=0.0)
    out = pd.DataFrame(
        {
            "outdoor_temp_max_c": w["temp_max_c"].asfreq("D").ffill(),
            "thunder_3d": thunder.rolling(3, min_periods=1).max(),
            "thunder_days_30d": thunder.rolling(30, min_periods=1).sum(),
        }
    )
    out.index = out.index.date
    out.index.name = "obs_date"
    return out.reset_index()


def _group_rolling(df: pd.DataFrame, cols: list[str], fn: str, window: int) -> pd.DataFrame:
    """Row-based rolling window within each device, in row order (requires a unique index)."""
    rolled = getattr(df.groupby("device_id", sort=False)[cols].rolling(window, min_periods=1), fn)()
    return rolled.reset_index(level=0, drop=True).sort_index()


def _trend(df: pd.DataFrame, col: str) -> pd.Series:
    """Mean of the last 3 readings minus the mean of the 4 readings before them."""
    recent = _group_rolling(df, [col], "mean", 3)[col]
    shifted = df[["device_id"]].assign(**{col: df.groupby("device_id", sort=False)[col].shift(3)})
    before = _group_rolling(shifted, [col], "mean", 4)[col]
    return (recent - before).fillna(0.0)


def compute_features(tel: pd.DataFrame, devices: pd.DataFrame, weather: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Windows over the previous readings of the same device (row based, min_periods=1),
    static attributes, web enrichment and, when the reference has a feature profile,
    subsystem health indices and anomaly counts. Uses only past and current readings.
    `weather` is the daily weather table or its precomputed `weather_features`."""
    df = tel.drop(columns=[c for c in ("model", "uplink_fiber") if c in tel.columns]).merge(devices, on="device_id", how="left")
    df = impute_metrics(df, reference, structural=True)
    df = df.sort_values(["device_id", "obs_date"]).reset_index(drop=True)

    df["uptime_days_log"] = np.log1p(df["uptime_h"] / 24)
    df["_cable_day"] = (df["cable_faults"] > 0).astype(float)
    sums = _group_rolling(df, ["reboots", "port_flaps", "uplink_flaps", "storm_events", "crc_errors", "_cable_day", "stp_changes"], "sum", ROLL_WINDOW)
    maxes = _group_rolling(df, ["temp_c", "cpu_max_pct", "uplink_util_max_pct"], "max", ROLL_WINDOW)
    long_max = _group_rolling(df, ["sfp_rx_dbm", "sfp_tx_dbm"], "max", LONG_WINDOW)
    df["reboots_7d"] = sums["reboots"]
    df["port_flaps_7d_log"] = np.log1p(sums["port_flaps"])
    df["uplink_flaps_7d"] = sums["uplink_flaps"]
    df["storm_events_7d_log"] = np.log1p(sums["storm_events"])
    df["crc_errors_7d_log"] = np.log1p(sums["crc_errors"])
    df["cable_fault_days_7d"] = sums["_cable_day"]
    df["stp_changes_7d"] = sums["stp_changes"]
    df["temp_max_7d"] = maxes["temp_c"]
    df["temp_trend_7d"] = _trend(df, "temp_c")
    df["cpu_max_7d"] = maxes["cpu_max_pct"]
    df["poll_loss_7d"] = 100 - _group_rolling(df, ["poll_success_pct"], "mean", ROLL_WINDOW)["poll_success_pct"]
    df["util_max_7d"] = maxes["uplink_util_max_pct"]
    df["rx_drop_30d"] = long_max["sfp_rx_dbm"] - df["sfp_rx_dbm"]
    df["tx_drop_30d"] = long_max["sfp_tx_dbm"] - df["sfp_tx_dbm"]
    df["rx_trend_7d"] = _trend(df, "sfp_rx_dbm")

    obs = pd.to_datetime(df["obs_date"])
    df["age_years"] = (obs - pd.to_datetime(df["install_date"])).dt.days / 365.25
    df["no_grounding"] = (~df["grounding_ok"].astype(bool)).astype(float)
    for col in ("has_ups", "ring_member", "uplink_fiber", "fanless"):
        df[col] = df[col].astype(bool).astype(float)
    df["outdoor_links"] = df["outdoor_links"].astype(float)
    for site in SITE_TYPES:
        if site != "stairwell":
            df[f"site_{site}"] = (df["site_type"] == site).astype(float)
    df["temp_available"] = df["model"].map({m: float(s["temp_sensor"]) for m, s in MODEL_CATALOG.items()})
    df["rx_available"] = df["model"].map({m: float(s["ddm"]) for m, s in MODEL_CATALOG.items()}) * df["uplink_fiber"]
    df["temp_margin_c"] = df["spec_temp_max_c"].astype(float) - df["temp_max_7d"]

    wf = weather if "thunder_3d" in weather.columns else weather_features(weather)
    df = df.merge(wf, on="obs_date", how="left")
    df = df.drop(columns="_cable_day")
    if "features" in reference:
        df = add_health_indices(df, reference)
    return df


def compute_feature_reference(df: pd.DataFrame) -> dict:
    """Robust profile (median, scale) of the health-index member features per model, label-free.
    scale = max(1.4826 * MAD, 0.5 * std, 0.05): counters have MAD = 0 on most days."""
    members = sorted({f for group in HEALTH_INDEX_MEMBERS.values() for f, _ in group})
    profile = {}
    for model, grp in df.groupby("model"):
        stats = {}
        for f in members:
            values = grp[f].astype(float)
            med = float(values.median())
            mad = float((values - med).abs().median()) * 1.4826
            stats[f] = [med, max(mad, 0.5 * float(values.std() or 0.0), 0.05)]
        profile[model] = stats
    return profile


def add_health_indices(df: pd.DataFrame, reference: dict) -> pd.DataFrame:
    out = df.copy()
    profile = reference["features"]
    z_cols = []
    for sub, members in HEALTH_INDEX_MEMBERS.items():
        zs = []
        for feat, sign in members:
            center = out["model"].map({m: p[feat][0] for m, p in profile.items()})
            scale = out["model"].map({m: p[feat][1] for m, p in profile.items()})
            z = sign * (out[feat] - center) / scale
            out[f"_z_{feat}"] = z
            zs.append(z)
            z_cols.append(f"_z_{feat}")
        out[f"{sub}_health_index"] = np.mean(zs, axis=0)
    out["anomaly_count"] = (out[z_cols] > ANOMALY_Z).sum(axis=1).astype(float)
    out = out.drop(columns=z_cols)
    out["anomaly_count_7d"] = _group_rolling(out, ["anomaly_count"], "sum", ROLL_WINDOW)["anomaly_count"]
    return out


# --------------------------------------------------------------------------- labels and split


def add_labels(df: pd.DataFrame, tickets: pd.DataFrame, period_end: date, horizon: int | None = None) -> pd.DataFrame:
    """days_to_failure = next failure ticket of the device after obs_date; positive if <= horizon.
    Rows of devices without a failure in the last `horizon` days of the period are censored
    (the outcome is not known yet) and get NULL label."""
    horizon = horizon or settings.failure_horizon
    out = df.copy()
    out["_obs"] = pd.to_datetime(out["obs_date"])
    tk = tickets[["device_id", "failure_date"]].copy()
    tk["device_id"] = tk["device_id"].astype(out["device_id"].dtype)  # an empty ticket file reads as object
    tk["_fail"] = pd.to_datetime(tk["failure_date"])
    out = out.sort_values("_obs")
    merged = pd.merge_asof(
        out, tk.sort_values("_fail")[["device_id", "_fail"]], left_on="_obs", right_on="_fail",
        by="device_id", direction="forward", allow_exact_matches=False,
    )
    days = (merged["_fail"] - merged["_obs"]).dt.days
    merged["days_to_failure"] = days.astype("Int64")
    positive = days.le(horizon).fillna(False)
    known = positive | (merged["_obs"] <= pd.Timestamp(period_end) - pd.Timedelta(days=horizon))
    merged[TARGET_COLUMN] = positive.astype("Int64").where(known)
    merged["label_status"] = np.where(known, "known", "censored")
    return merged.drop(columns=["_obs", "_fail"]).sort_values(["device_id", "obs_date"]).reset_index(drop=True)


def train_test_device_split(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by device so that no device history leaks between train and test."""
    devices = sorted(df["device_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(devices)
    test = set(devices[: max(1, int(len(devices) * test_ratio))])
    return df[~df["device_id"].isin(test)].copy(), df[df["device_id"].isin(test)].copy()


# --------------------------------------------------------------------------- reference persistence


def save_reference_stats(stats: dict, path: str = REFERENCE_STATS_PATH) -> None:
    target = settings.resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def load_reference_stats(path: str = REFERENCE_STATS_PATH) -> dict:
    return json.loads(settings.resolve_path(path).read_text(encoding="utf-8"))


def suspected_subsystem(vector: dict[str, float]) -> str:
    """Subsystem with the worst health index: a hint for the field engineer.

    A board at or above the datasheet temperature limit is reported as thermal: overheating
    shows up as reboots and lost polls, and their narrow healthy spread makes the power index
    larger than the thermal one."""
    margin = vector.get("temp_margin_c")
    if vector.get("temp_available", 0.0) >= 1 and margin is not None and margin <= 0:
        return "thermal"
    scores = {sub: vector.get(f"{sub}_health_index", 0.0) for sub in HEALTH_INDEX_MEMBERS}
    return max(scores, key=scores.get)


# --------------------------------------------------------------------------- online path (one device)


def _ffill(x: np.ndarray, limit: int) -> np.ndarray:
    out = x.copy()
    last, gap = np.nan, 0
    for i, v in enumerate(out):
        if np.isnan(v):
            gap += 1
            if gap <= limit:
                out[i] = last
        else:
            last, gap = v, 0
    return out


def _rolling(x: np.ndarray, window: int, fn) -> np.ndarray:
    """Trailing window with min_periods=1 (input without NaN)."""
    padded = np.concatenate([np.full(window - 1, np.nan), x])
    return fn(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def latest_device_features(
    history: list[dict], attrs: dict, weather: dict[date, tuple[float, float, float]], reference: dict
) -> tuple[dict[str, float], dict[str, float | None]]:
    """Feature vector of the last reading of one device, numerically equal to `compute_features`
    (checked by tests) but without pandas overhead (~1 ms instead of ~60 ms per reading).

    history: up to HISTORY_WINDOW readings ordered by obs_date, the previous ones cleaned,
    the last one raw (None for missing). weather: date -> (outdoor_temp_max_c, thunder_3d, thunder_days_30d).
    Returns the feature vector and the cleaned last reading (structural NULLs kept) for the history.
    """
    model = attrs["model"]
    spec = MODEL_CATALOG[model]
    fiber = bool(attrs["uplink_fiber"])
    medians = reference["metrics"].get(model, {})
    fleet = reference["metrics_fleet"]
    n = len(history)
    cleaned: dict[str, np.ndarray] = {}
    values: dict[str, np.ndarray] = {}
    for m in METRICS:
        x = np.array([np.nan if r.get(m) is None else float(r[m]) for r in history], dtype=float)
        if m in STRUCTURAL_METRICS:
            supported = bool(spec.get(STRUCTURAL_METRICS[m])) and (fiber or not m.startswith("sfp_"))
            x = _ffill(x, FFILL_LIMIT)
            med = medians.get(m)
            if supported and med is not None:
                x = np.where(np.isnan(x), float(med), x)
            cleaned[m] = x
            neutral = 0.0 if m in COUNTER_METRICS else float(fleet[m])
            values[m] = np.where(np.isnan(x), neutral, x)
        elif m in COUNTER_METRICS:
            cleaned[m] = values[m] = np.nan_to_num(x, nan=0.0)
        else:
            x = _ffill(x, FFILL_LIMIT)
            med = medians.get(m)
            if med is not None:
                x = np.where(np.isnan(x), float(med), x)
            cleaned[m] = values[m] = np.where(np.isnan(x), float(fleet[m]), x)

    def rsum(col, w=ROLL_WINDOW):
        return _rolling(values[col], w, np.nansum)

    def rmax(col, w=ROLL_WINDOW):
        return _rolling(values[col], w, np.nanmax)

    def trend(col):
        recent = _rolling(values[col], 3, np.nanmean)
        shifted = np.concatenate([np.full(3, np.nan), values[col][:-3]]) if n > 3 else np.full(n, np.nan)
        padded = np.concatenate([np.full(3, np.nan), shifted])
        windows = np.lib.stride_tricks.sliding_window_view(padded, 4)
        valid = (~np.isnan(windows)).sum(axis=1)
        before = np.divide(np.nansum(windows, axis=1), valid, out=np.full(n, np.nan), where=valid > 0)
        return np.nan_to_num(recent - before, nan=0.0)

    f: dict[str, np.ndarray] = {
        "temp_c": values["temp_c"],
        "cpu_avg_pct": values["cpu_avg_pct"],
        "mem_used_pct": values["mem_used_pct"],
        "uplink_util_avg_pct": values["uplink_util_avg_pct"],
        "poll_success_pct": values["poll_success_pct"],
        "sfp_rx_dbm": values["sfp_rx_dbm"],
        "uptime_days_log": np.log1p(values["uptime_h"] / 24),
        "reboots_7d": rsum("reboots"),
        "port_flaps_7d_log": np.log1p(rsum("port_flaps")),
        "uplink_flaps_7d": rsum("uplink_flaps"),
        "storm_events_7d_log": np.log1p(rsum("storm_events")),
        "crc_errors_7d_log": np.log1p(rsum("crc_errors")),
        "cable_fault_days_7d": _rolling((values["cable_faults"] > 0).astype(float), ROLL_WINDOW, np.nansum),
        "stp_changes_7d": rsum("stp_changes"),
        "temp_max_7d": rmax("temp_c"),
        "temp_trend_7d": trend("temp_c"),
        "cpu_max_7d": rmax("cpu_max_pct"),
        "poll_loss_7d": 100 - _rolling(values["poll_success_pct"], ROLL_WINDOW, np.nanmean),
        "util_max_7d": rmax("uplink_util_max_pct"),
        "rx_drop_30d": rmax("sfp_rx_dbm", LONG_WINDOW) - values["sfp_rx_dbm"],
        "tx_drop_30d": rmax("sfp_tx_dbm", LONG_WINDOW) - values["sfp_tx_dbm"],
        "rx_trend_7d": trend("sfp_rx_dbm"),
    }
    last_date = date.fromisoformat(str(history[-1]["obs_date"])[:10])
    install = date.fromisoformat(str(attrs["install_date"])[:10])
    static = {
        "age_years": (last_date - install).days / 365.25,
        "outdoor_links": float(attrs["outdoor_links"]),
        "no_grounding": float(not bool(attrs["grounding_ok"])),
        "has_ups": float(bool(attrs["has_ups"])),
        "ring_member": float(bool(attrs["ring_member"])),
        "uplink_fiber": float(fiber),
        "temp_available": float(spec["temp_sensor"]),
        "rx_available": float(spec["ddm"]) * float(fiber),
        "fanless": float(bool(attrs["fanless"])),
        "temp_margin_c": float(attrs["spec_temp_max_c"]) - float(f["temp_max_7d"][-1]),
        **{f"site_{s}": float(attrs["site_type"] == s) for s in SITE_TYPES if s != "stairwell"},
    }
    outdoor, thunder_3d, thunder_30d = weather.get(last_date, (np.nan, np.nan, np.nan))
    static.update(outdoor_temp_max_c=float(outdoor), thunder_3d=float(thunder_3d), thunder_days_30d=float(thunder_30d))

    vector = {k: float(v[-1]) for k, v in f.items()}
    vector.update(static)
    if "features" in reference:
        profile = reference["features"][model]
        anomalies = np.zeros(n)
        for sub, members in HEALTH_INDEX_MEMBERS.items():
            zs = []
            for feat, sign in members:
                center, scale = profile[feat]
                z = sign * (f[feat] - center) / scale
                anomalies += z > ANOMALY_Z
                zs.append(z[-1])
            vector[f"{sub}_health_index"] = float(np.mean(zs))
        vector["anomaly_count"] = float(anomalies[-1])
        vector["anomaly_count_7d"] = float(anomalies[-ROLL_WINDOW:].sum())
    last = {m: (None if np.isnan(cleaned[m][-1]) else float(cleaned[m][-1])) for m in METRICS}
    return vector, last
