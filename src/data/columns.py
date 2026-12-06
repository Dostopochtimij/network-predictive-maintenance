"""Metric dictionary and feature definitions for the switch fleet (device x day)."""

from __future__ import annotations

KEY = ["device_id", "obs_date"]
TARGET_COLUMN = "will_fail_within_7"
ENTITY_PREFIX = "SW-"
ENTITY_PATTERN = r"^SW-\d{4}$"


def entity_id_for(device_id: int) -> str:
    return f"{ENTITY_PREFIX}{int(device_id):04d}"


# Daily aggregates of SNMP polling (every 5 minutes) and syslog events.
# kind: gauge (level) or counter (events per day); range: physically possible values,
# everything outside is a poller/sensor glitch.
METRIC_DICTIONARY: dict[str, dict] = {
    "temp_c": {"description": "Температура платы, максимум за сутки", "unit": "°C", "subsystem": "thermal", "kind": "gauge", "range": (-30, 95), "source": "SNMP entity sensor"},
    "cpu_avg_pct": {"description": "Средняя загрузка CPU", "unit": "%", "subsystem": "control", "kind": "gauge", "range": (0, 100), "source": "SNMP"},
    "cpu_max_pct": {"description": "Пиковая загрузка CPU", "unit": "%", "subsystem": "control", "kind": "gauge", "range": (0, 100), "source": "SNMP"},
    "mem_used_pct": {"description": "Занятая память", "unit": "%", "subsystem": "control", "kind": "gauge", "range": (0, 100), "source": "SNMP"},
    "uptime_h": {"description": "Время с последней загрузки (sysUpTime)", "unit": "ч", "subsystem": "power", "kind": "gauge", "range": (0, 24 * 365 * 15), "source": "SNMP"},
    "reboots": {"description": "Перезагрузки (cold/warm start в syslog)", "unit": "шт/сутки", "subsystem": "power", "kind": "counter", "range": (0, 100), "source": "syslog"},
    "port_flaps": {"description": "Переходы link up/down на портах доступа (флапы)", "unit": "шт/сутки", "subsystem": "ports", "kind": "counter", "range": (0, 10_000), "source": "syslog"},
    "uplink_flaps": {"description": "Флапы аплинка", "unit": "шт/сутки", "subsystem": "optics", "kind": "counter", "range": (0, 1000), "source": "syslog"},
    "storm_events": {"description": "Срабатывания storm control / loop detection", "unit": "шт/сутки", "subsystem": "ports", "kind": "counter", "range": (0, 10_000), "source": "syslog"},
    "crc_errors": {"description": "Ошибки CRC/FCS на всех портах (прирост ifInErrors)", "unit": "шт/сутки", "subsystem": "ports", "kind": "counter", "range": (0, 1e9), "source": "SNMP"},
    "cable_faults": {"description": "Порты с КЗ или обрывом пары по ночной диагностике кабеля", "unit": "портов", "subsystem": "ports", "kind": "counter", "range": (0, 52), "source": "cable diagnostics"},
    "stp_changes": {"description": "Изменения топологии STP/ERPS (перестроение кольца)", "unit": "шт/сутки", "subsystem": "optics", "kind": "counter", "range": (0, 1000), "source": "SNMP trap"},
    "uplink_util_avg_pct": {"description": "Средняя загрузка аплинка", "unit": "%", "subsystem": "traffic", "kind": "gauge", "range": (0, 100), "source": "SNMP ifHCInOctets"},
    "uplink_util_max_pct": {"description": "Пиковая загрузка аплинка", "unit": "%", "subsystem": "traffic", "kind": "gauge", "range": (0, 100), "source": "SNMP ifHCInOctets"},
    "sfp_rx_dbm": {"description": "Принимаемая оптическая мощность SFP (DDM)", "unit": "дБм", "subsystem": "optics", "kind": "gauge", "range": (-40, 5), "source": "SNMP DDM"},
    "sfp_tx_dbm": {"description": "Передаваемая оптическая мощность SFP (DDM)", "unit": "дБм", "subsystem": "optics", "kind": "gauge", "range": (-15, 5), "source": "SNMP DDM"},
    "poll_success_pct": {"description": "Доля успешных SNMP-опросов за сутки", "unit": "%", "subsystem": "power", "kind": "gauge", "range": (0, 100), "source": "poller"},
}
METRICS = list(METRIC_DICTIONARY)
COUNTER_METRICS = [m for m, v in METRIC_DICTIONARY.items() if v["kind"] == "counter"]
GAUGE_METRICS = [m for m, v in METRIC_DICTIONARY.items() if v["kind"] == "gauge"]
METRIC_RANGES = {m: v["range"] for m, v in METRIC_DICTIONARY.items()}

# NULL by design: the model has no such sensor/function or the uplink is copper.
STRUCTURAL_METRICS = {"temp_c": "temp_sensor", "sfp_rx_dbm": "ddm", "sfp_tx_dbm": "ddm", "cable_faults": "cable_diag"}
# Required in every streaming message: the poller's own measurement. The other metrics may be
# NULL (no sensor, SNMP timeout) and are imputed like in the batch cleaning.
REQUIRED_METRICS = ["poll_success_pct"]

ROLL_WINDOW = 7
LONG_WINDOW = 30
# anomaly_count_7d sums 7 readings, each of them needs its own 30-reading window
HISTORY_WINDOW = LONG_WINDOW + ROLL_WINDOW - 1

CURRENT_FEATURES = ["temp_c", "cpu_avg_pct", "mem_used_pct", "uplink_util_avg_pct", "poll_success_pct", "sfp_rx_dbm", "uptime_days_log"]
ROLLING_FEATURES = [
    "reboots_7d", "port_flaps_7d_log", "uplink_flaps_7d", "storm_events_7d_log", "crc_errors_7d_log",
    "cable_fault_days_7d", "stp_changes_7d", "temp_max_7d", "temp_trend_7d", "cpu_max_7d", "poll_loss_7d", "util_max_7d",
]
LONG_FEATURES = ["rx_drop_30d", "tx_drop_30d", "rx_trend_7d"]
STATIC_FEATURES = [
    "age_years", "outdoor_links", "no_grounding", "has_ups", "ring_member", "uplink_fiber",
    "site_attic", "site_basement", "site_node_room", "temp_available", "rx_available",
]
# Attributes that exist only thanks to web enrichment (vendor pages, weather API): hypothesis H4.
WEB_FEATURES = ["fanless", "temp_margin_c", "outdoor_temp_max_c", "thunder_3d", "thunder_days_30d"]
HEALTH_INDEX_COLUMNS = ["power_health_index", "thermal_health_index", "ports_health_index", "optics_health_index"]
ANOMALY_FEATURES = ["anomaly_count", "anomaly_count_7d"]

# Rolled features compared with the fleet profile of the same model (robust z-score);
# sign +1: a higher value is worse.
HEALTH_INDEX_MEMBERS: dict[str, list[tuple[str, int]]] = {
    "power": [("reboots_7d", 1), ("poll_loss_7d", 1), ("uptime_days_log", -1)],
    "thermal": [("temp_max_7d", 1), ("temp_trend_7d", 1)],
    "ports": [("port_flaps_7d_log", 1), ("crc_errors_7d_log", 1), ("storm_events_7d_log", 1), ("cable_fault_days_7d", 1)],
    "optics": [("rx_drop_30d", 1), ("uplink_flaps_7d", 1), ("stp_changes_7d", 1)],
}
ANOMALY_Z = 3.0

ENGINEERED_FEATURES = CURRENT_FEATURES + ROLLING_FEATURES + LONG_FEATURES + STATIC_FEATURES
ALL_FEATURES = ENGINEERED_FEATURES + WEB_FEATURES + HEALTH_INDEX_COLUMNS + ANOMALY_FEATURES

# Feature selection for the enriched layer (justified in notebooks/01_data_preparation.ipynb).
SELECTION_DROPPED: dict[str, str] = {
    "temp_c": "collinear with temp_max_7d (r = 0.90), weaker relation to the target",
    "mem_used_pct": "no relation to the target (ROC-AUC 0.50): memory leak of old firmware, not a failure mechanism",
    "util_max_7d": "no relation to the target (ROC-AUC 0.52): traffic peaks are not a failure mechanism",
}

FEATURE_COLUMNS = [c for c in ALL_FEATURES if c not in SELECTION_DROPPED]
NO_WEB_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c not in WEB_FEATURES]
# Baseline feature set for H1: the metrics of the current day only (no windows, no indices).
RAW_FEATURE_COLUMNS = METRICS + [c for c in STATIC_FEATURES]

LABEL_COLUMNS = ["days_to_failure", TARGET_COLUMN, "label_status"]

_FEATURE_TEXT = {
    "uptime_days_log": "log(1 + uptime в сутках)",
    "reboots_7d": "перезагрузки за 7 суток",
    "port_flaps_7d_log": "log(1 + флапы портов за 7 суток)",
    "uplink_flaps_7d": "флапы аплинка за 7 суток",
    "storm_events_7d_log": "log(1 + срабатывания storm control за 7 суток)",
    "crc_errors_7d_log": "log(1 + ошибки CRC за 7 суток)",
    "cable_fault_days_7d": "дни с КЗ/обрывом по диагностике кабеля за 7 суток",
    "stp_changes_7d": "перестроения топологии STP/ERPS за 7 суток",
    "temp_max_7d": "максимальная температура платы за 7 суток, °C",
    "temp_trend_7d": "тренд температуры: среднее 3 последних суток минус среднее 4 предыдущих, °C",
    "cpu_max_7d": "пиковая загрузка CPU за 7 суток, %",
    "poll_loss_7d": "доля неуспешных SNMP-опросов за 7 суток, %",
    "util_max_7d": "пиковая загрузка аплинка за 7 суток, %",
    "rx_drop_30d": "падение rx-мощности SFP от максимума за 30 суток, дБ",
    "tx_drop_30d": "падение tx-мощности SFP от максимума за 30 суток, дБ",
    "rx_trend_7d": "тренд rx-мощности SFP за 7 суток, дБ",
    "age_years": "возраст устройства, лет",
    "outdoor_links": "число внешних (межздановых) кабельных линий",
    "no_grounding": "нет заземления (1/0)",
    "has_ups": "есть ИБП (1/0)",
    "ring_member": "устройство в кольце STP/ERPS (1/0)",
    "uplink_fiber": "оптический аплинк (1/0)",
    "site_attic": "размещение: чердак (1/0)",
    "site_basement": "размещение: подвал (1/0)",
    "site_node_room": "размещение: узел связи (1/0)",
    "temp_available": "температура опрашивается для модели (1/0)",
    "rx_available": "DDM доступен: оптический аплинк и поддержка моделью (1/0)",
    "fanless": "пассивное охлаждение по даташиту (1/0)",
    "temp_margin_c": "запас до предельной рабочей температуры из даташита: T_max(spec) - temp_max_7d, °C",
    "outdoor_temp_max_c": "максимальная температура воздуха в регионе, °C (Open-Meteo)",
    "thunder_3d": "гроза в регионе за последние 3 суток (1/0, Open-Meteo)",
    "thunder_days_30d": "грозовых дней за 30 суток (Open-Meteo)",
    "anomaly_count": "число метрик с robust z > 3 относительно профиля парка той же модели",
    "anomaly_count_7d": "сумма anomaly_count за 7 суток",
}


def feature_description(name: str) -> str:
    """Human-readable description used by the feature registry, API schema and reports."""
    if name in METRIC_DICTIONARY:
        meta = METRIC_DICTIONARY[name]
        return f"{meta['description']}, {meta['unit']}"
    if name.endswith("_health_index"):
        sub = name.replace("_health_index", "")
        members = ", ".join(f for f, _ in HEALTH_INDEX_MEMBERS[sub])
        return f"Индекс здоровья подсистемы {sub}: среднее robust z ({members}) относительно профиля модели"
    return _FEATURE_TEXT.get(name, name)
