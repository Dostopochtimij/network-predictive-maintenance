"""Synthetic fleet of access switches: daily SNMP/syslog telemetry and service desk failure tickets.

There is no public labelled dataset of switch failures, so the fleet is simulated from the
failure mechanisms seen in operation of D-Link DES and TP-Link JetStream switches. The
simulation is driven by real external data: the 2025 weather of the fleet region (heat waves
and thunderstorm days from Open-Meteo) and the vendor specifications of the models.

Failure mechanisms (each one has precursors in the telemetry during the degradation period):
- psu:        power supply degradation (capacitors) -> spontaneous reboots, SNMP poll loss;
- thermal:    fan failure or thermal aging of fanless boxes in hot attics -> temperature rise,
              CRC errors and port flaps;
- port_surge: lightning surge through outdoor cables (worse without grounding) -> intermittent
              short/open in cable diagnostics, storm control triggers, CRC errors, port flaps;
- optics:     SFP laser degradation (faster with too strong received signal) -> falling rx/tx
              power, uplink flaps and STP topology changes (ring reroutes);
- sudden:     failures without precursors (and instant lightning kills), the recall ceiling.
Confounders without failures: client loops (storms, CPU), building power outages (reboots),
firmware upgrades (reboot), a memory leak in old firmware, bad client cables, heat waves.

The raw files get the data quality problems of a real poller: duplicates, missing days,
SNMP timeouts, sensor glitches, counter resets and inconsistent spelling of categories.

Run: python -m src.data.simulator
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.catalog import MODEL_CATALOG, load_weather_snapshot
from src.utils.config import PROJECT_ROOT

logger = logging.getLogger("simulator")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
START, HIST_END, OPS_END = date(2025, 1, 1), date(2025, 12, 31), date(2026, 1, 31)
N_SITES = 500
SEED = 42

INVENTORY_FILE = "inventory.csv"
TELEMETRY_FILES = {"HIST": "telemetry_2025.csv", "OPS": "telemetry_2026_01.csv"}
TICKET_FILES = {"HIST": "tickets_2025.csv", "OPS": "tickets_2026_01.csv"}

TELEMETRY_COLUMNS = [
    "device_id", "obs_date", "firmware", "temp_c", "cpu_avg_pct", "cpu_max_pct", "mem_used_pct",
    "uptime_h", "reboots", "port_flaps", "uplink_flaps", "storm_events", "crc_errors", "cable_faults",
    "stp_changes", "uplink_util_avg_pct", "uplink_util_max_pct", "sfp_rx_dbm", "sfp_tx_dbm", "poll_success_pct",
]

ACCESS_MODEL_WEIGHTS = {
    "DES-3200-28": 0.32, "DES-1210-28/ME": 0.22, "DES-1228/ME": 0.13, "DES-3052": 0.11,
    "DES-1100-24": 0.11, "T2600G-28TS": 0.11,
}
FIRMWARE = {
    "DES-3200-28": ["4.39.B008", "4.48.B003", "4.56.B004"],
    "DES-1210-28/ME": ["6.07.B048", "6.13.B009", "7.04.B018"],
    "DES-1228/ME": ["2.60.B004", "2.70.B008"],
    "DES-3052": ["1.00.B33", "1.00.B36"],
    "DES-1100-24": ["1.00.010", "1.01.016"],
    "T2600G-28TS": ["2.0.0 Build 20200115", "3.0.5 Build 20220920"],
    "T2700G-28TQ": ["2.0.1 Build 20190716", "3.0.3 Build 20220830"],
}
SITE_TYPE_P = {"attic": 0.33, "stairwell": 0.37, "basement": 0.20, "node_room": 0.10}
GROUNDING_P = {"attic": 0.55, "stairwell": 0.7, "basement": 0.8, "node_room": 1.0}
OUTDOOR_LAMBDA = {"attic": 1.8, "stairwell": 0.5, "basement": 0.3, "node_room": 0.0}
PSU_SITE = {"attic": 1.6, "stairwell": 1.0, "basement": 1.4, "node_room": 0.4}
DISTRICTS = ["sev", "yug", "zap", "vos", "cen"]
CPU_BASE = {"DES-1100-24": 8, "DES-1228/ME": 12, "DES-3200-28": 15, "DES-1210-28/ME": 14, "DES-3052": 18, "T2600G-28TS": 10, "T2700G-28TQ": 20}

TICKET_TEXT = {
    "psu": (["БП", "питание", "PSU", "блок питания"], "device_replaced", "Перезагрузки, затем нет связи. Вздутые конденсаторы БП, замена коммутатора"),
    "thermal": (["перегрев", "Перегрев", "thermal", "вентилятор"], "device_replaced", "Перегрев, зависания портов, замена коммутатора"),
    "port_surge": (["гроза", "Гроза", "surge", "пробой портов"], "device_replaced", "После грозы выгорели порты, замена коммутатора"),
    "optics": (["SFP", "оптика", "sfp", "деградация SFP"], "sfp_replaced", "Падение уровня сигнала, аплинк флапает, замена SFP-модуля"),
    "sudden": (["не установлено", "н/д", "unknown"], "device_replaced", "Внезапная потеря связи, коммутатор не включается, замена"),
}


@dataclass
class Site:
    site_id: int
    hostname: str
    site_type: str
    grounding_ok: bool
    outdoor_links: int
    has_ups: bool
    building_outage_rate: float


@dataclass
class Device:
    device_id: int
    site: Site
    model: str
    install_date: date
    firmware: str
    uplink_fiber: bool
    ring_member: bool
    predecessor: int | None
    rx_base: float = 0.0
    tx_base: float = 0.0
    hot_link: bool = False
    self_heat: float = 0.0
    cpu_base: float = 0.0
    mem_base: float = 0.0
    util_base: float = 0.0
    flap_base: float = 0.0
    crc_base: float = 0.0
    bad_cable: bool = False
    active_ports: int = 0
    state: dict = field(default_factory=dict)

    @property
    def spec(self) -> dict:
        return MODEL_CATALOG[self.model]

    @property
    def leaky(self) -> bool:
        return self.firmware == FIRMWARE[self.model][0]


def _new_site(rng: np.random.Generator, site_id: int) -> Site:
    site_type = str(rng.choice(list(SITE_TYPE_P), p=list(SITE_TYPE_P.values())))
    return Site(
        site_id=site_id,
        hostname=f"sw-{DISTRICTS[site_id % len(DISTRICTS)]}-{site_id:03d}",
        site_type=site_type,
        grounding_ok=bool(rng.random() < GROUNDING_P[site_type]),
        outdoor_links=int(rng.poisson(OUTDOOR_LAMBDA[site_type])),
        has_ups=bool(rng.random() < (1.0 if site_type == "node_room" else 0.12)),
        building_outage_rate=float(rng.uniform(1 / 150, 1 / 60)),
    )


def _new_device(rng: np.random.Generator, device_id: int, site: Site, install: date | None, model: str | None = None, predecessor: int | None = None) -> Device:
    if model is None:
        if site.site_type == "node_room":
            model = "T2700G-28TQ" if rng.random() < 0.7 else "T2600G-28TS"
        else:
            model = str(rng.choice(list(ACCESS_MODEL_WEIGHTS), p=list(ACCESS_MODEL_WEIGHTS.values())))
    spec = MODEL_CATALOG[model]
    if install is None:
        install = START - timedelta(days=int(rng.uniform(200, 13 * 365)))
        firmware = str(rng.choice(FIRMWARE[model]))
    else:
        firmware = FIRMWARE[model][-1]
    fiber = spec["sfp_slots"] > 0 and (spec["role"] == "aggregation" or rng.random() < 0.75)
    hot = fiber and rng.random() < 0.1
    return Device(
        device_id=device_id,
        site=site,
        model=model,
        install_date=install,
        firmware=firmware,
        uplink_fiber=fiber,
        ring_member=fiber and (spec["role"] == "aggregation" or rng.random() < 0.5),
        predecessor=predecessor,
        rx_base=float(-rng.uniform(1.5, 3.5) if hot else -rng.uniform(4, 15)),
        tx_base=float(-rng.uniform(2, 6)),
        hot_link=bool(hot),
        self_heat=float((16 if spec["fanless"] else 9) + rng.normal(0, 1.5)),
        cpu_base=float(CPU_BASE[model] + rng.normal(0, 3)),
        mem_base=float(rng.uniform(30, 50)),
        util_base=float(rng.uniform(25, 60) if spec["role"] == "aggregation" else rng.uniform(8, 45)),
        flap_base=float(spec["ports"] * 0.02 * rng.lognormal(0, 0.6)),
        crc_base=float(rng.uniform(1.5, 5.0)),
        bad_cable=bool(rng.random() < 0.15),
        active_ports=int(spec["ports"] * rng.uniform(0.5, 0.95)),
        state={"uptime": float(rng.uniform(24, 24 * 120)), "since_reboot": float(rng.uniform(1, 120))},
    )


def _ambient(site_type: str, t_out: float) -> float:
    if site_type == "attic":
        return 0.8 * t_out + 6
    if site_type == "stairwell":
        return 16 + 0.2 * t_out
    if site_type == "basement":
        return 12 + 0.12 * t_out
    return 23.0


def _age_years(device: Device, day: date) -> float:
    return (day - device.install_date).days / 365.25


def _onset(rng: np.random.Generator, dev: Device, day: date, t_dev: float, t_out: float, thunder: bool) -> tuple[str, int] | None:
    """Daily hazard of the start of a degradation; returns (mode, lead days to failure)."""
    age = _age_years(dev, day)
    site = dev.site
    if thunder:
        p_surge = 0.0018 * (1 + site.outdoor_links) * (1 if site.grounding_ok else 3) * (1.4 if site.site_type == "attic" else 1)
        if rng.random() < p_surge:
            return ("port_surge", 1) if rng.random() < 0.2 else ("port_surge", int(rng.integers(5, 29)))
    cold_attic = 2.0 if site.site_type == "attic" and t_out < -5 else 1.0
    psu = 0.00009 * (1 + 0.12 * age) * PSU_SITE[site.site_type] * (0.5 if site.has_ups else 1.0) * cold_attic
    thermal = 0.00012 * 2 ** ((t_dev - 42) / 6) + (0.0002 * (1 + 0.1 * age) if not dev.spec["fanless"] else 0.0)
    optics = 0.0001 * (1 + 0.08 * age) * (3 if dev.hot_link else 1) if dev.uplink_fiber else 0.0
    sudden = 0.00003
    u = rng.random()
    for mode, h, lead in (
        ("psu", psu, (10, 41)),
        ("thermal", thermal, (8, 31)),
        ("optics", optics, (10, 46)),
        ("sudden", sudden, (1, 2)),
    ):
        if u < h:
            return mode, int(rng.integers(*lead))
        u -= h
    return None


def _simulate_day(rng: np.random.Generator, dev: Device, d: int, day: date, weather: pd.Series, thunder_recent: bool) -> dict:
    st, site, spec = dev.state, dev.site, dev.spec
    mode = st.get("mode")
    p = 0.0
    if mode is not None:
        p = min(1.0, max(0.0, (d - st["onset"]) / max(1, st["fail_day"] - st["onset"])))
    s = 0.35 + 0.65 * p if mode not in (None, "sudden") else 0.0
    on = lambda m: 1.0 if mode == m else 0.0  # noqa: E731

    loop = st.get("loop_days", 0) > 0
    if not loop and rng.random() < 1 / 120:
        st["loop_days"] = int(rng.integers(1, 5))
        loop = True
    transient = st.get("transient_days", 0) > 0
    if thunder_recent and not transient and mode is None:
        p_tr = 0.0072 * (1 + site.outdoor_links) * (1 if site.grounding_ok else 3)
        if rng.random() < p_tr:
            st["transient_days"] = int(rng.integers(1, 4))
            transient = True

    weekend = day.weekday() >= 5
    growth = 1 + 0.12 * (d / 365)
    util = dev.util_base * growth * (1.15 if weekend else 1.0) + rng.normal(0, 3)
    util = float(np.clip(util, 0.5, 98))

    ac_failure = site.site_type == "node_room" and rng.random() < 0.003
    amb = _ambient(site.site_type, float(weather["temp_max_c"])) + rng.normal(0, 0.8) + (7 if ac_failure else 0)
    fan = not spec["fanless"]
    temp = amb + dev.self_heat + 0.04 * util + rng.normal(0, 0.7)
    temp += 2.5 * s * on("psu") + (14 if fan else 8) * s * on("thermal")

    reboots = int(rng.poisson(0.45 * s**2)) if mode == "psu" else 0
    reboots += int(rng.poisson(0.15 * s**3)) if mode == "thermal" else 0
    outage_p = site.building_outage_rate * (4 if float(weather["wind_gust_kmh"]) > 60 else 1)
    if rng.random() < outage_p and not (site.has_ups and rng.random() < 0.8):
        reboots += 1
    if rng.random() < 0.3 / 365:
        reboots += 1
        dev.firmware = FIRMWARE[dev.model][-1]
    if reboots:
        st["uptime"] = float(rng.uniform(1, 23))
        st["since_reboot"] = 0.0
    else:
        st["uptime"] += 24
        st["since_reboot"] += 1

    cpu = dev.cpu_base + 0.15 * util + rng.normal(0, 2) + 25 * loop + 12 * s * on("port_surge") + 5 * s * on("thermal")
    cpu = float(np.clip(cpu, 1, 100))
    cpu_max = float(np.clip(cpu + rng.exponential(8) + 40 * (reboots > 0) + 40 * loop, cpu, 100))
    mem = dev.mem_base + (0.05 * st["since_reboot"] if dev.leaky else 0) + rng.normal(0, 0.8)

    port_flaps = int(rng.poisson(dev.flap_base)) + reboots * dev.active_ports
    port_flaps += int(rng.poisson(6)) * loop + int(rng.poisson(15 * s)) * int(mode == "port_surge")
    port_flaps += int(rng.poisson(5 * s)) * int(mode == "thermal") + int(rng.poisson(8)) * transient
    uplink_flaps = int(rng.poisson(0.03)) + reboots + int(rng.poisson(0.05 + 2.5 * s**3)) * int(mode == "optics")
    storm = int(rng.poisson(0.15)) + int(rng.poisson(25)) * loop + int(rng.poisson(6 * s)) * int(mode == "port_surge") + int(rng.poisson(3)) * transient
    crc_mult = 1 + 30 * s * on("port_surge") + 20 * s**2 * on("optics") + 6 * s * on("thermal") + 15 * transient
    crc = int(rng.lognormal(dev.crc_base, 1.0) * crc_mult)

    cable = int(dev.bad_cable and rng.random() < 0.5) + int(rng.random() < 0.01)
    if mode == "port_surge" and rng.random() < 0.3 + 0.6 * s:
        cable += 1 + int(rng.poisson(2 * s))
    if transient and rng.random() < 0.7:
        cable += 1 + int(rng.poisson(1))

    stp = 0
    if dev.ring_member:
        stp = int(rng.poisson(0.08)) + uplink_flaps + int(rng.poisson(2.5 * s**3)) * int(mode == "optics")

    rx = tx = None
    if dev.uplink_fiber:
        rx = dev.rx_base + rng.normal(0, 0.15) - 0.02 * (temp - 40) - st.get("rx_drop", 0.0) * s**1.2 * on("optics")
        tx = dev.tx_base + rng.normal(0, 0.1) - 2.5 * s**1.5 * on("optics")

    poll = 100 - rng.exponential(0.3) - 15 * s**2 * rng.uniform(0.3, 1) * on("psu") - 6 * s**3 * on("thermal") - loop * rng.uniform(0, 10)

    for key in ("loop_days", "transient_days"):
        if st.get(key, 0) > 0:
            st[key] -= 1
    return {
        "device_id": dev.device_id,
        "obs_date": day,
        "firmware": dev.firmware,
        "temp_c": round(temp, 1) if spec["temp_sensor"] else None,
        "cpu_avg_pct": round(cpu, 1),
        "cpu_max_pct": round(cpu_max, 1),
        "mem_used_pct": round(float(np.clip(mem, 5, 99)), 1),
        "uptime_h": round(st["uptime"], 1),
        "reboots": reboots,
        "port_flaps": port_flaps,
        "uplink_flaps": uplink_flaps,
        "storm_events": storm,
        "crc_errors": crc,
        "cable_faults": cable if spec["cable_diag"] else None,
        "stp_changes": stp,
        "uplink_util_avg_pct": round(util, 1),
        "uplink_util_max_pct": round(float(np.clip(util + 20 + rng.exponential(10), util, 100)), 1),
        "sfp_rx_dbm": round(rx, 2) if rx is not None and spec["ddm"] else None,
        "sfp_tx_dbm": round(tx, 2) if tx is not None and spec["ddm"] else None,
        "poll_success_pct": round(float(np.clip(poll, 0, 100)), 1),
    }


def simulate_fleet(n_sites: int = N_SITES, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Clean simulation: inventory, daily telemetry and failure tickets for START..OPS_END."""
    rng = np.random.default_rng(seed)
    weather = load_weather_snapshot().set_index("date")
    days = [START + timedelta(days=i) for i in range((OPS_END - START).days + 1)]
    thunder = weather["thunderstorm"].reindex(days).fillna(False).to_numpy(dtype=bool)

    devices: list[Device] = []
    telemetry: list[dict] = []
    tickets: list[dict] = []
    decommissioned: dict[int, date] = {}
    next_id = 1
    for site_id in range(1, n_sites + 1):
        site = _new_site(rng, site_id)
        dev = _new_device(rng, next_id, site, install=None)
        devices.append(dev)
        next_id += 1
        d = 0
        while d < len(days):
            day = days[d]
            st = dev.state
            if st.get("fail_day") == d:
                mode = st.pop("mode")
                labels, action, text = TICKET_TEXT[mode]
                if mode == "thermal" and not dev.spec["fanless"]:
                    text = "Отказ вентилятора, перегрев, замена коммутатора"
                tickets.append(
                    {
                        "device_id": dev.device_id,
                        "hostname": site.hostname,
                        "failure_date": day,
                        "failure_mode": str(rng.choice(labels)),
                        "action": action,
                        "description": text,
                        "true_mode": mode,
                    }
                )
                st.pop("fail_day"), st.pop("onset")
                if action == "sfp_replaced":
                    dev.rx_base = float(-rng.uniform(4, 15))
                    dev.hot_link = False
                else:
                    decommissioned[dev.device_id] = day
                    model = dev.model if rng.random() < 0.7 or dev.spec["role"] == "aggregation" else "T2600G-28TS"
                    dev = _new_device(rng, next_id, site, install=day + timedelta(days=1), model=model, predecessor=dev.device_id)
                    devices.append(dev)
                    next_id += 1
                d += 1
                continue
            if day < dev.install_date:
                d += 1
                continue
            if "mode" not in st:
                t_out = float(weather.loc[day, "temp_max_c"])
                started = _onset(rng, dev, day, _ambient(site.site_type, t_out) + dev.self_heat, t_out, bool(thunder[d]))
                if started:
                    st["mode"], st["onset"], st["fail_day"] = started[0], d, d + started[1]
                    st["rx_drop"] = float(rng.uniform(6, 12))
            recent = bool(thunder[max(0, d - 1) : d + 1].any())
            telemetry.append(_simulate_day(rng, dev, d, day, weather.loc[day], recent))
            d += 1

    inventory = pd.DataFrame(
        [
            {
                "device_id": dev.device_id,
                "hostname": dev.site.hostname,
                "site_id": dev.site.site_id,
                "model": dev.model,
                "site_type": dev.site.site_type,
                "install_date": dev.install_date,
                "decommission_date": decommissioned.get(dev.device_id),
                "uplink_type": "fiber" if dev.uplink_fiber else "copper",
                "ring_member": dev.ring_member,
                "has_ups": dev.site.has_ups,
                "grounding_ok": dev.site.grounding_ok,
                "outdoor_links": dev.site.outdoor_links,
                "replaced_device_id": dev.predecessor,
            }
            for dev in devices
            if dev.install_date <= OPS_END
        ]
    )
    tel = pd.DataFrame(telemetry, columns=TELEMETRY_COLUMNS)
    tk = pd.DataFrame(tickets).sort_values("failure_date").reset_index(drop=True)
    tk.insert(0, "ticket_id", [f"INC-{d.year}-{i + 1:04d}" for i, d in enumerate(tk["failure_date"])])
    return {"inventory": inventory, "telemetry": tel, "tickets": tk}


def inject_quality_issues(data: dict[str, pd.DataFrame], seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Problems of a real SNMP poller and of manually filled reference data."""
    rng = np.random.default_rng(seed + 1)
    tel = data["telemetry"].copy()
    inv = data["inventory"].copy()

    outage_dates = sorted(rng.choice(sorted(tel["obs_date"].unique()), 2, replace=False))
    tel = tel[~tel["obs_date"].isin(outage_dates)]
    tel = tel.drop(index=tel.sample(frac=0.003, random_state=seed).index)

    n = len(tel)
    for col, share in (("cpu_avg_pct", 0.008), ("cpu_max_pct", 0.008), ("mem_used_pct", 0.008), ("uplink_util_avg_pct", 0.008),
                       ("uplink_util_max_pct", 0.008), ("temp_c", 0.008), ("sfp_rx_dbm", 0.008), ("sfp_tx_dbm", 0.008),
                       ("port_flaps", 0.003), ("crc_errors", 0.003), ("uptime_h", 0.003)):
        idx = tel.index[rng.random(n) < share]
        tel.loc[idx, col] = np.nan

    def glitch(col: str, share: float, values) -> None:
        mask = tel[col].notna().to_numpy() & (rng.random(len(tel)) < share)
        tel.loc[tel.index[mask], col] = rng.choice(values, int(mask.sum()))

    glitch("temp_c", 0.0005, [-128.0, 127.0, 0.0])
    glitch("cpu_max_pct", 0.0003, [255.0])
    glitch("crc_errors", 0.001, [-4294967295.0, -123456.0])
    glitch("uptime_h", 0.0002, [-1.0, 1193046.5])
    glitch("sfp_rx_dbm", 0.0003, [25.0, -99.0])
    glitch("uplink_util_avg_pct", 0.0002, [1234.5])

    fw = tel["firmware"].astype(str)
    variants = rng.random(len(tel))
    tel["firmware"] = np.where(variants < 0.03, "v" + fw.str.lower(), np.where(variants < 0.05, fw.str.replace(".", "", regex=False), fw))

    dups = tel.sample(frac=0.004, random_state=seed + 2)
    tel = pd.concat([tel, dups]).sort_values(["obs_date", "device_id"], kind="stable").reset_index(drop=True)

    def spelling(series: pd.Series, share: float, fn) -> pd.Series:
        mask = rng.random(len(series)) < share
        return series.where(~mask, series[mask].map(fn))

    inv["model"] = spelling(inv["model"], 0.06, lambda m: m.lower())
    inv["model"] = spelling(inv["model"], 0.05, lambda m: m.replace("-", "", 1) + " ")
    inv["model"] = spelling(inv["model"], 0.04, lambda m: f"{MODEL_CATALOG.get(m.strip().upper(), {}).get('vendor', 'D-Link')} {m}")
    ru = {"attic": "чердак", "stairwell": "подъезд", "basement": "подвал", "node_room": "узел связи"}
    inv["site_type"] = spelling(inv["site_type"], 0.3, lambda s: ru[s])
    inv["site_type"] = spelling(inv["site_type"], 0.08, lambda s: s.capitalize() + " ")
    inv = pd.concat([inv, inv.sample(n=5, random_state=seed)]).reset_index(drop=True)

    tickets = data["tickets"].drop(columns="true_mode")
    return {"inventory": inv, "telemetry": tel, "tickets": tickets}


def write_raw_files(data: dict[str, pd.DataFrame], raw_dir: Path = RAW_DIR) -> dict[str, object]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    data["inventory"].to_csv(raw_dir / INVENTORY_FILE, index=False)
    tel, tk = data["telemetry"], data["tickets"]
    paths = {"inventory": raw_dir / INVENTORY_FILE}
    for period, mask_tel, mask_tk in (
        ("HIST", pd.to_datetime(tel["obs_date"]).dt.date <= HIST_END, pd.to_datetime(tk["failure_date"]).dt.date <= HIST_END),
        ("OPS", pd.to_datetime(tel["obs_date"]).dt.date > HIST_END, pd.to_datetime(tk["failure_date"]).dt.date > HIST_END),
    ):
        tel[mask_tel].to_csv(raw_dir / TELEMETRY_FILES[period], index=False)
        tk[mask_tk].to_csv(raw_dir / TICKET_FILES[period], index=False)
        paths[f"telemetry_{period}"] = raw_dir / TELEMETRY_FILES[period]
        paths[f"tickets_{period}"] = raw_dir / TICKET_FILES[period]
    return paths


def ensure_raw_files(force: bool = False) -> dict[str, object]:
    names = [INVENTORY_FILE, *TELEMETRY_FILES.values(), *TICKET_FILES.values()]
    if force or not all((RAW_DIR / n).exists() for n in names):
        logger.info("Generating the synthetic fleet (%s sites, seed %s)", N_SITES, SEED)
        return write_raw_files(inject_quality_issues(simulate_fleet()))
    paths = {"inventory": RAW_DIR / INVENTORY_FILE}
    for period in ("HIST", "OPS"):
        paths[f"telemetry_{period}"] = RAW_DIR / TELEMETRY_FILES[period]
        paths[f"tickets_{period}"] = RAW_DIR / TICKET_FILES[period]
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name, path in ensure_raw_files(force=True).items():
        print(f"{name}: {path}")
