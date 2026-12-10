"""Machine telemetry: sensor values behind ``get_machine_telemetry``.

The values are real records from the AI4I 2020 predictive maintenance dataset
(CC BY 4.0, see DATASETS.md), 10 per machine, one per minute, mapped onto the
mock machines by ``scripts/build_telemetry.py``. The result is committed as
``companies/muster_metall/data/telemetry.json``, so this module needs neither the dataset nor numpy.

Warnings come from the rules that generated the dataset's failure labels
(Matzka 2020): heat dissipation, power, overstrain and tool wear. They show the
worker *why* a value matters, not only the number.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parent.parent / "companies" / "muster_metall" / "data" / "telemetry.json"

FAILURE_MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")
FAILURE_NAMES = {
    "TWF": {"de": "Werkzeugverschleiß-Ausfall", "en": "tool wear failure"},
    "HDF": {"de": "Wärmeabfuhr-Ausfall", "en": "heat dissipation failure"},
    "PWF": {"de": "Leistungsausfall", "en": "power failure"},
    "OSF": {"de": "Überlastungsausfall", "en": "overstrain failure"},
    "RNF": {"de": "zufälliger Ausfall", "en": "random failure"},
}

TOOL_LIFE_MIN = 240           # tools fail between 200 and 240 min of wear
TOOL_WEAR_WARN_MIN = 192      # 80 % of the tool life, same as alarm W-118
HDF_MIN_DELTA_K = 8.6         # heat dissipation fails below this process-air difference ...
HDF_MAX_RPM = 1380            # ... at speeds below this
POWER_MIN_W, POWER_MAX_W = 3500, 9000
OVERSTRAIN_LIMIT = {"L": 11000, "M": 12000, "H": 13000}  # tool wear [min] × torque [Nm]


def power_w(r: dict[str, Any]) -> float:
    return r["torque_nm"] * r["rpm"] * 2 * math.pi / 60


def check_rules(r: dict[str, Any]) -> list[dict[str, str]]:
    """Warnings for one record of a running machine (needs ``type`` or ``product_type``)."""
    out = []
    delta = r["process_k"] - r["air_k"]
    if delta < HDF_MIN_DELTA_K and r["rpm"] < HDF_MAX_RPM:
        out.append({
            "code": "HEAT_DISSIPATION",
            "de": f"Wärmeabfuhr zu gering: Prozess weniger als 8,6 Grad wärmer als die Umgebung bei nur {r['rpm']} U/min",
            "en": f"Poor heat dissipation: process less than 8.6 degrees warmer than ambient at only {r['rpm']} rpm",
        })
    p = power_w(r)
    if not POWER_MIN_W <= p <= POWER_MAX_W:
        out.append({
            "code": "POWER",
            "de": f"Leistung {p / 1000:.1f} kW außerhalb des Bereichs 3,5 bis 9 kW".replace(".", ","),
            "en": f"Power {p / 1000:.1f} kW outside the 3.5 to 9 kW range",
        })
    strain = r["tool_wear_min"] * r["torque_nm"]
    limit = OVERSTRAIN_LIMIT[r.get("product_type") or r["type"]]
    if strain > limit:
        out.append({
            "code": "OVERSTRAIN",
            "de": f"Überlastung: Verschleiß mal Drehmoment {strain:.0f} über Grenze {limit}",
            "en": f"Overstrain: wear times torque {strain:.0f} above the limit of {limit}",
        })
    if r["tool_wear_min"] >= TOOL_WEAR_WARN_MIN:
        out.append({
            "code": "TOOL_WEAR",
            "de": f"Werkzeugverschleiß {r['tool_wear_min']} Minuten, Wechsel bald fällig",
            "en": f"Tool wear {r['tool_wear_min']} minutes, tool change due soon",
        })
    return out


def _c(kelvin: float) -> float:
    return round(kelvin - 273.15, 1)


class Telemetry:
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        if data is None:
            data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        self.data = data

    def reading(self, machine: dict[str, Any]) -> dict[str, Any]:
        """Latest values for one machine from ``shopfloor.json`` (id, name, status)."""
        series = self.data["machines"].get(str(machine["id"]))
        if series is None:
            return {"machine_id": machine["id"], "name": machine["name"], "error": "no sensor data for this machine"}
        readings = series["readings"]
        last = dict(readings[-1], product_type=series["product_type"])
        running = machine["status"] == "running"
        p = power_w(last)
        out: dict[str, Any] = {
            "machine_id": machine["id"],
            "name": machine["name"],
            "status": machine["status"],
            "measured_at": self.data["snapshot_at"],
            "air_temperature_c": _c(last["air_k"]),
            "process_temperature_c": _c(last["process_k"]),
            "process_temperature_change_10min_c": round(last["process_k"] - readings[0]["process_k"], 1),
            "rotational_speed_rpm": last["rpm"],
            "torque_nm": last["torque_nm"],
            "power_kw": round(p / 1000, 1),
            "tool_wear_min": last["tool_wear_min"],
            "tool_life_used_percent": round(100 * last["tool_wear_min"] / TOOL_LIFE_MIN),
            "failures": [dict(FAILURE_NAMES[f], code=f) for f in last["failures"]],
            "warnings": check_rules(last),
        }
        # A one-line verdict, so a small LLM doesn't read trouble into normal numbers
        if out["failures"] or out["warnings"]:
            out["assessment"] = {"de": "Auffällig: siehe Warnungen.", "en": "Problem: see warnings."}
        else:
            out["assessment"] = {
                "de": "Alle Werte im normalen Bereich, keine Warnungen.",
                "en": "All values within the normal range, no warnings.",
            }
        if not running:
            out["note"] = {
                "de": "Die Maschine läuft gerade nicht; die Werte stammen aus ihrem letzten Lauf.",
                "en": "The machine is not running; the values are from its last run.",
            }
        return out
