"""Build ``companies/muster_metall/data/telemetry.json`` from the AI4I 2020 dataset.

The 12 mock machines get 10 consecutive AI4I records each (one per minute), so
the values are real-looking and move a little over time. The windows are picked
to match the mock shop-floor state in ``shopfloor.json``:

* machine 3 (alarm W-118, tool wear above 80 %): last record has 192-199 min tool wear
* machine 4 (alarm E-204, spindle temperature too high): last record is a heat
  dissipation failure (HDF)
* all other machines: a window without failures or warnings

The output is small (~15 KB) and committed, so the tool and its tests work
without the dataset (CI). AI4I 2020 is CC BY 4.0; attribution is in the file
and in DATASETS.md.

Usage:  python scripts/fetch_datasets.py   (once, downloads the CSV)
        python scripts/build_telemetry.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from functions.telemetry import FAILURE_MODES, check_rules  # noqa: E402

CSV_PATH = ROOT / "data" / "external" / "ai4i2020.csv"
OUT_PATH = ROOT / "companies" / "muster_metall" / "data" / "telemetry.json"
WINDOW = 10
SNAPSHOT_AT = "2026-11-26T09:00:00"  # same morning as the alarms in shopfloor.json


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        return [
            {
                "udi": int(r["UDI"]),
                "type": r["Type"],
                "air_k": float(r["Air temperature [K]"]),
                "process_k": float(r["Process temperature [K]"]),
                "rpm": int(r["Rotational speed [rpm]"]),
                "torque_nm": float(r["Torque [Nm]"]),
                "tool_wear_min": int(r["Tool wear [min]"]),
                "failures": [m for m in FAILURE_MODES if r[m] == "1"],
            }
            for r in csv.DictReader(f)
        ]


def clean(r: dict) -> bool:
    return not r["failures"] and not check_rules(r)


def wear_alarm(r: dict) -> bool:
    # W-118 fires above 80 % of the 240 min tool life; stay below the 200 min failure window
    return not r["failures"] and 192 <= r["tool_wear_min"] < 200 and [w["code"] for w in check_rules(r)] == ["TOOL_WEAR"]


def heat_failure(r: dict) -> bool:
    return r["failures"] == ["HDF"]


def find_window(rows: list[dict], last_ok, start: int, used: set[int]) -> list[dict]:
    """First window of WINDOW records at or after ``start`` whose last record passes
    ``last_ok``, whose earlier records are failure-free, and that overlaps no other window."""
    for end in range(start + WINDOW - 1, len(rows)):
        win = rows[end - WINDOW + 1 : end + 1]
        if any(r["udi"] in used for r in win):
            continue
        if last_ok(win[-1]) and all(not r["failures"] for r in win[:-1]):
            return win
    raise SystemExit(f"no window found from row {start}")


def main() -> None:
    if not CSV_PATH.exists():
        raise SystemExit(f"{CSV_PATH} missing: run scripts/fetch_datasets.py first")
    rows = load_rows()
    special = {3: wear_alarm, 4: heat_failure}
    used: set[int] = set()
    machines = {}
    for mid in range(1, 13):
        # spread the windows over the dataset so the machines don't look alike
        win = find_window(rows, special.get(mid, clean), start=(mid - 1) * 800, used=used)
        used.update(r["udi"] for r in win)
        machines[str(mid)] = {
            "product_type": win[-1]["type"],
            "readings": [{k: v for k, v in r.items() if k != "type"} for r in win],
        }

    out = {
        "source": (
            "AI4I 2020 Predictive Maintenance Dataset (Matzka 2020, UCI, "
            "https://doi.org/10.24432/C5HS5C), CC BY 4.0. Records mapped onto mock machines; "
            "'udi' is the record's ID in the dataset."
        ),
        "snapshot_at": SNAPSHOT_AT,
        "interval_s": 60,
        "machines": machines,
    }
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")
    for mid, m in machines.items():
        last = m["readings"][-1]
        print(f"  machine {mid:>2}: UDI {m['readings'][0]['udi']}-{last['udi']}, "
              f"type {m['product_type']}, wear {last['tool_wear_min']} min, failures {last['failures']}")


if __name__ == "__main__":
    main()
