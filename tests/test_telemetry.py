import json

import pytest

from functions.telemetry import DATA_PATH, OVERSTRAIN_LIMIT, Telemetry, check_rules, power_w
from functions.tools import ShopFloor


@pytest.fixture
def shop():
    return ShopFloor()


def _rec(**kw):
    base = {"air_k": 300.0, "process_k": 310.0, "rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 50, "type": "M"}
    return base | kw


# --- snapshot file ---------------------------------------------------------
def test_snapshot_covers_every_machine_with_ai4i_attribution():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert set(data["machines"]) == {str(i) for i in range(1, 13)}
    assert "CC BY 4.0" in data["source"] and "AI4I" in data["source"]
    for m in data["machines"].values():
        assert len(m["readings"]) == 10
        assert m["product_type"] in OVERSTRAIN_LIMIT


# --- tool output -----------------------------------------------------------
def test_telemetry_fields_and_units(shop):
    r = shop.call("get_machine_telemetry", {"machine_id": 8})
    assert r["machine_id"] == 8 and r["status"] == "running"
    assert 15 < r["air_temperature_c"] < 35  # AI4I air temps are 295-305 K
    assert r["process_temperature_c"] > r["air_temperature_c"]
    assert r["power_kw"] == pytest.approx(r["torque_nm"] * r["rotational_speed_rpm"] * 2 * 3.14159 / 60 / 1000, abs=0.1)
    assert r["failures"] == [] and r["warnings"] == []
    assert r["assessment"]["en"].startswith("All values within the normal range")
    assert "note" not in r


def test_assessment_flags_a_problem(shop):
    assert shop.call("get_machine_telemetry", {"machine_id": 4})["assessment"]["en"].startswith("Problem")


def test_machine_4_matches_its_overheating_alarm(shop):
    # alarm E-204 "spindle temperature too high" is backed by an AI4I heat dissipation failure
    r = shop.call("get_machine_telemetry", {"machine_id": 4})
    assert [f["code"] for f in r["failures"]] == ["HDF"]
    assert "HEAT_DISSIPATION" in [w["code"] for w in r["warnings"]]
    assert "note" in r  # status "error": not running, values from its last run


def test_machine_3_matches_its_tool_wear_alarm(shop):
    # alarm W-118 "tool wear above 80 %"
    r = shop.call("get_machine_telemetry", {"machine_id": 3})
    assert r["tool_life_used_percent"] >= 80
    assert [w["code"] for w in r["warnings"]] == ["TOOL_WEAR"]


@pytest.mark.parametrize("mid", [1, 2, 5, 9, 10])
def test_healthy_machines_have_no_warnings(shop, mid):
    r = shop.call("get_machine_telemetry", {"machine_id": mid})
    assert r["failures"] == [] and r["warnings"] == []


def test_not_running_machines_get_a_note(shop):
    for mid in (6, 7, 11, 12):
        r = shop.call("get_machine_telemetry", {"machine_id": mid})
        assert r["status"] != "running" and set(r["note"]) == {"de", "en"}


@pytest.mark.parametrize("bad", [0, 13, "sieben", 2.5, None])
def test_rejects_bad_machine_ids(shop, bad):
    assert "error" in shop.call("get_machine_telemetry", {"machine_id": bad})


def test_coerces_llm_style_numbers(shop):
    assert shop.call("get_machine_telemetry", '{"machine_id": "7"}')["machine_id"] == 7


def test_missing_series_is_an_error_not_a_crash():
    t = Telemetry({"snapshot_at": "x", "machines": {}})
    assert "error" in t.reading({"id": 1, "name": "P", "status": "running"})


# --- failure rules (Matzka 2020) -------------------------------------------
def test_rules_quiet_on_normal_record():
    assert check_rules(_rec()) == []


def test_heat_dissipation_rule_needs_low_delta_and_low_speed():
    assert [w["code"] for w in check_rules(_rec(process_k=308.0, rpm=1300))] == ["HEAT_DISSIPATION"]
    assert check_rules(_rec(process_k=308.0, rpm=1400)) == []


@pytest.mark.parametrize("torque,rpm", [(15.0, 1500), (70.0, 1500)])
def test_power_rule(torque, rpm):
    p = power_w(_rec(torque_nm=torque, rpm=rpm))
    assert not 3500 <= p <= 9000
    assert "POWER" in [w["code"] for w in check_rules(_rec(torque_nm=torque, rpm=rpm))]


def test_overstrain_limit_depends_on_product_type():
    rec = _rec(tool_wear_min=180, torque_nm=50.0)  # 9000 min·Nm: power is fine at 1500 rpm
    assert check_rules(rec) == []
    rec = _rec(tool_wear_min=180, torque_nm=48.0, rpm=1150, type="L")  # 8640 < 11000
    assert "OVERSTRAIN" not in [w["code"] for w in check_rules(rec)]
    rec = _rec(tool_wear_min=185, torque_nm=62.0, rpm=1150, type="L")  # 11470 > 11000
    assert "OVERSTRAIN" in [w["code"] for w in check_rules(rec)]
    assert "OVERSTRAIN" not in [w["code"] for w in check_rules(rec | {"type": "H"})]


def test_tool_wear_warning_from_80_percent():
    assert check_rules(_rec(tool_wear_min=191)) == []
    assert [w["code"] for w in check_rules(_rec(tool_wear_min=192))] == ["TOOL_WEAR"]


def test_warnings_are_bilingual_and_german_uses_decimal_comma():
    w = check_rules(_rec(torque_nm=15.0))[0]
    assert set(w) == {"code", "de", "en"}
    assert "," in w["de"].split("kW")[0] and "." in w["en"].split("kW")[0]
