"""Tests for the analysis functions behind the agent's tools (no API calls)."""

import json

import pytest

from diagnostic_agent import config, maintenance, sensor_data
from diagnostic_agent.tools import detect_anomalies as detect_anomalies_tool


def abnormal_names(result):
    return [a["sensor"] for a in result["abnormal_sensors"]]


def test_stable_healthy_cycles_have_no_anomalies():
    # Only STABLE healthy cycles: right after a condition change (stable_flag = 1,
    # e.g. cycles 1665-1666) the rig is still settling and may rightly look unusual.
    labels = sensor_data.load_labels()
    for cycle in sensor_data.healthy_cycles():
        if labels.loc[cycle, "stable_flag"] == 0:
            assert sensor_data.detect_anomalies(cycle)["abnormal_sensors"] == [], cycle


def test_cooler_failure_cycle_125_shows_temperature_and_cooling_anomalies():
    # Ground truth (profile.txt): cycle 125 has the cooler at 3 % efficiency.
    names = abnormal_names(sensor_data.detect_anomalies(125))
    assert {"TS1", "TS2", "TS3", "TS4", "CE"} <= set(names)


def test_valve_fault_shows_as_shape_deviation_of_ps2():
    labels = sensor_data.load_labels()
    valve_fault = labels[(labels["valve_pct"] == 73) & (labels["cooler_pct"] == 100)].index[0]
    result = sensor_data.detect_anomalies(int(valve_fault))
    ps2 = next(a for a in result["abnormal_sensors"] if a["sensor"] == "PS2")
    assert ps2["shape_score"] > 10
    assert abs(ps2["level_z_score"]) < 3  # the average barely changes, the curve does


def test_range_reports_onset():
    first, last = config.cycles_in_last_hours(24)
    result = sensor_data.detect_anomalies(first, last)
    assert all("onset" in a for a in result["abnormal_sensors"])


def test_no_false_onset_when_abnormal_from_window_start():
    # PS4 is already abnormal before cycle 766. The tool must not claim it "started" at 766.
    result = sensor_data.detect_anomalies(766, 2205)
    ps4 = next(a for a in result["abnormal_sensors"] if a["sensor"] == "PS4")
    assert ps4["onset"].startswith("already abnormal")


def test_invalid_cycle_raises():
    with pytest.raises(ValueError):
        sensor_data.get_sensor_data(9999)


def test_tool_returns_error_text_instead_of_crashing():
    # The agent must be able to read the error and correct itself.
    output = detect_anomalies_tool.invoke({"start_cycle": 9999})
    assert output.startswith("ERROR")


def test_trend_has_requested_number_of_points():
    result = sensor_data.get_sensor_trend(["TS1"], 1, 600, points=6)
    assert len(result["trend"]["TS1"]["steps"]) == 6


def test_tool_output_is_small_enough_for_the_llm():
    first, last = config.cycles_in_last_hours(24)
    output = detect_anomalies_tool.invoke({"start_cycle": first, "end_cycle": last})
    assert len(json.loads(output)) > 0
    assert len(output) < 10_000  # characters; raw data would be millions


def test_maintenance_search_by_component():
    result = maintenance.search_maintenance_records(component="cooler")
    assert result["number_of_records"] >= 1
    assert all(r["component"] == "cooler" for r in result["records"])
