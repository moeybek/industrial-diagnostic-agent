"""The tools the agent can call.

Each tool is a thin wrapper around a normal Python function. The @tool
decorator turns the function name, its type hints and its docstring into a
description that is sent to the LLM. The LLM reads that description to decide
WHEN to call the tool and WHICH arguments to pass, so the docstrings are
effectively part of the prompt. Write them for the model.

Errors are returned as text instead of raised, so the agent can read the
message and correct itself (e.g. after asking for cycle 9999).
"""

import json

from langchain_core.tools import tool

from diagnostic_agent import knowledge_base, maintenance, sensor_data


def _run(function, *args, **kwargs) -> str:
    try:
        return json.dumps(function(*args, **kwargs), ensure_ascii=False)
    except Exception as error:  # noqa: BLE001 - the agent should see every error
        return f"ERROR: {error}"


@tool
def get_sensor_data(cycle: int, sensors: list[str] | None = None) -> str:
    """Get the measured values (mean, min, max, spread) of sensors in one 60-second cycle.

    Args:
        cycle: Cycle number, 1 to 2205.
        sensors: Sensor names, e.g. ["PS1", "TS1"]. Leave empty for all 17 sensors.
    """
    return _run(sensor_data.get_sensor_data, cycle, sensors)


@tool
def get_historical_statistics(sensors: list[str] | None = None) -> str:
    """Get NORMAL operating values per sensor, from a reference period when all components were healthy.

    Use this to know what 'normal' looks like before judging a measurement.

    Args:
        sensors: Sensor names, e.g. ["TS1", "CE"]. Leave empty for all 17 sensors.
    """
    return _run(sensor_data.get_historical_statistics, sensors)


@tool
def detect_anomalies(start_cycle: int, end_cycle: int | None = None) -> str:
    """Find which sensors behave abnormally in one cycle or a range of cycles, compared to normal.

    Checks every sensor for a LEVEL deviation (average differs) and a SHAPE deviation
    (curve over the cycle differs). Start every investigation with this tool.

    Args:
        start_cycle: First cycle (1 to 2205).
        end_cycle: Last cycle. Leave empty to analyse only start_cycle.
    """
    return _run(sensor_data.detect_anomalies, start_cycle, end_cycle)


@tool
def get_sensor_trend(sensors: list[str], start_cycle: int, end_cycle: int, points: int = 12) -> str:
    """See how selected sensors changed over time across a range of cycles.

    Use this to find WHEN a deviation started and whether it is getting worse.

    Args:
        sensors: Sensor names, e.g. ["TS1", "PS2"]. Choose a few relevant ones.
        start_cycle: First cycle of the range.
        end_cycle: Last cycle of the range.
        points: Number of time steps to split the range into (2-24).
    """
    return _run(sensor_data.get_sensor_trend, sensors, start_cycle, end_cycle, points)


@tool
def search_maintenance_records(component: str | None = None, keyword: str | None = None) -> str:
    """Search the maintenance history: past repairs, inspections and incidents.

    Args:
        component: One of: pump, valve, cooler, accumulator, filter, oil, sensor, general.
            Leave empty for all components.
        keyword: Optional word to search in the descriptions, e.g. "temperature".
    """
    return _run(maintenance.search_maintenance_records, component, keyword)


@tool
def search_technical_documents(query: str) -> str:
    """Search the technical manuals (Parker, Bosch Rexroth, test rig description).

    Returns the most relevant passages with document title and page number.
    Ask specific questions, e.g. "causes of high oil temperature" or
    "symptoms of internal pump leakage".

    Args:
        query: What you are looking for, in plain English.
    """
    return _run(knowledge_base.search_documents, query)


ALL_TOOLS = [
    detect_anomalies,
    get_sensor_data,
    get_historical_statistics,
    get_sensor_trend,
    search_maintenance_records,
    search_technical_documents,
]
