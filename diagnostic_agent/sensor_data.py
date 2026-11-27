"""Sensor data analysis for the hydraulic test rig.

Plain Python + pandas, no LLM here. The agent calls these functions through
the tools in `tools.py`. Every function returns a small dictionary, because a
language model can reason about a short summary but not about 6000 raw samples.

Two ways a sensor can be abnormal in a cycle:

* LEVEL: its average value is different from normal (e.g. oil is 17 °C hotter).
  Measured as a z-score against the healthy baseline.
* SHAPE: its curve over the 60-second cycle looks different from the normal
  curve, even if the average is similar (e.g. a valve that switches late).
  Measured as the RMS difference to the average healthy curve, divided by
  the typical difference among healthy cycles. 1 = typical, 3+ = unusual.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from diagnostic_agent import config

SENSORS = {
    # name: (physical quantity, unit, sampling rate in Hz)
    "PS1": ("Pressure", "bar", 100),
    "PS2": ("Pressure", "bar", 100),
    "PS3": ("Pressure", "bar", 100),
    "PS4": ("Pressure", "bar", 100),
    "PS5": ("Pressure", "bar", 100),
    "PS6": ("Pressure", "bar", 100),
    "EPS1": ("Motor power", "W", 100),
    "FS1": ("Volume flow", "l/min", 10),
    "FS2": ("Volume flow", "l/min", 10),
    "TS1": ("Temperature", "°C", 1),
    "TS2": ("Temperature", "°C", 1),
    "TS3": ("Temperature", "°C", 1),
    "TS4": ("Temperature", "°C", 1),
    "VS1": ("Vibration", "mm/s", 1),
    "CE": ("Cooling efficiency (virtual sensor)", "%", 1),
    "CP": ("Cooling power (virtual sensor)", "kW", 1),
    "SE": ("Efficiency factor (calculated)", "%", 1),
}

ANOMALY_THRESHOLD = 3.0   # |level z-score| or shape score above this = abnormal
STRONG_THRESHOLD = 10.0   # above this = strong deviation


# ---------------------------------------------------------------------------
# Loading data
# ---------------------------------------------------------------------------

def load_labels() -> pd.DataFrame:
    """True component conditions per cycle (profile.txt).

    Used ONLY to define the healthy reference period and to evaluate the agent.
    The agent itself never sees these labels.
    """
    labels = pd.read_csv(
        config.DATASET_DIR / "profile.txt",
        sep="\t",
        header=None,
        names=["cooler_pct", "valve_pct", "pump_leakage", "accumulator_bar", "stable_flag"],
    )
    labels.index = labels.index + 1
    labels.index.name = "cycle"
    return labels


def healthy_cycles() -> list[int]:
    """Reference period: cycles where all four components were in perfect condition.

    In a real plant this would be e.g. "the week after the last overhaul".
    """
    labels = load_labels()
    healthy = labels[
        (labels["cooler_pct"] == 100)
        & (labels["valve_pct"] == 100)
        & (labels["pump_leakage"] == 0)
        & (labels["accumulator_bar"] == 130)
    ]
    return healthy.index.tolist()


def _load_raw_sensor(name: str) -> np.ndarray:
    """Raw samples of one sensor: shape (cycles, samples per cycle)."""
    return pd.read_csv(
        config.DATASET_DIR / f"{name}.txt", sep="\t", header=None, dtype="float32"
    ).to_numpy()


def _compute_features() -> pd.DataFrame:
    """Reduce every sensor in every cycle to 5 numbers: mean, std, min, max, shape."""
    healthy_rows = np.array(healthy_cycles()) - 1  # cycle -> row index
    columns = {}
    for name in SENSORS:
        raw = _load_raw_sensor(name)
        normal_curve = raw[healthy_rows].mean(axis=0)
        distance = np.sqrt(((raw - normal_curve) ** 2).mean(axis=1))
        typical_distance = np.median(distance[healthy_rows])

        columns[f"{name}_mean"] = raw.mean(axis=1)
        columns[f"{name}_std"] = raw.std(axis=1)
        columns[f"{name}_min"] = raw.min(axis=1)
        columns[f"{name}_max"] = raw.max(axis=1)
        columns[f"{name}_shape"] = distance / typical_distance

    features = pd.DataFrame(columns)
    features.index = features.index + 1
    features.index.name = "cycle"
    return features


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame:
    """Per-cycle features. Computed once (~10 s) and then cached on disk."""
    cache_file = config.PROCESSED_DIR / "cycle_features.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file, index_col="cycle")
    features = _compute_features()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(cache_file)
    return features


@lru_cache(maxsize=1)
def load_baseline() -> pd.DataFrame:
    """Normal behaviour per sensor, computed from the healthy reference cycles."""
    healthy = load_features().loc[healthy_cycles()]
    rows = {}
    for name in SENSORS:
        means = healthy[f"{name}_mean"]
        # The healthy cycles are few and consecutive, so their spread is tiny.
        # A floor of 1 % of the value stops tiny differences looking extreme.
        spread = max(means.std(), 0.01 * abs(means.mean()), 0.01)
        rows[name] = {
            "normal_mean": means.mean(),
            "normal_spread": spread,
            "normal_min": means.min(),
            "normal_max": means.max(),
            "normal_shape_p95": healthy[f"{name}_shape"].quantile(0.95),
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_cycle(cycle: int) -> None:
    if not 1 <= cycle <= config.NUMBER_OF_CYCLES:
        raise ValueError(f"Cycle must be between 1 and {config.NUMBER_OF_CYCLES}, got {cycle}.")


def _check_sensors(sensors: list[str] | None) -> list[str]:
    if not sensors:
        return list(SENSORS)
    unknown = [s for s in sensors if s not in SENSORS]
    if unknown:
        raise ValueError(f"Unknown sensors {unknown}. Valid sensors: {list(SENSORS)}")
    return sensors


def _timestamp(cycle: int) -> str:
    return config.cycle_start_time(cycle).strftime("%Y-%m-%d %H:%M")


def _deviation(name: str, values: pd.DataFrame) -> pd.DataFrame:
    """Level z-score and shape score of one sensor for the given cycles."""
    base = load_baseline().loc[name]
    level_z = (values[f"{name}_mean"] - base["normal_mean"]) / base["normal_spread"]
    return pd.DataFrame({"level_z": level_z, "shape": values[f"{name}_shape"]})


def _severity(score: float) -> str:
    if score >= STRONG_THRESHOLD:
        return "strong"
    if score >= ANOMALY_THRESHOLD:
        return "moderate"
    return "normal"


# ---------------------------------------------------------------------------
# The functions the agent can use
# ---------------------------------------------------------------------------

def get_sensor_data(cycle: int, sensors: list[str] | None = None) -> dict:
    """Summary of the measurements in one cycle."""
    _check_cycle(cycle)
    sensors = _check_sensors(sensors)
    row = load_features().loc[cycle]
    result = {}
    for name in sensors:
        quantity, unit, hz = SENSORS[name]
        result[name] = {
            "quantity": quantity,
            "unit": unit,
            "mean": round(float(row[f"{name}_mean"]), 3),
            "min": round(float(row[f"{name}_min"]), 3),
            "max": round(float(row[f"{name}_max"]), 3),
            "std_within_cycle": round(float(row[f"{name}_std"]), 3),
        }
    return {"cycle": cycle, "time": _timestamp(cycle), "sensors": result}


def get_historical_statistics(sensors: list[str] | None = None) -> dict:
    """Normal operating values per sensor, from the healthy reference period."""
    sensors = _check_sensors(sensors)
    base = load_baseline()
    cycles = healthy_cycles()
    result = {}
    for name in sensors:
        quantity, unit, hz = SENSORS[name]
        b = base.loc[name]
        result[name] = {
            "quantity": quantity,
            "unit": unit,
            "normal_mean": round(float(b["normal_mean"]), 3),
            "normal_range_of_cycle_means": [round(float(b["normal_min"]), 3), round(float(b["normal_max"]), 3)],
            "normal_shape_score_95th_percentile": round(float(b["normal_shape_p95"]), 2),
        }
    return {
        "reference_period": f"{len(cycles)} cycles with all components in perfect condition "
        f"(cycles {cycles[0]}-{cycles[-1]})",
        "sensors": result,
    }


def detect_anomalies(start_cycle: int, end_cycle: int | None = None) -> dict:
    """Compare one cycle, or a range of cycles, against normal behaviour.

    A sensor counts as abnormal in a cycle if |level z-score| or shape score
    is above ANOMALY_THRESHOLD.
    """
    end_cycle = end_cycle or start_cycle
    _check_cycle(start_cycle)
    _check_cycle(end_cycle)
    if end_cycle < start_cycle:
        raise ValueError("end_cycle must be >= start_cycle")

    features = load_features().loc[start_cycle:end_cycle]
    base = load_baseline()
    abnormal, normal = [], []

    for name in SENSORS:
        quantity, unit, hz = SENSORS[name]
        dev = _deviation(name, features)
        is_abnormal = (dev["level_z"].abs() > ANOMALY_THRESHOLD) | (dev["shape"] > ANOMALY_THRESHOLD)
        if not is_abnormal.any():
            normal.append(name)
            continue

        mean_value = float(features[f"{name}_mean"].mean())
        normal_mean = float(base.loc[name, "normal_mean"])
        level_z = float(dev["level_z"].median())
        shape = float(dev["shape"].median())
        entry = {
            "sensor": name,
            "quantity": quantity,
            "unit": unit,
            "mean_value": round(mean_value, 3),
            "normal_mean": round(normal_mean, 3),
            "change_percent": round(100 * (mean_value - normal_mean) / abs(normal_mean), 1)
            if normal_mean != 0 else None,
            "level_z_score": round(level_z, 1),
            "shape_score": round(shape, 1),
            "severity": _severity(max(abs(level_z), shape)),
        }
        if end_cycle > start_cycle:
            first = int(is_abnormal.idxmax())
            entry["percent_of_cycles_abnormal"] = round(100 * float(is_abnormal.mean()), 1)
            if is_abnormal.iloc[0]:
                # Abnormal from the very first cycle of the window: we do NOT know when it
                # started. Saying "started at start_cycle" would be a false onset.
                entry["onset"] = (
                    "already abnormal at the start of this window; "
                    "analyse earlier cycles to find when it began"
                )
            else:
                entry["onset"] = f"first abnormal at cycle {first} ({_timestamp(first)})"
        abnormal.append(entry)

    abnormal.sort(key=lambda e: max(abs(e["level_z_score"]), e["shape_score"]), reverse=True)
    return {
        "cycles": f"{start_cycle}-{end_cycle}" if end_cycle > start_cycle else str(start_cycle),
        "time_window": f"{_timestamp(start_cycle)} to {_timestamp(end_cycle)}",
        "how_to_read": "level_z_score: how far the average is from normal (|z|>3 abnormal). "
        "shape_score: how different the curve over the cycle is from the normal curve "
        "(1 = typical, >3 abnormal). For a range, the scores are medians over the cycles. "
        "normal_sensors are evidence too: a hypothesis that predicts a change in them is weakened.",
        "abnormal_sensors": abnormal,
        "normal_sensors": normal,
    }


def get_sensor_trend(
    sensors: list[str], start_cycle: int, end_cycle: int, points: int = 12
) -> dict:
    """How sensors developed over a range of cycles, in `points` time steps."""
    sensors = _check_sensors(sensors)
    _check_cycle(start_cycle)
    _check_cycle(end_cycle)
    if end_cycle <= start_cycle:
        raise ValueError("end_cycle must be > start_cycle")
    points = max(2, min(points, 24, end_cycle - start_cycle + 1))

    features = load_features().loc[start_cycle:end_cycle]
    buckets = np.array_split(features.index.to_numpy(), points)
    result = {}
    for name in sensors:
        quantity, unit, hz = SENSORS[name]
        steps = []
        for cycles in buckets:
            part = features.loc[cycles]
            dev = _deviation(name, part)
            steps.append({
                "cycles": f"{cycles[0]}-{cycles[-1]}",
                "start_time": _timestamp(int(cycles[0])),
                "mean": round(float(part[f"{name}_mean"].mean()), 3),
                "shape_score": round(float(dev["shape"].median()), 1),
            })
        result[name] = {
            "quantity": quantity,
            "unit": unit,
            "normal_mean": round(float(load_baseline().loc[name, "normal_mean"]), 3),
            "steps": steps,
        }
    return {"cycles": f"{start_cycle}-{end_cycle}", "trend": result}
