"""Maintenance history of the hydraulic system.

The records in data/maintenance_records.csv are SYNTHETIC: the UCI dataset
has no maintenance history, so we wrote a plausible one for the demo.
Later (week 4) this can move into SQLite or connect to a real CMMS.
"""

import pandas as pd

from diagnostic_agent import config

COMPONENTS = ["pump", "valve", "cooler", "accumulator", "filter", "oil", "sensor", "general"]


def load_records() -> pd.DataFrame:
    return pd.read_csv(config.MAINTENANCE_RECORDS_FILE, parse_dates=["date"])


def search_maintenance_records(component: str | None = None, keyword: str | None = None) -> dict:
    """Maintenance records, optionally filtered by component and/or a keyword."""
    records = load_records()
    if component:
        component = component.lower()
        if component not in COMPONENTS:
            raise ValueError(f"Unknown component '{component}'. Valid: {COMPONENTS}")
        records = records[records["component"] == component]
    if keyword:
        records = records[records["description"].str.contains(keyword, case=False)]

    records = records.sort_values("date", ascending=False)
    return {
        "today": config.now().strftime("%Y-%m-%d"),
        "number_of_records": len(records),
        "records": [
            {
                "record_id": r.record_id,
                "date": r.date.strftime("%Y-%m-%d"),
                "component": r.component,
                "type": r.type,
                "description": r.description,
            }
            for r in records.itertuples()
        ],
    }
