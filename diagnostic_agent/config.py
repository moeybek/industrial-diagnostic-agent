"""All settings in one place: file paths, model names and the simulated clock."""

import os
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Paths -----------------------------------------------------------------
DATASET_DIR = PROJECT_ROOT / "condition+monitoring+of+hydraulic+systems"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"          # cached features
MAINTENANCE_RECORDS_FILE = PROJECT_ROOT / "data" / "maintenance_records.csv"
MANUALS_DIR = PROJECT_ROOT / "docs" / "manuals"              # RAG source documents
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"               # ChromaDB files
FEEDBACK_FILE = PROJECT_ROOT / "feedback" / "validations.csv"

# --- Models ----------------------------------------------------------------
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def openai_key_is_set() -> bool:
    key = os.getenv("OPENAI_API_KEY", "")
    return key.startswith("sk-") and key != "sk-..."


# --- Simulated clock ---------------------------------------------------------
# The dataset has cycle numbers, not timestamps. To ask questions like
# "what happened in the last 24 hours?" we pretend the cycles ran back to back:
# cycle 1 started at DATA_START and every cycle lasts 60 seconds.
# This is an assumption for the demo, not something the dataset states.
DATA_START = datetime(2026, 11, 25, 8, 0)
CYCLE_SECONDS = 60
NUMBER_OF_CYCLES = 2205


def cycle_start_time(cycle: int) -> datetime:
    return DATA_START + timedelta(seconds=(cycle - 1) * CYCLE_SECONDS)


def now() -> datetime:
    """'Now' is the end of the last recorded cycle."""
    return cycle_start_time(NUMBER_OF_CYCLES) + timedelta(seconds=CYCLE_SECONDS)


def cycles_in_last_hours(hours: float) -> tuple[int, int]:
    """First and last cycle of the last `hours` hours."""
    count = int(hours * 3600 / CYCLE_SECONDS)
    first = max(1, NUMBER_OF_CYCLES - count + 1)
    return first, NUMBER_OF_CYCLES
