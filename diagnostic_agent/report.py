"""The structure of the diagnostic report.

The agent must fill in exactly these fields (LangChain enforces it), so every
report has the same shape and the web UI can display it reliably.
"""

from typing import Literal

from pydantic import BaseModel, Field


class SensorAbnormality(BaseModel):
    sensor: str = Field(description="Sensor name, e.g. 'TS1'")
    observation: str = Field(
        description="What is abnormal, with numbers and units from the tools, "
        "e.g. 'Mean 53.7 °C vs. normal 36.3 °C (+48 %)'"
    )
    severity: Literal["moderate", "strong"]


class DocumentReference(BaseModel):
    document: str = Field(description="Document title exactly as returned by the search tool")
    page: int | None = Field(description="Page number from the search tool, or null if none")
    excerpt: str = Field(description="Short quote (max. 2 sentences) from the retrieved text")


class Hypothesis(BaseModel):
    root_cause: str = Field(description="Suspected root cause, in one sentence")
    component: Literal["cooler", "valve", "pump", "accumulator", "filter/oil", "sensor", "other"]
    confidence: Literal["low", "medium", "high"]
    supporting_evidence: list[str] = Field(
        description="Facts from sensor data and maintenance records that support this hypothesis"
    )
    contradicting_evidence: list[str] = Field(
        description="Facts that speak against it or are missing. Empty list if none."
    )
    document_references: list[DocumentReference] = Field(
        description="Passages from the technical documents that support it. Only from search results."
    )


class DiagnosticReport(BaseModel):
    summary: str = Field(description="2-3 sentences for the engineer: what is wrong and what to do first")
    investigated_period: str = Field(description="Cycles and time window that were analysed")
    abnormalities: list[SensorAbnormality]
    hypotheses: list[Hypothesis] = Field(description="Ranked: most likely first")
    relevant_maintenance_history: list[str] = Field(
        description="Relevant maintenance records with record ID and date"
    )
    uncertainties: list[str] = Field(
        description="What the engineer must validate, and the limits of this analysis"
    )
    recommended_checks: list[str] = Field(
        description="Concrete inspection steps for the engineer, most important first"
    )
