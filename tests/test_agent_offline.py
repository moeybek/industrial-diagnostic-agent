"""Test the agent loop WITHOUT calling OpenAI.

A fake model replays a fixed script of decisions: first call detect_anomalies,
then write the report. This checks that the wiring (tools, loop, structured
report, step recording) works, for free and in a second.
It does NOT test whether the real LLM makes good decisions; that needs the
evaluation with real API calls (week 7).
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from diagnostic_agent.agent import investigate
from diagnostic_agent.report import DiagnosticReport


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self  # the fake model ignores the tool list


REPORT = {
    "summary": "Cooler failure suspected.",
    "investigated_period": "cycle 125",
    "abnormalities": [{"sensor": "TS1", "observation": "hot", "severity": "strong"}],
    "hypotheses": [{
        "root_cause": "Fouled cooler",
        "component": "cooler",
        "confidence": "high",
        "supporting_evidence": ["TS1 high"],
        "contradicting_evidence": [],
        "document_references": [],
    }],
    "relevant_maintenance_history": [],
    "uncertainties": [],
    "recommended_checks": ["Inspect cooler"],
}


def test_agent_calls_tool_and_returns_report():
    script = iter([
        AIMessage(content="", tool_calls=[
            {"name": "detect_anomalies", "args": {"start_cycle": 125}, "id": "call_1"},
        ]),
        AIMessage(content="", tool_calls=[
            {"name": "DiagnosticReport", "args": REPORT, "id": "call_2"},
        ]),
    ])

    report, steps = investigate("What happened in cycle 125?", model=ScriptedModel(messages=script))

    assert isinstance(report, DiagnosticReport)
    assert report.hypotheses[0].component == "cooler"
    assert [s["type"] for s in steps] == ["tool_call", "tool_result"]
    assert steps[0]["tool"] == "detect_anomalies"
    assert '"abnormal_sensors"' in steps[1]["content"]


def test_tool_budget_stops_endless_investigation_but_still_gives_report():
    from diagnostic_agent.agent import TOOL_BUDGET

    def call(i):
        return AIMessage(content="", tool_calls=[
            {"name": "detect_anomalies", "args": {"start_cycle": 125}, "id": f"call_{i}"},
        ])

    # The fake model tries one call MORE than the budget allows, then writes the report.
    script = iter([call(i) for i in range(TOOL_BUDGET + 1)] + [
        AIMessage(content="", tool_calls=[{"name": "DiagnosticReport", "args": REPORT, "id": "r"}]),
    ])
    report, steps = investigate("Loop forever", model=ScriptedModel(messages=script))

    assert isinstance(report, DiagnosticReport)
    results = [s["content"] for s in steps if s["type"] == "tool_result"]
    assert "limit" in results[-1].lower()  # the extra call was blocked
