"""Test that the web UI renders, using Streamlit's built-in test runner (no browser, no API)."""

from streamlit.testing.v1 import AppTest

from diagnostic_agent.report import DiagnosticReport
from tests.test_agent_offline import REPORT


def test_app_starts_without_errors():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Hydraulic system investigation"


def test_app_renders_a_report():
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.session_state["result"] = {
        "question": "What happened in cycle 125?",
        "report": DiagnosticReport(**REPORT),
        "steps": [
            {"type": "tool_call", "tool": "detect_anomalies", "args": {"start_cycle": 125}},
            {"type": "tool_result", "tool": "detect_anomalies", "content": '{"abnormal_sensors": []}'},
        ],
        "seconds": 12.3,
    }
    app.run()
    assert not app.exception
    assert "Cooler failure suspected." in [i.value for i in app.info]
