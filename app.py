"""Web UI for the diagnostic agent.

Start it with:

    streamlit run app.py

Then open http://localhost:8501 in your browser.
"""

import csv
import json
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from diagnostic_agent import config, knowledge_base
from diagnostic_agent.agent import investigate

st.set_page_config(page_title="Hydraulic Diagnostic Agent", page_icon="🔧", layout="wide")

EXAMPLE_QUESTIONS = [
    "Investigate the abnormal behaviour of the hydraulic system during cycle 125.",
    "Why has the hydraulic system's performance deteriorated over the last 24 hours?",
    "The operator reports that the machine reacts slowly in cycle 1942. What could be the cause?",
    "Is the hydraulic system behaving normally in the last hour?",
]

# How each tool appears in the progress log, matching the flowchart steps.
TOOL_LABELS = {
    "detect_anomalies": "📊 Analyse sensor data: detect anomalies",
    "get_sensor_data": "📊 Analyse sensor data: read measurements",
    "get_historical_statistics": "📊 Analyse sensor data: compare with normal operation",
    "get_sensor_trend": "📈 Analyse sensor data: trend over time",
    "search_maintenance_records": "🗂️ Retrieve maintenance history",
    "search_technical_documents": "📚 Search technical manuals",
}
CONFIDENCE_COLORS = {"high": "green", "medium": "orange", "low": "gray"}


# ---------------------------------------------------------------------------
# Sidebar: is everything set up?
# ---------------------------------------------------------------------------

def sidebar() -> bool:
    st.sidebar.title("🔧 Diagnostic Agent")
    st.sidebar.caption("Hydraulic test rig · UCI condition monitoring data")

    checks = [
        (config.DATASET_DIR.exists(), "Sensor dataset", "Unzip the UCI dataset into the project folder."),
        (config.openai_key_is_set(), "OpenAI API key", "Copy .env.example to .env and add your key."),
        (knowledge_base.knowledge_base_exists(), "Knowledge base",
         "Run: python -m diagnostic_agent.knowledge_base"),
    ]
    st.sidebar.subheader("System check")
    for ok, label, fix in checks:
        st.sidebar.markdown(f"{'✅' if ok else '❌'} {label}")
        if not ok:
            st.sidebar.caption(fix)

    st.sidebar.subheader("Documents")
    for path in sorted(config.MANUALS_DIR.iterdir()):
        if path.suffix.lower() in {".pdf", ".html", ".md", ".txt"}:
            st.sidebar.caption(f"📄 {path.name}")

    st.sidebar.subheader("Settings")
    st.sidebar.caption(f"Model: `{config.OPENAI_MODEL}`")
    st.sidebar.caption(f"Simulated time now: {config.now():%Y-%m-%d %H:%M}")
    st.sidebar.caption("Maintenance records are synthetic (demo data).")

    return config.DATASET_DIR.exists() and config.openai_key_is_set()


# ---------------------------------------------------------------------------
# Running an investigation
# ---------------------------------------------------------------------------

def run_investigation(question: str) -> None:
    start = time.time()
    with st.status("Investigating ...", expanded=True) as status:
        def show_step(step: dict) -> None:
            if step["type"] == "tool_call":
                args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
                st.write(f"{TOOL_LABELS.get(step['tool'], step['tool'])}  \n`{step['tool']}({args})`")
            elif step["type"] == "reasoning":
                st.caption(f"💭 {step['content']}")

        try:
            report, steps = investigate(question, on_step=show_step)
        except Exception as error:  # noqa: BLE001 - show any API/agent error in the UI
            status.update(label="Investigation failed", state="error")
            st.error(f"{type(error).__name__}: {error}")
            return

        seconds = time.time() - start
        n_calls = sum(1 for s in steps if s["type"] == "tool_call")
        if report is None:
            status.update(label="The agent did not produce a report", state="error")
            return
        status.update(
            label=f"Investigation finished in {seconds:.0f} s with {n_calls} tool calls",
            state="complete",
            expanded=False,
        )

    st.session_state["result"] = {
        "question": question,
        "report": report,
        "steps": steps,
        "seconds": seconds,
    }


# ---------------------------------------------------------------------------
# Showing the report
# ---------------------------------------------------------------------------

def show_report(result: dict) -> None:
    report = result["report"]

    st.header("Diagnostic report")
    st.caption(f"Question: {result['question']}  ·  Period: {report.investigated_period}")
    st.info(report.summary)

    st.subheader("Observed sensor abnormalities")
    if report.abnormalities:
        st.dataframe(
            pd.DataFrame([a.model_dump() for a in report.abnormalities]),
            hide_index=True,
        )
    else:
        st.write("No abnormal sensors reported.")

    st.subheader("Root-cause hypotheses (most likely first)")
    for rank, h in enumerate(report.hypotheses, start=1):
        color = CONFIDENCE_COLORS[h.confidence]
        with st.container(border=True):
            st.markdown(
                f"**#{rank} {h.root_cause}**  \n"
                f"Component: `{h.component}` · Confidence: :{color}[**{h.confidence}**]"
            )
            left, right = st.columns(2)
            with left:
                st.markdown("**Supporting evidence**")
                for item in h.supporting_evidence:
                    st.markdown(f"- {item}")
            with right:
                st.markdown("**Contradicting or missing evidence**")
                for item in h.contradicting_evidence or ["None reported"]:
                    st.markdown(f"- {item}")
            if h.document_references:
                st.markdown("**Technical documentation**")
                for ref in h.document_references:
                    page = f", page {ref.page}" if ref.page else ""
                    st.markdown(f"- 📄 *{ref.document}*{page}: “{ref.excerpt}”")

    left, right = st.columns(2)
    with left:
        st.subheader("Relevant maintenance history")
        for item in report.relevant_maintenance_history or ["None found"]:
            st.markdown(f"- {item}")
    with right:
        st.subheader("Uncertainties to validate")
        for item in report.uncertainties:
            st.markdown(f"- ⚠️ {item}")

    st.subheader("Recommended checks")
    for number, item in enumerate(report.recommended_checks, start=1):
        st.markdown(f"{number}. {item}")

    st.download_button(
        "⬇️ Download report (JSON)",
        data=report.model_dump_json(indent=2),
        file_name="diagnostic_report.json",
        mime="application/json",
    )

    show_trace(result["steps"])
    show_validation_form(result)


def show_trace(steps: list[dict]) -> None:
    """Every tool call with its exact input and output: full traceability."""
    st.subheader("Investigation trace")
    st.caption("Exactly what the agent asked each tool, and what it got back.")
    calls = [s for s in steps if s["type"] == "tool_call"]
    results = [s for s in steps if s["type"] == "tool_result"]
    for number, (call, output) in enumerate(zip(calls, results), start=1):
        with st.expander(f"{number}. {call['tool']}"):
            st.markdown("**Input**")
            st.json(call["args"])
            st.markdown("**Output**")
            try:
                st.json(json.loads(output["content"]), expanded=False)
            except json.JSONDecodeError:
                st.code(output["content"])


def show_validation_form(result: dict) -> None:
    """The engineer has the last word. Feedback is saved to measure accuracy later."""
    st.subheader("Engineer validation")
    with st.form("validation"):
        verdict = st.radio(
            "Is the top hypothesis correct?",
            ["Confirmed", "Partly correct", "Rejected", "Not yet checked"],
            horizontal=True,
        )
        actual = st.selectbox(
            "Actual root cause component (if known)",
            ["unknown", "cooler", "valve", "pump", "accumulator", "filter/oil", "sensor", "other"],
        )
        comment = st.text_area("Comment")
        if st.form_submit_button("Save validation"):
            save_validation(result, verdict, actual, comment)
            st.success(f"Saved to {config.FEEDBACK_FILE.relative_to(config.PROJECT_ROOT)}")


def save_validation(result: dict, verdict: str, actual: str, comment: str) -> None:
    config.FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new = not config.FEEDBACK_FILE.exists()
    top = result["report"].hypotheses[0] if result["report"].hypotheses else None
    with open(config.FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "question", "top_hypothesis_component", "top_confidence",
                             "verdict", "actual_component", "seconds_to_diagnose", "tool_calls", "comment"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            result["question"],
            top.component if top else "",
            top.confidence if top else "",
            verdict,
            actual,
            round(result["seconds"]),
            sum(1 for s in result["steps"] if s["type"] == "tool_call"),
            comment,
        ])


# ---------------------------------------------------------------------------
# "How it works" tab
# ---------------------------------------------------------------------------

AGENT_FLOW = """
digraph {
  rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  A [label="Reported anomaly"]; B [label="Diagnostic agent\\n(LLM)", fillcolor="#d6e4f7"];
  C [label="Analyse sensor data"]; D [label="Search technical manuals"]; E [label="Retrieve maintenance history"];
  F [label="Evaluate diagnostic hypotheses"]; G [label="Sufficient evidence?", shape=diamond, fillcolor="#fff4d6"];
  H [label="Diagnostic report"]; I [label="Engineer validation", fillcolor="#dff3e3"];
  A -> B; B -> C; B -> D; B -> E; C -> F; D -> F; E -> F; F -> G;
  G -> B [label="No"]; G -> H [label="Yes"]; H -> I;
}
"""

RAG_FLOW = """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname="Helvetica"];
  A [label="Technical PDFs\\n& web pages"]; B [label="Text extraction\\n(pypdf, per page)"];
  C [label="Chunking\\n(~1000 characters)"]; D [label="Embeddings\\n(OpenAI)"]; E [label="Vector database\\n(ChromaDB)"];
  A -> B -> C -> D -> E;
}
"""


def how_it_works() -> None:
    st.subheader("Investigation loop")
    st.graphviz_chart(AGENT_FLOW)
    st.markdown(
        "The LLM decides which tool to call next. After every tool result it decides again: "
        "*is there enough evidence?* If not, it calls more tools. If yes, it writes the report."
    )
    st.subheader("Knowledge base (RAG)")
    st.graphviz_chart(RAG_FLOW)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

ready = sidebar()
investigate_tab, how_tab = st.tabs(["Investigate", "How it works"])

with investigate_tab:
    st.title("Hydraulic system investigation")
    st.write("Describe the abnormal behaviour. The agent analyses the sensor data, "
             "maintenance history and technical manuals, and writes a diagnostic report.")

    st.caption("Examples:")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, key=example):
            st.session_state["question"] = example

    question = st.text_area("Your question", key="question", height=90)
    if st.button("🔍 Investigate", type="primary", disabled=not (ready and question.strip())):
        st.session_state.pop("result", None)
        run_investigation(question.strip())
    if not ready:
        st.warning("Complete the system check in the sidebar to start an investigation.")

    if "result" in st.session_state:
        show_report(st.session_state["result"])

with how_tab:
    how_it_works()
