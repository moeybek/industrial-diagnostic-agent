"""The diagnostic agent: one LLM + six tools + a structured report.

How it works (this is the loop in the README flowchart):

    1. The LLM reads the engineer's question and the tool descriptions.
    2. It decides which tool(s) to call, with which arguments.
    3. LangChain runs the tools and gives the results back to the LLM.
    4. The LLM decides: enough evidence? If not, back to step 2.
    5. If yes, it fills in the DiagnosticReport.

`create_agent` (LangChain, built on LangGraph) runs this loop for us.

Try it from the terminal:

    python -m diagnostic_agent.agent "Investigate the abnormal behaviour during cycle 125."
"""

import sys
from collections.abc import Callable

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI

from diagnostic_agent import config
from diagnostic_agent.report import DiagnosticReport
from diagnostic_agent.tools import ALL_TOOLS

# Two safety limits, so an investigation always ends with a report:
TOOL_BUDGET = 15  # after 15 tool calls, further calls are blocked -> the agent must write the report
MAX_STEPS = 60    # hard stop for the whole graph (each tool call = 2 steps: model + tools)


def system_prompt() -> str:
    last_24h = config.cycles_in_last_hours(24)
    last_1h = config.cycles_in_last_hours(1)
    return f"""You are a diagnostic assistant for maintenance engineers. You investigate
abnormal behaviour of a hydraulic system (test rig with cooler, directional valve, pump
and accumulator; 17 sensors) and write an evidence-based diagnostic report.

TIME
- The system runs 60-second load cycles, numbered 1 to {config.NUMBER_OF_CYCLES}.
- Now is {config.now():%Y-%m-%d %H:%M}. The latest cycle is {config.NUMBER_OF_CYCLES}.
- Last hour = cycles {last_1h[0]}-{last_1h[1]}. Last 24 hours = cycles {last_24h[0]}-{last_24h[1]}.
- Cycle N started at {config.DATA_START:%Y-%m-%d %H:%M} + (N-1) minutes.

HOW TO INVESTIGATE
1. Start with detect_anomalies for the cycle or period in question.
2. Look closer at the abnormal sensors: get_sensor_trend (when did it start? getting
   worse?) and get_historical_statistics (what is normal?).
3. Think about which components could physically explain the pattern of abnormal
   sensors. Consider more than one hypothesis. For EACH hypothesis, list the symptoms
   you would expect if it were true, then check them against the data, including the
   NORMAL sensors. An expected symptom that is missing is contradicting evidence.
4. Check search_maintenance_records for related past repairs and incidents.
5. Use search_technical_documents to find causes, symptoms and checks in the manuals.
   The manuals do not know our sensor names (PS4, TS1, ...): search by physical
   symptom and component, e.g. "high oil temperature cooler" or "pump internal leakage".
6. Ask yourself: is there enough evidence to rank the hypotheses? If not, gather more.
   Then write the report.

BUDGET
You have at most {TOOL_BUDGET} tool calls. Plan them. Do not repeat a search that already
returned nothing useful. If a tool says the limit is reached, write the report right away
with the evidence you have and mention what you could not check under uncertainties.

RULES FOR EVIDENCE
- Every number in the report must come from a tool result. Never invent values.
- Only cite document passages that a search actually returned, with its page number.
- Virtual/calculated sensors (CE, CP, SE) are derived from other sensors: do not count
  them as independent confirmation.
- Many sensors can deviate at once because one fault affects the whole circuit
  (e.g. oil temperature changes viscosity). Look for the most likely primary cause.
- The sensor with the largest deviation is not automatically the root cause. Do not
  build a diagnosis on one sensor whose position in the circuit you do not know.
- Maintenance history is context, not proof. The current sensor evidence decides.
- Confidence "high" only if the expected symptoms are present AND nothing important
  contradicts the hypothesis. Never leave contradicting_evidence empty without checking.
- Be honest about uncertainty. The engineer validates your report before any action.
- If a tool returns an ERROR, read it and call the tool again correctly.
"""


def build_agent(model=None):
    """`model` can be replaced, e.g. by a fake model in the tests."""
    return create_agent(
        model=model or ChatOpenAI(model=config.OPENAI_MODEL),
        tools=ALL_TOOLS,
        system_prompt=system_prompt(),
        response_format=ToolStrategy(DiagnosticReport),
        middleware=[ToolCallLimitMiddleware(run_limit=TOOL_BUDGET, exit_behavior="continue")],
    )


def investigate(
    question: str, on_step: Callable[[dict], None] | None = None, model=None
) -> tuple[DiagnosticReport | None, list[dict]]:
    """Run one investigation. Returns the report and the list of steps the agent took.

    `on_step` is called for every step as it happens (the web UI uses it to show
    progress live). A step is a dict like:
        {"type": "tool_call", "tool": "detect_anomalies", "args": {...}}
        {"type": "tool_result", "tool": "detect_anomalies", "content": "..."}
        {"type": "reasoning", "content": "..."}
    """
    agent = build_agent(model)
    tool_names = {t.name for t in ALL_TOOLS}
    steps: list[dict] = []
    report = None

    def record(step: dict) -> None:
        steps.append(step)
        if on_step:
            on_step(step)

    stream = agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": MAX_STEPS},
        stream_mode="updates",
    )
    for update in stream:
        for node_output in update.values():
            if not isinstance(node_output, dict):
                continue
            for message in node_output.get("messages", []):
                if message.type == "ai":
                    if isinstance(message.content, str) and message.content.strip():
                        record({"type": "reasoning", "content": message.content})
                    for call in message.tool_calls:
                        if call["name"] in tool_names:
                            record({"type": "tool_call", "tool": call["name"], "args": call["args"]})
                elif message.type == "tool" and message.name in tool_names:
                    record({"type": "tool_result", "tool": message.name, "content": message.content})
            if node_output.get("structured_response") is not None:
                report = node_output["structured_response"]

    return report, steps


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Investigate the abnormal behaviour of the hydraulic system during cycle 125."
    if not config.openai_key_is_set():
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

    def show(step: dict) -> None:
        if step["type"] == "tool_call":
            print(f"-> {step['tool']}({step['args']})")
        elif step["type"] == "reasoning":
            print(f"   thinking: {step['content'][:200]}")

    print(f"Question: {question}\n")
    final_report, _ = investigate(question, on_step=show)
    print()
    print(final_report.model_dump_json(indent=2) if final_report else "No report produced.")
