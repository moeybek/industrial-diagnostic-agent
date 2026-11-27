# Industrial Diagnostic Agent

An AI agent that investigates abnormal behaviour of a hydraulic system and writes an
evidence-based diagnostic report for the maintenance engineer.

## The problem

Troubleshooting industrial machines is time-consuming and fragmented.

When a hydraulic system on a production line starts behaving abnormally (pressure
fluctuates, oil temperature rises, efficiency drops), a maintenance engineer typically has to:

1. Examine historical sensor measurements.
2. Determine which measurements are abnormal.
3. Investigate correlations between physical parameters.
4. Review previous maintenance records.
5. Search technical manuals.
6. Identify potential root causes.
7. Document the findings.

The information is spread across different systems, and the investigation takes both
time and engineering expertise.

## What the agent does

The agent automates the investigation by retrieving, analysing and connecting
information from different sources. An engineer asks, for example:

> Why has the hydraulic system's performance deteriorated over the last 24 hours?

The agent independently:

- retrieves the relevant sensor measurements,
- compares them against normal operating conditions,
- detects abnormal patterns,
- examines historical maintenance incidents,
- searches the technical documentation,
- generates evidence-based diagnostic hypotheses.

**This project is not about predicting machine failures.** It automates the engineering
investigation that follows an observed anomaly. The engineer validates the result.

```mermaid
flowchart TD
    A["Reported anomaly"] --> B["Diagnostic agent"]
    B --> C["Analyse sensor data"]
    B --> D["Search technical manuals"]
    B --> E["Retrieve maintenance history"]
    C --> F["Evaluate diagnostic hypotheses"]
    D --> F
    E --> F
    F --> G{"Sufficient evidence?"}
    G -->|No| B
    G -->|Yes| H["Diagnostic report"]
    H --> I["Engineer validation"]
```

### The diagnostic report contains

- Observed sensor abnormalities
- Potential root causes, ranked, with confidence
- Supporting and contradicting evidence
- Supporting passages from the technical documentation, with document and page number
- Relevant maintenance history
- Uncertainties that need engineer validation, and recommended checks

### How we measure business value

- Reduction in mean time to diagnose (MTTD)
- Accuracy of root-cause hypotheses
- Reduction in manual investigation effort
- Quality and traceability of the supporting evidence
- Reduction in unnecessary maintenance interventions

The web UI records the time per investigation, and the engineer's validation
(confirmed / rejected, actual cause) is saved to `feedback/validations.csv`. This data
is the basis for measuring MTTD and accuracy.

## Knowledge base (RAG)

```mermaid
flowchart LR
    A["Technical PDFs"] --> B["Text extraction"]
    B --> C["Chunking"]
    C --> D["Embeddings"]
    D --> E["Vector database"]
```

During an investigation the agent searches this knowledge base and combines what it
finds with the sensor analysis.

| Step | Implementation |
|---|---|
| Text extraction | `pypdf`, one document per page so page numbers are kept |
| Chunking | LangChain `RecursiveCharacterTextSplitter`, ~1000 characters, 150 overlap |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector database | ChromaDB, stored in `vectorstore/` |

Documents (in `docs/manuals/`):

- [Parker: Hydraulic Power Units, Installation & Maintenance Manual](https://www.parker.com/content/dam/Parker-com/Literature/Hydraulic-Pump-Division/Power-Units-Files/hydraulic-power-units-installation-maintenance-manual.pdf)
- [Parker: P1/PD 18cc-140cc Pump Service Manual](https://www.parker.com/content/dam/Parker-com/Literature/Hydraulic-Pump-Division/P1-PD-18cc-140cc-Service-Manual.pdf)
- [Parker: HY13-1521 Tandem Pump Service Manual](https://www.parker.com/content/dam/Parker-com/Literature/Pump---Motor-Division/Service-Manuals/PDFs/HY13-1521-HP2-Tandem-Pump-Service-Manual-FINAL.pdf)
- [Bosch Rexroth: Failures, causes and advices](https://www.boschrexroth.com/en/pl/service-and-support/service/repairs/failures-causes-and-advices/)
- `hydraulic_test_rig_description.md`: our own summary of the test rig

The third-party manuals are copyrighted, so they are kept out of git (see `.gitignore`).

## Setup

**1. Dataset.** Download the [UCI Hydraulic System Condition Monitoring](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
dataset and unzip it into this folder, so you have `condition+monitoring+of+hydraulic+systems/PS1.txt` etc.

**2. Manuals.** Parker blocks automated downloads, so open the three Parker links above in
your browser and save the PDFs into `docs/manuals/`, keeping their original file names.
Save the Bosch Rexroth web page as `docs/manuals/boschrexroth_failures_causes_and_advices.html`
(web pages are read as HTML; their text is extracted automatically).
Any other PDF, HTML, Markdown or text file in that folder is picked up too.

**3. Python environment.**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**4. OpenAI key.** Copy `.env.example` to `.env` and put your key in it.
`.env` is in `.gitignore`, so the key never ends up in git.

**5. Build the knowledge base** (once, and again whenever you add documents):

```bash
python -m diagnostic_agent.knowledge_base
```

## Run

Web UI (opens at http://localhost:8501):

```bash
streamlit run app.py
```

Or from the terminal:

```bash
python -m diagnostic_agent.agent "Investigate the abnormal behaviour of the hydraulic system during cycle 125."
```

Tests (no API key needed, no costs):

```bash
pytest
```

## Project structure

Read the code in this order:

```
diagnostic_agent/
├── config.py           1. paths, model names, the simulated clock
├── sensor_data.py      2. sensor analysis: plain pandas, no AI
├── maintenance.py      3. maintenance records lookup
├── knowledge_base.py   4. RAG: extract, chunk, embed, store, search
├── tools.py            5. wraps 2-4 as tools the LLM can call
├── report.py           6. the structure the report must follow
└── agent.py            7. the agent: LLM + tools + loop + report
app.py                  8. Streamlit web UI
tests/                  tests for tools, agent loop (fake LLM) and UI
notebooks/              week 1 data exploration
data/maintenance_records.csv   synthetic maintenance history
docs/manuals/           documents for the knowledge base
```

## The agent's tools

| Tool | What it does |
|---|---|
| `detect_anomalies` | Compares one cycle or a range against normal; reports LEVEL and SHAPE deviations per sensor |
| `get_sensor_data` | Mean, min, max, spread of sensors in one cycle |
| `get_historical_statistics` | Normal values per sensor from a healthy reference period |
| `get_sensor_trend` | How sensors developed over a range of cycles |
| `search_maintenance_records` | Past repairs, inspections and incidents |
| `search_technical_documents` | RAG search in the manuals, with page numbers |

**Level vs. shape.** A cooler fault changes the *level* of the temperatures (the oil gets
hotter). A valve fault barely changes the average pressure but changes the *shape* of the
pressure curve, because the valve switches late. Checking only averages would miss valve,
pump and accumulator faults, so `detect_anomalies` checks both.

## Assumptions and limitations

- **Simulated clock.** The dataset has cycle numbers, not timestamps. We assume the
  2205 cycles of 60 s ran back to back, starting 2026-11-25 08:00, so "now" is the end of
  cycle 2205 and "the last 24 hours" are cycles 766-2205.
- **Synthetic maintenance records.** The dataset has no maintenance history; the records
  in `data/maintenance_records.csv` are invented for the demo.
- **Healthy baseline from the labels.** The reference period ("normal") is the 21 cycles
  where all components were in perfect condition. In a plant this would be e.g. the week
  after an overhaul. Apart from this, the agent never sees the labels.
- **Lab rig, not a production line.** Faults were set deliberately in a planned
  sequence, not caused by natural wear.

## Known weaknesses (first real runs, `gpt-4.1-mini`)

| Question | Truth (labels) | Agent's top hypothesis |
|---|---|---|
| Cycle 125, first prompt | Cooler 3 % | ❌ Pump (high), misled by PS4 = 0 bar and the pump records |
| Cycle 125, improved prompt | Cooler 3 % | ✅ Cooler (high), pump second with contradicting evidence |
| Last 24 hours | Several overlapping faults (cooler 20 %, accumulator, valve, pump phases) | ❌ Pump (high) |

Observed failure modes:

- **Anchoring** on the sensor with the largest deviation (PS4 reads 0 bar in most cycles).
- **Confirmation from history:** the synthetic pump records are taken as proof.
- **Overlapping faults:** the "last 24 hours" window mixes several fault phases; the agent
  looks for one cause.
- **Ignored rules:** sometimes leaves `contradicting_evidence` empty despite the prompt.

Single runs are anecdotes. The next step is an evaluation set of labelled cycles to
measure accuracy systematically before changing prompts, tools or the model.

## Roadmap

| Step | Status |
|---|---|
| Explore the data (`notebooks/01_explore_data.ipynb`) | ✅ |
| Analysis functions and tools | ✅ |
| Agent with LangChain + structured report | ✅ |
| Maintenance records + technical documents (RAG) | ✅ (records in CSV) |
| Web UI with engineer validation | ✅ |
| Evaluation: run the agent on labelled test cycles and score it | next |
| Tracing with LangSmith (switch on in `.env`) | ready, not yet used |
| ML-based anomaly detection (scikit-learn) | later |
| Maintenance records in SQLite | later |
| MCP integration | later |
