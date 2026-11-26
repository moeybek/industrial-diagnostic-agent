# Industrial Diagnostic Agent

An AI agent that helps a maintenance engineer investigate abnormal behaviour
of a hydraulic system, built step by step to learn Agentic AI.

## Current status: Week 1 — understand the data

No agent yet. This week is only about the data: what the machine is,
what the sensors measure, and what "faulty" looks like.

## Setup

1. Download the [UCI Hydraulic System Condition Monitoring](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)
   dataset and unzip it into this folder, so you have
   `condition+monitoring+of+hydraulic+systems/PS1.txt` and so on.
   The dataset is not in git because it is 531 MB.

2. Create a virtual environment and install the packages:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Open `notebooks/01_explore_data.ipynb` in VS Code and select the
   `.venv` Python as the kernel.

## Project structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── 01_explore_data.ipynb   ← start here
└── condition+monitoring+of+hydraulic+systems/   (dataset, not in git)
```

## Roadmap

| Week | Focus |
|---|---|
| **1** | **Explore the data, define "healthy", pick test cases** |
| 2 | Python functions that query and summarise measurements |
| 3 | First agent: a hand-written loop, then LangGraph |
| 4 | Maintenance records (SQLite) |
| 5 | Technical documentation (ChromaDB) |
| 6 | ML anomaly detection |
| 7 | MCP, human-in-the-loop, error handling |
| 8 | Interface, deployment, write-up |
