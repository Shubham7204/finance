# GSK spend forecasting

The Streamlit chat runs a single LangGraph ReAct agent over the trained OPEX and vendor XGBoost pipelines using four composable tools rather than hardcoded workflows. See the [agent specification](specs/04_agent_development.md) and [model review](specs/03_model_development_findings.md).

## Architecture

- **`gsk/forecasting.py`** — Minimal registry-driven feature reconstruction and cached `.pkl` inference (`predict_from_history`, `forecast_months`, `score_origin_rows`, `native_importance`). Driven directly from `pickle/model_registry.json` with no duplicated dataset schemas.
- **Four composable tools (`gsk/agent/tools.py`, `gsk/agent/service.py`)**:
  - `inspect_models`: model metadata, SQL table columns, native XGBoost gain importance extracted directly from the fitted `.pkl`, editable scenario inputs, and observed training ranges.
  - `query_data`: read-only SQLite SQL over the `opex` and `vendor` CSV tables for entity lookup, historical spend, prior-month vendor capacity/quality/contract facts, and vendor-to-OPEX reconciliation.
  - `predict`: unified monthly (`start_horizon` omitted) and cumulative (`start_horizon..horizon`) forecasting and conditional scenario comparison (`overrides` with `set`, `percent`, or `delta`, returning structured support/OOD warnings).
  - `calculate`: safe AST arithmetic evaluator for combining deltas, spare capacity, and one-time switching costs.
- **`gsk/agent/graph.py` & `conversation.py`** — LangGraph `StateGraph` with bounded context, retries, step/tool/time limits, a reserved tool-less final summary step, and SQLite conversation persistence (`SqliteSaver`).
- **`gsk/app.py`** — Streamlit chat UI with saved threads, streaming tool progress, and collapsible exact tool traces (tables, line/bar charts, SQL previews, and warnings).

## Run locally

Use Python 3.13 from the workspace root in PowerShell:

```powershell
python -m pip install -r gsk/requirements.txt
if (-not (Test-Path gsk/.env)) { Copy-Item gsk/.env.example gsk/.env }
```

Set `OPENROUTER_API_KEY` in `gsk/.env` or the environment (`OPENROUTER_MODEL` defaults to `nvidia/nemotron-3.5-super-vl:free`).

```powershell
python -m streamlit run gsk/app.py --server.address 127.0.0.1
```

## Verification

```powershell
python -m pytest gsk/tests -m "not live" -q
python -m pytest gsk/tests -m live -q -rs
```
