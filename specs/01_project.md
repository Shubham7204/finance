# Project Overview

## Project Configuration

- {USE_CASE} = GSK departmental operating expenditure (OPEX) and vendor spend forecasting and scenario analysis.
- {DATE_COLUMN} = `month` for both datasets. Treat it as a calendar month.
- {FORECAST_HORIZONS} = Any integer from 1 to 12 months ahead, supplied as `forecast_horizon`.
- The OPEX dataset uses `data/opex_timeseries_poc.csv`, with target `actual_opex_gbp` and entity `cost_center_id`.
- The vendor dataset uses `data/vendor_timeseries_poc.csv`, with target `actual_vendor_spend_gbp` and entity `vendor_id`.
- Resolve dataset and artifact paths from `gsk/`. Use OpenRouter for chat and configure the chat model with `OPENROUTER_MODEL`.

## Requirements

1. Build a GenAI + ML application where users can interact with trained models through a single LangGraph ReAct agent. Let the agent select and use the OPEX model, the vendor model or both based on the question and conversation context.

2. Perform EDA, preprocessing and feature engineering independently for the two datasets. Train one XGBoost Regressor per dataset, pooling all supported horizons in each fit. Use chronological validation and a simple baseline for evaluation only. Save both fitted models and support independent inference for either dataset.

3. Enable the agent to inspect feature metadata and native feature importance, retrieve historical data and execute forecasts at the requested horizons. Produce forecast values through ML inference and compute aggregations and adjustments from tool results.

4. Use native feature importance to prioritize relevant inputs and verify scenario effects through model inference. Support headcount changes, cost reduction, inflation, vendor switching, contract pricing and service volume changes where the data and model inputs support them. Do not use SHAP or LIME.

5. Compare vendors at equivalent service volumes and compatible service units. Account for service quality, available capacity, switching costs and contract constraints. For cross-dataset analysis, reconcile vendor spend to the vendor expense already embedded in departmental OPEX before applying a scenario adjustment.

6. Distinguish a monthly forecast at horizon `h` from cumulative expenditure across a requested range of months. Label the forecast origin, target month or range, and GBP units.

7. Build a Streamlit interface with natural language chat, follow-up questions, saved conversations in SQLite, forecast results and actual tool execution traces. Prefer a small set of general, composable tools over hardcoded question-specific workflows, and let the agent use historical data, conversation context and validated defaults before asking for missing information.

8. Keep dataset-specific schemas in a single source of truth without duplicating definitions across modules. Keep runtime artifacts minimal, validate inputs and disclose assumptions and limitations.

9. Follow the specifications sequentially.
   - `02_eda.md`
   - `03_model_development.md`
   - `04_agent_development.md`

Complete and validate each stage before proceeding. If the next specification is unavailable, stop.
