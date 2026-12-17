# GSK spend forecasting

A Streamlit chat over two XGBoost models (departmental OPEX and vendor spend), run by a LangGraph agent with four tools. The same code runs on a laptop and as a Databricks App.

| | Local | Databricks App |
|---|---|---|
| LLM | Groq `openai/gpt-oss-120b` | `databricks-gpt-oss-120b` |
| Data | `data/*.csv` | Delta tables in `workspace.gsk_finance` |
| Models | `pickle/*.pkl` | Unity Catalog `opex_xgboost`, `vendor_xgboost` |
| Traces | MLflow, when `GSK_MLFLOW_EXPERIMENT` is set | MLflow |

## Layout

- `app.py`: Streamlit UI
- `agent/`: LangGraph graph, tools, prompt, LLM client and Databricks connection
- `forecasting.py`: feature preparation and XGBoost inference
- `notebooks/`: EDA and model training
- `eval/`: RAGAS evaluation
- `databricks/`: upload tables, register models, deploy the app
- `specs/`: EDA and model findings

## Run locally

Python 3.13, from the folder that contains `gsk/`:

```powershell
python -m pip install -r gsk/requirements.txt
Copy-Item gsk/.env.example gsk/.env   # then set GROQ_API_KEY
python -m streamlit run gsk/app.py
```

## Databricks

Set `DATABRICKS_HOST`, `DATABRICKS_TOKEN` and `GSK_MLFLOW_EXPERIMENT` in `gsk/.env`, then run these in order. The scripts need `databricks/app_env` packages (`uv sync` in that folder).

```powershell
python gsk/databricks/01_upload_delta_tables.py
python gsk/databricks/02_register_models.py
python gsk/databricks/03_deploy_app.py
```

Chats on the hosted app are private to each signed-in user and are lost when the app is redeployed.

To use `LLM_PROVIDER=databricks` or `GSK_DATA_SOURCE=databricks` locally, also use the `app_env` packages.

After a code change, only the last one is needed. `02_register_models.py` creates a new model version each time; set the one to use as `DATABRICKS_MODEL_VERSION` in `app.yaml`.

## Test and evaluate

```powershell
python -m pytest gsk/tests -m "not live"
python gsk/eval/run_ragas.py
python gsk/eval/run_ragas.py --dataset business_questions --name business_questions
```

`golden_dataset` uses IDs such as `CC01`; `business_questions` uses names such as "Nexa". With `LLM_PROVIDER=databricks` and `GSK_DATA_SOURCE=databricks`, the agent, data and judge all run on Databricks.

Groq's free tier allows 100 requests a day per model, enough for about two full runs. If a run stops early, `--resume` runs only the missing cases.

RAGAS results are saved in `eval/experiments/` and logged to MLflow.
