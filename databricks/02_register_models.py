import json
import sys
from pathlib import Path

GSK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GSK_ROOT.parent))

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from gsk.agent.config import Settings
from gsk.agent.databricks_runtime import set_experiment
from gsk.forecasting import (
    load_forecaster,
    load_registry,
    native_importance,
    prepare_origin,
    read_history,
    with_horizon,
)

ORIGIN = "2024-12-01"
METRICS = ("holdout_2025_mae_gbp", "holdout_2025_rmse_gbp", "holdout_2025_r2")


def register_model(dataset: str, entry: dict, schema: str) -> None:
    pipeline, _ = load_forecaster(dataset)
    rows = prepare_origin(read_history(dataset, end=ORIGIN), dataset, ORIGIN)
    input_example = with_horizon(rows.iloc[[0]], 1)[[field["name"] for field in entry["input_schema"]]]
    params = {
        name: json.dumps(value) if isinstance(value, dict) else value
        for name, value in entry["parameters"].items()
    }

    with mlflow.start_run(run_name=f"train_{dataset}_xgboost"):
        mlflow.set_tags({key: entry[key] for key in ("feature_set", "variant", "target_base_feature")})
        mlflow.log_params({**params, "target_transform": entry["target_transform"]})
        mlflow.log_metrics({name: entry["selection_evidence"][name] for name in METRICS})
        mlflow.log_table(pd.DataFrame(native_importance(dataset)), artifact_file="feature_importance.json")
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(input_example, pipeline.predict(input_example)),
            input_example=input_example,
            registered_model_name=f"{schema}.{dataset}_xgboost",
        )
    print(f"Registered {schema}.{dataset}_xgboost version {model_info.registered_model_version}")


if __name__ == "__main__":
    settings = Settings.from_env()
    if not settings.mlflow_experiment:
        raise SystemExit("Set GSK_MLFLOW_EXPERIMENT in gsk/.env.")
    set_experiment(settings)
    for name, model_entry in load_registry()["models"].items():
        register_model(name, model_entry, settings.databricks_schema)
