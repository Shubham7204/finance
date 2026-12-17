"""Log both upgraded XGBoost models (to Unity Catalog) and live RAGAS scores to Databricks MLflow.

Follows official Databricks MLflow 3.x docs:
- `mlflow.set_tracking_uri("databricks")`
- `mlflow.set_registry_uri("databricks-uc")`
- `mlflow.models.infer_signature` + `mlflow.sklearn.log_model(..., name="model", registered_model_name=...)`

Usage:
    python gsk/databricks/02_log_models_mlflow.py
"""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
GSK_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from databricks.sdk import WorkspaceClient
from dotenv import dotenv_values
import mlflow
from mlflow.models import infer_signature
import pandas as pd

from gsk.forecasting import (
    _with_horizon,
    load_forecaster,
    load_registry,
    native_importance,
    prepare_origin,
    read_history,
)

CATALOG = "workspace"
SCHEMA = "gsk_finance"
RAGAS_CSV = GSK_ROOT / "eval" / "last_results.csv"


def configure_databricks_env() -> str:
    env = dotenv_values(GSK_ROOT / ".env")
    os.environ["DATABRICKS_HOST"] = env["DATABRICKS_HOST"]
    os.environ["DATABRICKS_TOKEN"] = env["DATABRICKS_TOKEN"]
    w = WorkspaceClient(host=env["DATABRICKS_HOST"], token=env["DATABRICKS_TOKEN"])
    user_name = w.current_user.me().user_name
    # Ensure the workspace home folder exists on brand-new Free Edition workspaces.
    try:
        w.workspace.mkdirs(f"/Users/{user_name}")
        return f"/Users/{user_name}/gsk_spend_forecasting"
    except Exception:
        w.workspace.mkdirs("/Shared")
        return "/Shared/gsk_spend_forecasting"


def log_xgboost_models(experiment_name: str):
    registry = load_registry()

    for dataset, entry in registry["models"].items():
        pipe, _ = load_forecaster(dataset)
        columns = [f["name"] for f in entry["input_schema"]]

        # Build a real 1-row input_example and infer the exact MLflow model signature
        hist = read_history(dataset, end="2024-12-01")
        origin_rows = prepare_origin(hist, dataset, "2024-12-01")
        sample_inputs = _with_horizon(origin_rows.iloc[[0]], 1)[columns]
        sample_output = pipe.predict(sample_inputs)
        signature = infer_signature(sample_inputs, sample_output)

        registered_name = f"{CATALOG}.{SCHEMA}.{dataset}_xgboost"
        print(f"Logging and registering {registered_name}...")

        with mlflow.start_run(run_name=f"train_{dataset}_xgboost") as run:
            mlflow.set_tags({
                "dataset": dataset,
                "target_transform": entry.get("target_transform", "identity"),
                "target_base_feature": str(entry.get("target_base_feature", "")),
                "feature_set": entry.get("feature_set", ""),
                "variant": entry.get("variant", ""),
                "framework": "xgboost+sklearn",
            })

            # Log hyperparameters (stringify dict monotone_constraints for MLflow params)
            params = {
                k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                for k, v in entry.get("parameters", {}).items()
            }
            params["target_transform"] = entry.get("target_transform", "identity")
            mlflow.log_params(params)

            # Log verified 2025 holdout metrics
            evidence = entry.get("selection_evidence", {})
            for metric_key in ("holdout_2025_mae_gbp", "holdout_2025_rmse_gbp", "holdout_2025_r2"):
                if metric_key in evidence:
                    mlflow.log_metric(metric_key, float(evidence[metric_key]))

            # Log native XGBoost feature importance as a CSV artifact
            with TemporaryDirectory() as tmp:
                imp_path = Path(tmp) / f"{dataset}_feature_importance.csv"
                pd.DataFrame(native_importance(dataset)).to_csv(imp_path, index=False)
                mlflow.log_artifact(str(imp_path), artifact_path="importance")

            # Log and register the scikit-learn + XGBoost pipeline in Unity Catalog
            mlflow.sklearn.log_model(
                sk_model=pipe,
                name="model",
                signature=signature,
                input_example=sample_inputs,
                registered_model_name=registered_name,
            )
            print(f"  OK -> run_id={run.info.run_id} | registered={registered_name}")


def log_ragas_results():
    if not RAGAS_CSV.is_file():
        print(f"Skipping RAGAS logging: {RAGAS_CSV} not found.")
        return

    df = pd.read_csv(RAGAS_CSV)
    print(f"Logging RAGAS evaluation results ({len(df)} cases) to MLflow...")
    with mlflow.start_run(run_name="ragas_agent_eval_12_cases") as run:
        mlflow.set_tags({"eval_framework": "ragas", "eval_mode": "live", "cases": str(len(df))})
        for col in ("tool_call_accuracy", "tool_call_f1", "gbp_labeled", "warning_disclosed", "agent_goal_accuracy"):
            if col in df.columns and df[col].notna().any():
                mlflow.log_metric(f"ragas_{col}", float(df[col].mean()))
        mlflow.log_artifact(str(RAGAS_CSV), artifact_path="ragas")
        print(f"  OK -> run_id={run.info.run_id} | logged {len(df)} RAGAS rows")


def main():
    experiment_name = configure_databricks_env()

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment_name)
    print(f"MLflow experiment: {experiment_name}")

    log_xgboost_models(experiment_name)
    log_ragas_results()
    print("\nAll models and RAGAS metrics logged to Databricks MLflow & Unity Catalog!")


if __name__ == "__main__":
    main()
