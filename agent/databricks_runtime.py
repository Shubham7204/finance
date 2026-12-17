import hashlib
import json
import logging
import os
import pickle
from pathlib import Path

import mlflow

from gsk.agent.config import Settings
from gsk.forecasting import load_registry

LOGGER = logging.getLogger(__name__)


def workspace_client(settings: Settings):
    from databricks.sdk import WorkspaceClient

    if settings.databricks_host and settings.databricks_token:
        return WorkspaceClient(
            host=settings.databricks_host,
            token=settings.databricks_token.get_secret_value(),
            auth_type="pat",
        )
    # Inside Databricks Apps the SDK finds the app's own service principal credentials.
    return WorkspaceClient()


def configure_mlflow(settings: Settings) -> None:
    if settings.databricks_host and settings.databricks_token:
        os.environ["DATABRICKS_HOST"] = settings.databricks_host
        os.environ["DATABRICKS_TOKEN"] = settings.databricks_token.get_secret_value()
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")


def set_experiment(settings: Settings) -> None:
    configure_mlflow(settings)
    if settings.mlflow_experiment.isdigit():
        mlflow.set_experiment(experiment_id=settings.mlflow_experiment)
    else:
        mlflow.set_experiment(settings.mlflow_experiment)


def snapshot(settings: Settings) -> Settings:
    from databricks import sql

    config = workspace_client(settings).config
    configure_mlflow(settings)

    target = settings.checkpoint_db.parent / "databricks_snapshot"
    target.mkdir(parents=True, exist_ok=True)
    registry = json.loads(json.dumps(load_registry(settings.artifacts)))

    with (
        sql.connect(
            server_hostname=config.host.removeprefix("https://").rstrip("/"),
            http_path=f"/sql/1.0/warehouses/{settings.databricks_warehouse_id}",
            credentials_provider=lambda: config.authenticate,
        ) as connection,
        connection.cursor() as cursor,
    ):
        for dataset, entry in registry["models"].items():
            table = f"{settings.databricks_schema}.{dataset}"
            cursor.execute(
                f"SELECT * EXCEPT (_rescued_data) FROM {table} "
                f"ORDER BY {entry['date_column']}, {entry['entity_column']}"
            )
            frame = cursor.fetchall_arrow().to_pandas()
            frame.to_csv(target / Path(entry["dataset_path"]).name, index=False)

            model = mlflow.sklearn.load_model(f"models:/{table}_xgboost/{settings.databricks_model_version}")
            payload = pickle.dumps(model)
            (target / entry["path"]).write_bytes(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()

    (target / "model_registry.json").write_text(json.dumps(registry), encoding="utf-8")
    return settings.model_copy(update={"data_dir": target, "artifacts": target})


def enable_tracing(settings: Settings) -> None:
    try:
        set_experiment(settings)
        mlflow.langchain.autolog()
    except Exception:
        LOGGER.warning("MLflow tracing is unavailable; the chat continues without it.", exc_info=True)


def connect(settings: Settings) -> Settings:
    if settings.data_source == "databricks":
        settings = snapshot(settings)
    if settings.mlflow_experiment:
        enable_tracing(settings)
    return settings
