from datetime import timedelta
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service import apps
from databricks.sdk.service.catalog import PermissionsChange, Privilege
from databricks.sdk.service.workspace import ImportFormat
from dotenv import dotenv_values

GSK_ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "gsk-spend-forecasts"
CATALOG, SCHEMA = "workspace", "gsk_finance"
LLM_ENDPOINT = "databricks-gpt-oss-120b"


def app_files() -> dict[str, Path]:
    files = {
        "app.yaml": GSK_ROOT / "app.yaml",
        "pyproject.toml": GSK_ROOT / "databricks" / "app_env" / "pyproject.toml",
        "uv.lock": GSK_ROOT / "databricks" / "app_env" / "uv.lock",
        "gsk/app.py": GSK_ROOT / "app.py",
        "gsk/forecasting.py": GSK_ROOT / "forecasting.py",
        "gsk/pickle/model_registry.json": GSK_ROOT / "pickle" / "model_registry.json",
    }
    files.update({f"gsk/agent/{path.name}": path for path in sorted((GSK_ROOT / "agent").glob("*.py"))})
    return files


def app_resources(w: WorkspaceClient, experiment_id: str) -> list[apps.AppResource]:
    warehouse = next(iter(w.warehouses.list()))
    return [
        apps.AppResource(name="sql-warehouse", sql_warehouse=apps.AppResourceSqlWarehouse(
            id=warehouse.id, permission=apps.AppResourceSqlWarehouseSqlWarehousePermission.CAN_USE)),
        apps.AppResource(name="llm", serving_endpoint=apps.AppResourceServingEndpoint(
            name=LLM_ENDPOINT, permission=apps.AppResourceServingEndpointServingEndpointPermission.CAN_QUERY)),
        apps.AppResource(name="experiment", experiment=apps.AppResourceExperiment(
            experiment_id=experiment_id, permission=apps.AppResourceExperimentExperimentPermission.CAN_EDIT)),
    ]


def grant_read_access(w: WorkspaceClient, principal: str) -> None:
    schema = f"{CATALOG}.{SCHEMA}"
    grants = [("catalog", CATALOG, Privilege.USE_CATALOG), ("schema", schema, Privilege.USE_SCHEMA)]
    for dataset in ("opex", "vendor"):
        grants.append(("table", f"{schema}.{dataset}", Privilege.SELECT))
        grants.append(("function", f"{schema}.{dataset}_xgboost", Privilege.EXECUTE))
    for kind, name, privilege in grants:
        w.grants.update(kind, name, changes=[PermissionsChange(principal=principal, add=[privilege])])
        print(f"  granted {privilege.value} on {name}")


def main():
    env = dotenv_values(GSK_ROOT / ".env")
    w = WorkspaceClient(host=env["DATABRICKS_HOST"], token=env["DATABRICKS_TOKEN"], auth_type="pat")
    user = w.current_user.me().user_name
    name = env["GSK_MLFLOW_EXPERIMENT"]
    experiment_id = name if name.isdigit() else w.experiments.get_by_name(name).experiment.experiment_id
    resources = app_resources(w, experiment_id)

    try:
        app = w.apps.get(APP_NAME)
        w.apps.update(APP_NAME, apps.App(name=APP_NAME, description=app.description, resources=resources))
        print(f"Using existing app {APP_NAME}")
    except NotFound:
        print(f"Creating app {APP_NAME} (takes a few minutes)...")
        app = w.apps.create_and_wait(
            apps.App(name=APP_NAME, description="GSK OPEX and vendor spend forecasting chat", resources=resources),
            timeout=timedelta(minutes=20),
        )
    grant_read_access(w, app.service_principal_client_id)

    target = f"/Workspace/Users/{user}/{APP_NAME}"
    try:
        w.workspace.delete(target, recursive=True)
    except NotFound:
        pass
    for name, source in app_files().items():
        remote = f"{target}/{name}"
        w.workspace.mkdirs(remote.rsplit("/", 1)[0])
        w.workspace.upload(remote, source.read_bytes(), format=ImportFormat.RAW, overwrite=True)
    print(f"Uploaded {len(app_files())} files to {target}")

    if w.apps.get(APP_NAME).compute_status.state != apps.ComputeState.ACTIVE:
        print("Starting app compute...")
        w.apps.start_and_wait(APP_NAME, timeout=timedelta(minutes=20))
    deployment = w.apps.deploy_and_wait(
        APP_NAME,
        apps.AppDeployment(source_code_path=target, mode=apps.AppDeploymentMode.SNAPSHOT),
        timeout=timedelta(minutes=20),
    )
    print(f"{deployment.status.state.value}: {deployment.status.message}")
    print(f"Open: {w.apps.get(APP_NAME).url}")


if __name__ == "__main__":
    main()
