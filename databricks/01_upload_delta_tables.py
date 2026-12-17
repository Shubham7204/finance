"""Upload GSK CSV datasets to a Unity Catalog Volume and materialize Delta tables.

Follows official `databricks-sdk` Python reference docs:
- `WorkspaceClient` authentication from `gsk/.env`
- `w.files.upload_from` to write local CSVs into `/Volumes/<catalog>/<schema>/raw_data/`
- `w.statement_execution.execute_statement` with Databricks SQL `read_files(...)`

Usage:
    python gsk/databricks/01_upload_delta_tables.py
"""

from pathlib import Path
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState
from dotenv import dotenv_values

GSK_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = GSK_ROOT / "data"

CATALOG = "workspace"
SCHEMA = "gsk_finance"
VOLUME = "raw_data"

TABLES = {
    "opex": "opex_timeseries_poc.csv",
    "vendor": "vendor_timeseries_poc.csv",
}


def run_sql(w: WorkspaceClient, warehouse_id: str, statement: str):
    """Execute a SQL statement on a Databricks SQL Warehouse and wait until it succeeds."""
    resp = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id,
        statement=statement,
        wait_timeout="50s",
    )
    stmt_id = resp.statement_id
    while resp.status and resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(2)
        resp = w.statement_execution.get_statement(stmt_id)

    if not resp.status or resp.status.state != StatementState.SUCCEEDED:
        err = resp.status.error.message if resp.status and resp.status.error else "Unknown error"
        raise RuntimeError(f"SQL failed ({resp.status.state if resp.status else 'NONE'}): {err}\nSQL: {statement}")
    return resp


def main():
    env = dotenv_values(GSK_ROOT / ".env")
    w = WorkspaceClient(host=env["DATABRICKS_HOST"], token=env["DATABRICKS_TOKEN"])

    warehouses = list(w.warehouses.list())
    if not warehouses:
        raise RuntimeError("No SQL Warehouse found in this Databricks workspace.")
    warehouse = warehouses[0]
    print(f"Using SQL Warehouse: {warehouse.name} ({warehouse.id})")

    # 1. Create schema and managed Unity Catalog Volume
    print(f"Ensuring schema {CATALOG}.{SCHEMA} and volume {VOLUME}...")
    run_sql(w, warehouse.id, f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
    run_sql(w, warehouse.id, f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

    # 2. Upload CSVs to Unity Catalog Volume and create Delta tables via read_files()
    for table_name, filename in TABLES.items():
        local_path = DATA_DIR / filename
        volume_path = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/{filename}"
        full_table = f"{CATALOG}.{SCHEMA}.{table_name}"

        print(f"Uploading {local_path.name} -> {volume_path}...")
        w.files.upload_from(volume_path, str(local_path), overwrite=True)

        print(f"Creating Delta table {full_table}...")
        run_sql(
            w,
            warehouse.id,
            f"""
            CREATE OR REPLACE TABLE {full_table} AS
            SELECT * FROM read_files(
                '{volume_path}',
                format => 'csv',
                header => true,
                inferSchema => true
            )
            """,
        )

        count_resp = run_sql(w, warehouse.id, f"SELECT COUNT(*) FROM {full_table}")
        row_count = count_resp.result.data_array[0][0]
        print(f"  OK -> {full_table}: {int(row_count):,} rows")

    print("\nAll Delta tables created and verified in Unity Catalog!")


if __name__ == "__main__":
    main()
