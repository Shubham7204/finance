from pathlib import Path

from databricks import sql
from databricks.sdk import WorkspaceClient
from dotenv import dotenv_values

GSK_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "workspace.gsk_finance"
VOLUME_PATH = "/Volumes/workspace/gsk_finance/raw_data"
TABLES = {
    "opex": "opex_timeseries_poc.csv",
    "vendor": "vendor_timeseries_poc.csv",
}

env = dotenv_values(GSK_ROOT / ".env")
w = WorkspaceClient(host=env["DATABRICKS_HOST"], token=env["DATABRICKS_TOKEN"])
warehouse = next(iter(w.warehouses.list()))

with (
    sql.connect(
        server_hostname=w.config.host.removeprefix("https://").rstrip("/"),
        http_path=f"/sql/1.0/warehouses/{warehouse.id}",
        access_token=env["DATABRICKS_TOKEN"],
    ) as connection,
    connection.cursor() as cursor,
):
    cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
    cursor.execute(f"CREATE VOLUME IF NOT EXISTS {SCHEMA}.raw_data")

    for table, filename in TABLES.items():
        with open(GSK_ROOT / "data" / filename, "rb") as file:
            w.files.upload(f"{VOLUME_PATH}/{filename}", file, overwrite=True)

        cursor.execute(
            f"CREATE OR REPLACE TABLE {SCHEMA}.{table} AS "
            f"SELECT * FROM read_files('{VOLUME_PATH}/{filename}', format => 'csv', header => true)"
        )
        cursor.execute(f"SELECT COUNT(*) FROM {SCHEMA}.{table}")
        print(f"{SCHEMA}.{table}: {cursor.fetchone()[0]:,} rows")
