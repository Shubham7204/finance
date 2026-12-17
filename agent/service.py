"""Clean, production-ready backend service powering the four LangGraph tools."""

import ast
from contextlib import closing
from functools import cached_property
import json
import math
import operator
import sqlite3
from threading import Lock
import time

import pandas as pd

from gsk.agent.config import Settings
from gsk.forecasting import (
    DATE, check_horizon, load_registry, month_start, native_importance,
    prepare_origin, read_history, score_origin_rows,
)

LIMITATIONS = (
    "Proof-of-concept data with prior-month snapshots for mutable inputs.",
    "Scenario outputs are conditional model estimates; contract terms, SLAs, and general vendor rankings are unverified.",
)

SQL_TIMEOUT_SECONDS = 2.0
_READ_ONLY_SQL = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": math.fsum}


# ---------------------------------------------------------------------------
# 1. Safe AST math evaluator (powers the `calculate` tool)
# ---------------------------------------------------------------------------

def _is_real(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _eval_binary(op: ast.operator, left, right):
    if isinstance(op, ast.Pow):
        if abs(right) > 100:
            raise ValueError("Exponent magnitude must be at most 100.")
        left, right = float(left), float(right)
    try:
        result = _BINARY_OPS[type(op)](left, right)
    except ZeroDivisionError:
        raise ValueError("Division by zero.") from None
    except OverflowError:
        raise ValueError("Calculation overflowed finite float limits.") from None
    if not _is_real(result):
        raise ValueError("Calculation produced a non-real number.")
    return result


def _eval_call(name: str, arg_nodes: list[ast.expr]):
    args = [
        [_eval_node(elt) for elt in node.elts] if isinstance(node, (ast.List, ast.Tuple)) else _eval_node(node)
        for node in arg_nodes
    ]
    try:
        return float(_SAFE_FUNCS[name](*args))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid arguments to {name}: {exc}") from None


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Constant) and _is_real(node.value):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _eval_binary(node.op, _eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS and not node.keywords:
        return _eval_call(node.func.id, node.args)
    raise ValueError("Unsupported math expression. Use numbers, +, -, *, /, //, %, **, and abs/round/min/max/sum.")


def evaluate_math(expression: str) -> float:
    """Safely evaluate a bounded arithmetic expression and return a finite float."""
    text = expression.strip()
    if not text or len(text) > 500:
        raise ValueError("Supply a math expression between 1 and 500 characters.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression: {exc.msg}.") from None
    value = float(_eval_node(tree.body))
    if not math.isfinite(value):
        raise ValueError("Calculation result is not finite.")
    return value


# ---------------------------------------------------------------------------
# 2. Formatting & SQLite helpers
# ---------------------------------------------------------------------------

def _iso(value) -> str:
    return pd.Timestamp(value).date().isoformat()


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=12))


def _sanitize_sql_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError("Binary SQL results are not supported.")
    return value


def _resolve_horizons(horizon: int, start_horizon: int | None) -> tuple[str, int, range]:
    check_horizon(horizon)
    if start_horizon is None:
        return "monthly", horizon, range(horizon, horizon + 1)
    check_horizon(start_horizon)
    if start_horizon > horizon:
        raise ValueError("start_horizon must be at or before horizon.")
    return "cumulative", start_horizon, range(start_horizon, horizon + 1)


def _aggregate_forecast(frame: pd.DataFrame, entity_col: str, value_cols: list[str], is_scenario: bool) -> dict:
    monthly = frame.groupby("target_month", as_index=False)[value_cols].agg(math.fsum)
    entities = frame.groupby(entity_col, as_index=False)[value_cols].agg(math.fsum)
    totals = {col: math.fsum(monthly[col]) for col in value_cols}
    if is_scenario and totals.get("reference_gbp"):
        totals["delta_pct"] = totals["delta_gbp"] / totals["reference_gbp"] * 100.0
    return {
        "rows": _records(frame),
        "monthly": _records(monthly),
        "entities": _records(entities),
        "period_totals": totals,
    }


# ---------------------------------------------------------------------------
# 3. Main service class backing the four tools
# ---------------------------------------------------------------------------

class ForecastService:
    """Provides read-only SQL, model metadata, XGBoost forecasting, and safe arithmetic."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._sql_lock = Lock()
        self._history_cache: dict[str, pd.DataFrame] = {}

    @cached_property
    def registry(self) -> dict:
        return load_registry(self.settings.artifacts)

    def history(self, dataset: str) -> pd.DataFrame:
        if dataset not in self._history_cache:
            self._history_cache[dataset] = read_history(
                dataset, data_dir=self.settings.data_dir, artifact_dir=self.settings.artifacts
            )
        return self._history_cache[dataset]

    @cached_property
    def _sql_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        for dataset in self.registry["models"]:
            frame = self.history(dataset).copy()
            frame[DATE] = frame[DATE].dt.strftime("%Y-%m-%d")
            frame.to_sql(dataset, conn, index=False, if_exists="replace")
        conn.set_authorizer(
            lambda action, *_args: sqlite3.SQLITE_OK if action in _READ_ONLY_SQL else sqlite3.SQLITE_DENY
        )
        return conn

    # --- Tool 1: query_data ---
    def query(self, sql: str, max_rows: int = 500) -> dict:
        cleaned = sql.strip().rstrip(";").strip()
        if not cleaned or ";" in cleaned:
            raise ValueError("Supply a single read-only SQL SELECT statement.")

        with self._sql_lock:
            deadline = time.monotonic() + SQL_TIMEOUT_SECONDS
            self._sql_conn.set_progress_handler(lambda: 1 if time.monotonic() >= deadline else 0, 1000)
            try:
                with closing(self._sql_conn.execute(cleaned)) as cursor:
                    columns = [desc[0] for desc in (cursor.description or ())]
                    fetched = cursor.fetchmany(max_rows + 1)
            except sqlite3.OperationalError as exc:
                if "interrupted" in str(exc).lower():
                    raise ValueError(f"SQL query exceeded the {SQL_TIMEOUT_SECONDS:g}s execution limit.") from None
                raise ValueError(f"SQL query failed: {exc}") from None
            except sqlite3.Error as exc:
                raise ValueError(f"SQL query failed: {exc}") from None
            finally:
                self._sql_conn.set_progress_handler(None, 0)

        rows = [{col: _sanitize_sql_value(val) for col, val in zip(columns, row)} for row in fetched[:max_rows]]
        return {
            "ok": True,
            "kind": "query",
            "data": {
                "sql": cleaned,
                "columns": columns,
                "row_count": len(rows),
                "truncated": len(fetched) > max_rows,
                "rows": rows,
            },
        }

    # --- Tool 2: inspect_models ---
    def models(self, dataset: str | None = None, entity_id: str | None = None) -> dict:
        available = self.registry["models"]
        names = (dataset,) if dataset else tuple(available)
        entries = []
        for name in names:
            if name not in available:
                raise ValueError(f"Unknown dataset {name!r}. Choose from {sorted(available)}.")
            entries.append(self._describe_model(name, available[name], entity_id))
        return {"ok": True, "kind": "models", "data": {"models": entries, "limitations": list(LIMITATIONS)}}

    def _describe_model(self, name: str, entry: dict, entity_id: str | None) -> dict:
        hist = self.history(name)
        info = {
            "dataset": name,
            "sql_table": name,
            "model_id": entry["model_id"],
            "estimator": entry["estimator"],
            "entity_column": entry["entity_column"],
            "target_column": entry["target_column"],
            "date_column": entry["date_column"],
            "supported_horizons": list(entry["supported_horizons"]),
            "latest_origin": _iso(hist[DATE].max()),
            "table_columns": list(hist.columns),
            "scenario_inputs": dict(entry["scenario_inputs"]),
            "feature_importance": native_importance(name, self.settings.artifacts),
        }
        if "vendor_comparison" in entry:
            info["vendor_comparison"] = {
                "ranking_support": entry["vendor_comparison"]["ranking_support"],
                "contract_eligibility_verified": entry["vendor_comparison"]["contract_eligibility_verified"],
            }
        if entity_id:
            info["scenario_training_ranges"] = dict(entry.get("scenario_training_ranges", {}).get(entity_id, {}))
        return info

    # --- Tool 3: predict ---
    def predict(
        self,
        dataset: str,
        entity_ids: list[str] | str = "all",
        origin: str = "latest",
        horizon: int = 1,
        start_horizon: int | None = None,
        overrides: dict[str, float | None] | None = None,
        override_mode: str = "set",
    ) -> dict:
        available = self.registry["models"]
        if dataset not in available:
            raise ValueError(f"Unknown dataset {dataset!r}. Choose from {sorted(available)}.")

        mode, start, horizons = _resolve_horizons(horizon, start_horizon)
        hist = self.history(dataset)
        resolved_origin = (
            hist[DATE].max()
            if isinstance(origin, str) and origin.strip().casefold() == "latest"
            else month_start(origin)
        )
        entity_col = available[dataset]["entity_column"]

        origin_rows = prepare_origin(hist, dataset, resolved_origin, entity_ids, self.settings.artifacts)
        baseline = score_origin_rows(origin_rows, dataset, horizons, artifact_dir=self.settings.artifacts)

        if overrides:
            altered = score_origin_rows(
                origin_rows, dataset, horizons,
                overrides=overrides, override_mode=override_mode, artifact_dir=self.settings.artifacts,
            )
            frame = baseline.rename(columns={"predicted_gbp": "reference_gbp"})
            frame["scenario_gbp"] = altered["predicted_gbp"].to_numpy()
            frame["delta_gbp"] = frame["scenario_gbp"] - frame["reference_gbp"]
            value_cols = ["reference_gbp", "scenario_gbp", "delta_gbp"]
            assumptions, warnings = altered.attrs["assumptions"], altered.attrs["warnings"]
        else:
            frame, value_cols = baseline, ["predicted_gbp"]
            assumptions, warnings = {}, []

        summary = _aggregate_forecast(frame, entity_col, value_cols, is_scenario=bool(overrides))
        data = {
            "dataset": dataset,
            "model_id": baseline["model_id"].iat[0],
            "origin": _iso(resolved_origin),
            "start_horizon": start,
            "horizon": horizon,
            "mode": mode,
            "units": "GBP",
            "entity_column": entity_col,
            "target_start": _iso(baseline["target_month"].min()),
            "target_end": _iso(baseline["target_month"].max()),
            "is_scenario": bool(overrides),
            "assumptions": assumptions,
            "warnings": warnings,
            "limitations": list(LIMITATIONS),
            **summary,
        }
        return {"ok": True, "kind": "predict", "data": data}

    # --- Tool 4: calculate ---
    def calculate(self, expression: str) -> dict:
        return {"ok": True, "kind": "calculation", "data": {"expression": expression.strip(), "value": evaluate_math(expression)}}
