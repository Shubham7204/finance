"""LangGraph tools following the official LangChain/LangGraph `@tool` + `args_schema` reference."""

import json
import logging
from typing import Annotated, Literal

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)

DatasetName = Literal["opex", "vendor"]
Horizon = Annotated[int, Field(strict=True, ge=1, le=12)]
EntityIds = Annotated[list[str], Field(min_length=1, max_length=24)] | Literal["all"]
OverrideValue = Annotated[float, Field(allow_inf_nan=False)] | None


# ---------------------------------------------------------------------------
# Explicit Pydantic input schemas (`args_schema`) for LLM function calling
# ---------------------------------------------------------------------------

class InspectModelsInput(BaseModel):
    dataset: DatasetName | None = Field(
        default=None,
        description="Optional dataset to inspect ('opex' or 'vendor'). Omit to inspect both.",
    )
    entity_id: str | None = Field(
        default=None,
        description="Optional entity ID (e.g. 'CC01' or 'V001') to include observed training bounds.",
    )


class QueryDataInput(BaseModel):
    sql: str = Field(
        min_length=6,
        max_length=2000,
        description="Single read-only SQLite SELECT statement over tables `opex` and `vendor` (ISO month dates 'YYYY-MM-DD').",
    )


class PredictInput(BaseModel):
    dataset: DatasetName = Field(description="Which model to run: 'opex' or 'vendor'.")
    entity_ids: EntityIds = Field(
        default="all",
        description="List of entity IDs (e.g. ['CC01'] or ['V001']) or 'all'.",
    )
    origin: str = Field(
        default="latest",
        description="Forecast origin month start ('YYYY-MM-DD') or 'latest'.",
    )
    horizon: Horizon = Field(
        default=1,
        description="Target forecast horizon in months ahead (integer 1 to 12).",
    )
    start_horizon: Horizon | None = Field(
        default=None,
        description="Omit for a single target month; set (e.g. 1) for cumulative spend across start_horizon..horizon.",
    )
    overrides: dict[str, OverrideValue] | None = Field(
        default=None,
        description="Optional scenario overrides mapping feature name to value (e.g. {'planned_headcount': 10}).",
    )
    override_mode: Literal["set", "percent", "delta"] = Field(
        default="set",
        description="How to apply overrides: exact value ('set'), percentage change ('percent'), or additive change ('delta').",
    )


class CalculateInput(BaseModel):
    expression: str = Field(
        min_length=1,
        max_length=500,
        description="Arithmetic expression using numbers, +, -, *, /, //, %, **, and abs/round/min/max/sum.",
    )


# ---------------------------------------------------------------------------
# Response packing & ToolNode error handler
# ---------------------------------------------------------------------------

def _pack_content_and_artifact(result: dict) -> tuple[str, dict]:
    """Return `(llm_preview_json, full_ui_artifact)` for `response_format='content_and_artifact'`."""
    preview = dict(result["data"])
    row_limit = 20 if result["kind"] == "query" else 12

    for key in ("rows", "entities", "monthly"):
        if key in preview and len(preview[key]) > row_limit:
            preview[f"{key}_total"] = len(preview[key])
            preview[key] = preview[key][:row_limit]

    if "assumptions" in preview and len(preview["assumptions"]) > 8:
        preview["assumption_total"] = len(preview["assumptions"])
        preview["assumptions"] = dict(list(preview["assumptions"].items())[:8])

    content = json.dumps(
        {"ok": True, "kind": result["kind"], "data": preview},
        ensure_ascii=False,
        allow_nan=False,
    )
    return content, result


def tool_error(error: Exception) -> str:
    """Format tool failures for `ToolNode(..., handle_tool_errors=tool_error)`."""
    if isinstance(error, ToolInvocationError):
        raw = (
            error.filtered_errors
            if error.filtered_errors is not None
            else error.source.errors(include_input=False)
        )
        fields = [{"field": ".".join(map(str, err["loc"])), "problem": err["msg"]} for err in raw]
        payload = {
            "ok": False,
            "code": "invalid_tool_arguments",
            "error": "Correct the invalid tool arguments.",
            "fields": fields,
            "executed": False,
        }
    elif isinstance(error, ValueError):
        payload = {
            "ok": False,
            "code": "invalid_or_unsupported_input",
            "error": str(error),
            "executed": True,
        }
    else:
        LOGGER.exception("Unexpected tool failure: %s", error)
        payload = {
            "ok": False,
            "code": "tool_error",
            "error": "The tool failed using local data or artifacts.",
            "executed": True,
        }
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# Tool factory (binds the four LangGraph tools to a ForecastService instance)
# ---------------------------------------------------------------------------

def make_tools(service) -> list[BaseTool]:
    """Create the four composable LangGraph tools backed by `ForecastService`."""

    @tool(args_schema=InspectModelsInput, response_format="content_and_artifact")
    def inspect_models(dataset: DatasetName | None = None, entity_id: str | None = None) -> tuple[str, dict]:
        """Inspect OPEX and vendor XGBoost models: SQL columns, native feature importance, editable scenario inputs, and optional training bounds."""
        return _pack_content_and_artifact(service.models(dataset, entity_id))

    @tool(args_schema=QueryDataInput, response_format="content_and_artifact")
    def query_data(sql: str) -> tuple[str, dict]:
        """Run a read-only SQLite SELECT query over `opex` and `vendor` tables for entity lookup, history, vendor capacity/quality/contracts, and reconciliation."""
        return _pack_content_and_artifact(service.query(sql))

    @tool(args_schema=PredictInput, response_format="content_and_artifact")
    def predict(
        dataset: DatasetName,
        entity_ids: EntityIds = "all",
        origin: str = "latest",
        horizon: Horizon = 1,
        start_horizon: Horizon | None = None,
        overrides: dict[str, OverrideValue] | None = None,
        override_mode: Literal["set", "percent", "delta"] = "set",
    ) -> tuple[str, dict]:
        """Run monthly or cumulative XGBoost spend forecasts in GBP, with optional Reference vs. Scenario overrides."""
        return _pack_content_and_artifact(
            service.predict(dataset, entity_ids, origin, horizon, start_horizon, overrides, override_mode)
        )

    @tool(args_schema=CalculateInput, response_format="content_and_artifact")
    def calculate(expression: str) -> tuple[str, dict]:
        """Evaluate an exact arithmetic expression safely without mental math."""
        return _pack_content_and_artifact(service.calculate(expression))

    return [inspect_models, query_data, predict, calculate]
