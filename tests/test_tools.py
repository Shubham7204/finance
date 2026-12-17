import json
from math import fsum

import pytest
from conftest import call
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from gsk.agent.state import AgentState
from gsk.agent.tools import make_tools
from gsk.forecasting import HORIZONS, predict_from_history

ORIGIN = "2024-12-01"


@pytest.mark.parametrize("dataset,entity", [("opex", "CC01"), ("vendor", "V001")])
def test_predict_tool_matches_direct_all_horizons_and_cumulative(service, dataset, entity):
    node = (
        StateGraph(AgentState)
        .add_node("tools", ToolNode(make_tools(service)))
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
    )
    values = []
    for horizon in HORIZONS:
        args = {"dataset": dataset, "entity_ids": [entity], "origin": ORIGIN, "horizon": horizon}
        reply = node.invoke({"messages": [call("predict", args)]})["messages"][-1]
        data = reply.artifact["data"]
        direct = predict_from_history(None, dataset, ORIGIN, horizon, entity_ids=entity)
        assert data["rows"][0]["predicted_gbp"] == pytest.approx(direct["predicted_gbp"].iat[0], abs=0.001)
        assert data["mode"] == "monthly" and data["target_start"] == data["target_end"]
        values.append(data["period_totals"]["predicted_gbp"])

    cumulative = service.predict(dataset, [entity], ORIGIN, horizon=12, start_horizon=3)["data"]
    assert cumulative["mode"] == "cumulative" and len(cumulative["monthly"]) == 10
    assert cumulative["period_totals"]["predicted_gbp"] == pytest.approx(fsum(values[2:]), abs=0.001)

    with pytest.raises(ValueError, match="integer from 1 to 12"):
        service.predict(dataset, [entity], ORIGIN, horizon=13)


def test_inspect_models_extracts_native_importance_and_metadata(service):
    opex = service.models("opex", "CC01")["data"]["models"][0]
    assert opex["feature_importance"][0]["feature"] == "planned_payroll_gbp"
    assert opex["feature_importance"][0]["split_count"] > 0
    assert "planned_headcount" in opex["scenario_training_ranges"]
    assert "actual_opex_gbp" in opex["table_columns"]

    vendor = service.models("vendor", "V001")["data"]["models"][0]
    assert vendor["feature_importance"][0]["feature"] == "planned_units_ratio_to_12m"
    assert vendor["scenario_inputs"]["fx_to_gbp"]["support"] == "directional_screen_passed"
    assert vendor["scenario_inputs"]["supplier_inflation_pct"]["support"] == "limited"
    assert vendor["vendor_comparison"]["ranking_support"] == "insufficient_evidence"


def test_predict_scenarios_support_set_percent_delta_and_warnings(service):
    prior = service.query("SELECT planned_headcount FROM opex WHERE cost_center_id='CC01' AND month='2024-11-01'")["data"]["rows"][0]
    expected_hc = round(prior["planned_headcount"] * 0.98)

    pct = service.predict("opex", ["CC01"], ORIGIN, horizon=3, start_horizon=1,
                          overrides={"planned_headcount": -2}, override_mode="percent")["data"]
    assert pct["is_scenario"] and pct["assumptions"]["CC01"]["planned_headcount"] == expected_hc
    assert len(pct["rows"]) == 3
    ref = service.predict("opex", ["CC01"], ORIGIN, horizon=3, start_horizon=1)["data"]["period_totals"]["predicted_gbp"]
    assert pct["period_totals"]["reference_gbp"] == pytest.approx(ref, abs=0.001)
    assert pct["period_totals"]["delta_gbp"] == pytest.approx(pct["period_totals"]["scenario_gbp"] - ref, abs=0.001)

    ood = service.predict("opex", ["CC01"], ORIGIN, horizon=1, overrides={"planned_headcount": 1000})["data"]
    assert any("outside training range" in w for w in ood["warnings"])

    infl = service.predict("opex", ["CC01"], ORIGIN, horizon=1,
                           overrides={"inflation_rate_pct": 1.0}, override_mode="delta")["data"]
    assert any("limited" in w for w in infl["warnings"])

    extrap = service.predict(
        "vendor", ["V001"], "latest", horizon=3, start_horizon=1,
        overrides={"planned_service_units": 15}, override_mode="percent",
    )["data"]
    assert extrap["period_totals"]["delta_pct"] > 10.0

    with pytest.raises(ValueError, match="not an editable scenario input"):
        service.predict("opex", ["CC01"], ORIGIN, horizon=1, overrides={"monthly_opex_budget_gbp": 1_000_000})

    with pytest.raises(ValueError, match="Invalid override_mode"):
        service.predict("opex", ["CC01"], ORIGIN, horizon=1, overrides={"planned_headcount": 10}, override_mode="bogus")
    with pytest.raises(ValueError, match="violates allowed bounds"):
        service.predict("opex", ["CC01"], ORIGIN, horizon=1, overrides={"avg_salary_gbp": 1e308}, override_mode="percent")
    with pytest.raises(ValueError, match="must fall within the supplied history"):
        service.predict("opex", ["CC01"], "2010-01-01", horizon=1)


def test_query_data_supports_analytics_reconciliation_and_blocks_writes(service):
    top_it = service.query(
        "SELECT vendor_id, vendor_name, ROUND(SUM(actual_vendor_spend_gbp), 2) AS total_gbp "
        "FROM vendor WHERE cost_center_id = 'CC01' AND month BETWEEN '2025-01-01' AND '2025-12-01' "
        "GROUP BY vendor_id, vendor_name ORDER BY total_gbp DESC"
    )["data"]
    assert [r["vendor_id"] for r in top_it["rows"]] == ["V001", "V002", "V003"]
    assert top_it["rows"][0]["total_gbp"] == pytest.approx(3_191_770.79, abs=0.01)

    reconcile = service.query(
        "SELECT COUNT(*) AS months, MAX(ABS(v.vendor_sum - o.vendor_expense_gbp)) AS max_gap "
        "FROM opex o JOIN ("
        "  SELECT cost_center_id, month, SUM(actual_vendor_spend_gbp) AS vendor_sum "
        "  FROM vendor GROUP BY cost_center_id, month"
        ") v ON o.cost_center_id = v.cost_center_id AND o.month = v.month "
        "WHERE o.month <= '2024-12-01'"
    )["data"]["rows"][0]
    assert reconcile["months"] == 480 and reconcile["max_gap"] < 0.01

    for forbidden in (
        "DELETE FROM opex",
        "DROP TABLE vendor",
        "INSERT INTO opex (cost_center_id) VALUES ('X')",
        "PRAGMA table_info(opex)",
        "SELECT 1; DROP TABLE opex",
        "SELECT zeroblob(10)",
    ):
        with pytest.raises(ValueError):
            service.query(forbidden)


def test_calculate_safe_arithmetic(service):
    assert service.calculate("sum([1320691.72, -4500.5, 300])")["data"]["value"] == pytest.approx(1316491.22)
    assert service.calculate("round((195 - 200) / 200 * 100, 2)")["data"]["value"] == -2.5

    for invalid in (
        "1 / 0",
        "__import__('os').system('echo hi')",
        "9 ** 999",
        "[1] * 1000000",
        "1e200 ** 2",
        "(-1) ** 0.5",
    ):
        with pytest.raises(ValueError):
            service.calculate(invalid)


def test_predict_preview_reports_every_entity_without_duplicates(service):
    predict = next(item for item in make_tools(service) if item.name == "predict")
    message = predict.invoke(call("predict", {"dataset": "vendor"}).tool_calls[0])
    preview = json.loads(message.content)["data"]
    assert preview["entity_count"] == 24 and preview["rows_total"] == 24 and len(preview["rows"]) == 12
    assert "entities" not in preview and "monthly" not in preview
    assert len(message.artifact["data"]["entities"]) == 24


def test_single_month_preview_says_it_is_not_a_total(service):
    predict = next(item for item in make_tools(service) if item.name == "predict")

    def preview(**args):
        message = predict.invoke(call("predict", {"dataset": "opex", "entity_ids": ["CC01"], **args}).tool_calls[0])
        return json.loads(message.content)["data"]

    assert "not a 6-month total" in preview(horizon=6)["period_note"]
    assert "period_note" not in preview(horizon=6, start_horizon=1)
    assert "period_note" not in preview(horizon=1)
