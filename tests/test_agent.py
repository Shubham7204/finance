import json
import time

import httpx
import pytest
from conftest import ScriptedModel, call
from langchain_core.messages import AIMessage, ToolMessage

from gsk.agent.conversation import Conversations


def results(events):
    return [event.value["result"] for event in events if event.kind == "tool"]


@pytest.mark.parametrize("dataset,entity", [("opex", "CC01"), ("vendor", "V001")])
def test_react_uses_one_dataset_independently(settings, service, dataset, entity):
    llm = ScriptedModel(
        call("predict", {"dataset": dataset, "entity_ids": [entity], "horizon": 4}),
        AIMessage(content="The forecast is ready."),
    )
    agent = Conversations(settings, model=llm, service=service)
    chat = agent.new_chat()
    events = list(agent.stream(chat.id, "Forecast four months ahead."))
    assert [event.kind for event in events] == ["tool", "text"]
    assert results(events)[0]["data"]["dataset"] == dataset


def test_iterative_feature_priority_and_reopened_followup(settings, service):
    def use_evidence(messages):
        body = json.loads(messages[-1].content)
        assert body["data"]["models"][0]["feature_importance"][0]["feature"] == "planned_payroll_gbp"
        return call("predict", {"dataset": "opex", "entity_ids": ["CC01"], "origin": "2024-12-01", "horizon": 6}, "call-2")

    llm = ScriptedModel(call("inspect_models", {"dataset": "opex"}), use_evidence, AIMessage(content="OPEX forecast available."))
    agent = Conversations(settings, model=llm, service=service)
    chat = agent.new_chat()
    other = agent.new_chat()

    first = list(agent.stream(chat.id, "Review drivers and forecast CC01."))
    assert [item["kind"] for item in results(first)] == ["models", "predict"]

    followup = ScriptedModel(
        call("predict", {"dataset": "opex", "entity_ids": ["CC01"], "origin": "2024-12-01", "horizon": 6,
                         "overrides": {"planned_headcount": 195}}),
        AIMessage(content="Scenario compared."),
    )
    reopened = Conversations(settings, model=followup, service=service)
    assert reopened.restore(other.id) == {"messages": []}
    events = list(reopened.stream(chat.id, "What if planned headcount is 195?"))
    scenario = results(events)[0]["data"]
    assert scenario["horizon"] == 6 and scenario["assumptions"] == {"CC01": {"planned_headcount": 195.0}}

    saved = Conversations(settings, service=service).restore(chat.id)
    assert sum(isinstance(m, ToolMessage) for m in saved["messages"]) == 3
    assert reopened.restore(other.id)["messages"] == []


def test_agent_can_use_both_models_in_one_turn(settings, service):
    request = call("predict", {"dataset": "opex", "entity_ids": ["CC01"]}, "opex")
    request.tool_calls.extend(call("predict", {"dataset": "vendor", "entity_ids": ["V001"]}, "vendor").tool_calls)
    llm = ScriptedModel(request, AIMessage(content="Both forecasts are available."))
    agent = Conversations(settings, model=llm, service=service)
    events = list(agent.stream(agent.new_chat().id, "Compare the two spend forecasts."))
    assert {tool["data"]["model_id"] for tool in results(events)} == {"opex_xgboost", "vendor_xgboost"}


def test_agent_reconciles_vendor_impact_on_opex_with_sql_predict_and_calculate(settings, service):
    origin = "2024-12-01"
    reconcile_sql = (
        "SELECT o.cost_center_id, MAX(ABS(v.s - o.vendor_expense_gbp)) AS max_gap "
        "FROM opex o JOIN (SELECT cost_center_id, month, SUM(actual_vendor_spend_gbp) AS s "
        "FROM vendor GROUP BY cost_center_id, month) v USING (cost_center_id, month) "
        "WHERE o.cost_center_id = 'CC01' AND o.month <= '2024-12-01' GROUP BY o.cost_center_id"
    )

    def run_forecasts(messages):
        row = json.loads(messages[-1].content)["data"]["rows"][0]
        assert row["cost_center_id"] == "CC01" and row["max_gap"] < 0.01
        batch = call("predict", {"dataset": "opex", "entity_ids": ["CC01"], "origin": origin,
                                 "start_horizon": 1, "horizon": 2}, "opex-ref")
        batch.tool_calls.extend(
            call("predict", {"dataset": "vendor", "entity_ids": ["V001"], "origin": origin,
                             "start_horizon": 1, "horizon": 2, "overrides": {"planned_service_units": 2600}}, "v-scen").tool_calls
        )
        return batch

    def combine(messages):
        opex_data, vendor_data = [json.loads(m.content)["data"] for m in messages[-2:]]
        ref_opex = opex_data["period_totals"]["predicted_gbp"]
        delta = vendor_data["period_totals"]["delta_gbp"]
        return call("calculate", {"expression": f"{ref_opex} + ({delta}) + 300"}, "calc")

    def summarize(messages):
        value = json.loads(messages[-1].content)["data"]["value"]
        return AIMessage(content=f"Adjusted two-month IT OPEX is £{value:,.2f}.")

    llm = ScriptedModel(call("query_data", {"sql": reconcile_sql}), run_forecasts, combine, summarize)
    agent = Conversations(settings, model=llm, service=service)
    events = list(agent.stream(agent.new_chat().id, "What is two-month IT OPEX if V001 uses 2,600 units plus a £300 fee?"))
    sql_res, opex_res, vendor_res, calc_res = results(events)
    assert sql_res["kind"] == "query"
    expected = opex_res["data"]["period_totals"]["predicted_gbp"] + vendor_res["data"]["period_totals"]["delta_gbp"] + 300
    assert calc_res["data"]["value"] == pytest.approx(expected)
    assert events[-1].value.startswith("Adjusted two-month IT OPEX is £")


def test_agent_checks_vendor_capacity_with_sql_and_calculate(settings, service):
    cap_sql = (
        "SELECT vendor_id, planned_service_units, max_monthly_capacity_units "
        "FROM vendor WHERE vendor_id IN ('V001','V002') AND month = '2025-11-01' ORDER BY vendor_id"
    )

    def calc_gap(messages):
        v1, v2 = json.loads(messages[-1].content)["data"]["rows"]
        return call("calculate", {
            "expression": f"{v1['planned_service_units']} - ({v2['max_monthly_capacity_units']} - {v2['planned_service_units']})"
        }, "gap")

    def summarize(messages):
        val = json.loads(messages[-1].content)["data"]["value"]
        return AIMessage(content=f"The replacement is short by {val:,.0f} units.")

    llm = ScriptedModel(call("query_data", {"sql": cap_sql}), calc_gap, summarize)
    agent = Conversations(settings, model=llm, service=service)
    events = list(agent.stream(agent.new_chat().id, "Can V002 take V001's workload?"))
    assert [item["kind"] for item in results(events)] == ["query", "calculation"]
    assert events[-1].value == "The replacement is short by 1,474 units."


def test_malformed_arguments_and_structured_tool_errors(settings, service):
    llm = ScriptedModel(call("predict", {"dataset": "opex", "entity_ids": '["CC01"]'}),
                        AIMessage(content="Entity IDs must be a list or 'all'."))
    agent = Conversations(settings, model=llm, service=service)
    data = results(list(agent.stream(agent.new_chat().id, "Forecast CC01.")))[0]
    assert data["code"] == "invalid_tool_arguments" and data["executed"] is False

    for name, args in (
        ("predict", {"dataset": "opex", "horizon": 13}),
        ("predict", {"dataset": "opex", "overrides": {"monthly_opex_budget_gbp": 1_000_000}}),
        ("calculate", {"expression": "1 / 0"}),
        ("query_data", {"sql": "DELETE FROM opex"}),
    ):
        err_llm = ScriptedModel(call(name, args), AIMessage(content="Could not run."))
        err_agent = Conversations(settings, model=err_llm, service=service)
        events = list(err_agent.stream(err_agent.new_chat().id, "Try this."))
        assert results(events)[0]["ok"] is False and results(events)[0]["error"]


def test_reserved_final_step_and_refused_batch(settings, service):
    def summary(messages):
        assert "Completed tool responses" in messages[-1].content
        assert '"tool": "predict"' in messages[-1].content
        assert '"executed": false' in messages[-1].content
        return AIMessage(content="One forecast finished before the tool budget was reached.")

    request = call("predict", {"dataset": "vendor"}, "excess-1")
    request.tool_calls.extend(call("predict", {"dataset": "opex"}, "excess-2").tool_calls)
    configured = settings.model_copy(update={"max_tool_calls": 2, "max_model_steps": 3})
    model = ScriptedModel(call("predict", {"dataset": "opex", "entity_ids": ["CC01"]}), request, summary)
    agent = Conversations(configured, service=service, model=model)
    events = list(agent.stream(agent.new_chat().id, "Run independent forecasts."))
    tools = results(events)
    assert tools[0]["ok"] and all(item.get("executed") is False for item in tools[1:])
    assert len(tools) == 3 and events[-1].kind == "text"


def test_provider_error_is_reported_and_turn_deadline_stops_late_tools(settings, service):
    def timeout(_messages):
        raise httpx.ConnectTimeout("unreachable provider")

    llm = ScriptedModel(timeout)
    agent = Conversations(settings, model=llm, service=service)
    events = list(agent.stream(agent.new_chat().id, "Can you forecast this?"))
    assert len(llm.inputs) == 1 and any(event.kind == "notice" for event in events)

    def slow(_messages):
        time.sleep(0.06)
        return call("predict", {"dataset": "opex"})

    slow_agent = Conversations(settings.model_copy(update={"turn_timeout": 0.02}), model=ScriptedModel(slow), service=service)
    slow_events = list(slow_agent.stream(slow_agent.new_chat().id, "Forecast OPEX."))
    assert not results(slow_events) and any(event.kind == "limit" for event in slow_events)


def test_each_owner_sees_only_their_chats(settings, service):
    agent = Conversations(settings, service=service)
    mine, yours = agent.new_chat("a@example.com"), agent.new_chat("b@example.com")
    assert [chat.id for chat in agent.chats("a@example.com")] == [mine.id]
    assert [chat.id for chat in agent.chats("b@example.com")] == [yours.id]
    assert agent.chats() == []
