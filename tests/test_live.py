import pytest

from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations


@pytest.mark.live
def test_live_openrouter_forecast_and_followup(settings, service):
    active = Settings.from_env()
    if active.openrouter_api_key is None:
        pytest.skip("GSK OpenRouter credentials are unavailable.")
    active = active.model_copy(update={"checkpoint_db": settings.checkpoint_db, "tracing": False})
    agent = Conversations(active, service=service)
    chat = agent.new_chat()

    first = list(agent.stream(chat.id, "Forecast CC01 six months from 2024-12-01."))
    assert not [event.value for event in first if event.kind == "notice"], first
    forecasts = [event.value["result"]["data"] for event in first if event.kind == "tool"
                 and event.value["result"].get("kind") == "predict"]
    assert forecasts and forecasts[-1]["horizon"] == 6 and forecasts[-1]["model_id"] == "opex_xgboost"
    assert any(event.kind == "text" for event in first)

    followup = list(agent.stream(chat.id, "What if planned headcount is 195? Compare with the previous forecast."))
    assert not [event.value for event in followup if event.kind == "notice"], followup
    scenarios = [event.value["result"]["data"] for event in followup if event.kind == "tool"
                 and event.value["result"].get("kind") == "predict" and event.value["result"]["data"].get("is_scenario")]
    assert scenarios and scenarios[-1]["assumptions"] == {"CC01": {"planned_headcount": 195.0}}
    assert any(event.kind == "text" for event in followup)
