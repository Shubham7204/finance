from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from gsk.agent.config import ROOT, Settings
from gsk.agent.conversation import Conversations

from conftest import ScriptedModel, call


def test_streamlit_chat_traces_and_thread_switch(monkeypatch, settings, service):
    llm = ScriptedModel(
        call("predict", {"dataset": "opex", "entity_ids": ["CC01"], "origin": "2024-12-01",
                         "start_horizon": 1, "horizon": 3}),
        AIMessage(content="Forecast available."),
        call("predict", {"dataset": "opex", "entity_ids": ["CC01"], "origin": "2024-12-01",
                         "start_horizon": 1, "horizon": 3, "overrides": {"planned_headcount": 195}}),
        AIMessage(content="Scenario compared."),
    )
    agent = Conversations(settings, model=llm, service=service)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr("gsk.agent.conversation.Conversations", lambda _: agent)

    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not app.exception
    chat = app.selectbox[0].value

    app.chat_input[0].set_value("Forecast the next three months for CC01.").run()
    assert not app.exception and app.dataframe
    trace = next(item for item in app.expander if "Tool trace" in item.label)
    assert not trace.proto.expanded and trace.get("dataframe")
    assert any("Forecast available" in item.value for item in app.markdown)

    app.chat_input[0].set_value("What if planned headcount is 195?").run()
    assert not app.exception and any("Scenario compared" in item.value for item in app.markdown)

    app.button[0].click().run()
    assert not app.exception and app.selectbox[0].value != chat and not app.chat_message
    app.selectbox[0].select(chat).run()
    assert not app.exception and len(app.chat_message) == 4


def test_streamlit_can_open_without_provider_key(monkeypatch, settings):
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert not app.exception
    assert any("OPENROUTER_API_KEY" in item.value for item in app.info)
