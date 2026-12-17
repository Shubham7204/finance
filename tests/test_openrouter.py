import json

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations


def test_openrouter_settings_resolve_env_file(monkeypatch, settings):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "CHECKPOINT_DB_PATH", "AGENT_TRACING"):
        monkeypatch.delenv(name, raising=False)
    env = settings.checkpoint_db.with_name(".env")
    env.write_text("OPENROUTER_API_KEY=test-key\nOPENROUTER_MODEL=example/tool-model\nCHECKPOINT_DB_PATH=storage/custom.sqlite\n",
                   encoding="utf-8")
    configured = Settings.from_env(env)
    assert configured.openrouter_model == "example/tool-model"
    assert configured.openrouter_api_key == SecretStr("test-key")
    assert configured.checkpoint_db.parts[-3:] == ("gsk", "storage", "custom.sqlite")
    assert not configured.tracing and "test-key" not in repr(configured)


@pytest.mark.parametrize("finalize", [False, True])
def test_mock_openrouter_stream_tool_and_answer(monkeypatch, settings, service, finalize):
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.host == "openrouter.ai"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert payload["model"] == "example/tool-model"
        assert payload["provider"] == {"require_parameters": True, "max_price": {"prompt": 0, "completion": 0}}
        assert payload["reasoning"] == {"enabled": True} and payload["max_tokens"] == 4096
        if len(requests) == 1:
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in payload["tools"]}
            assert set(schemas) == {"inspect_models", "query_data", "predict", "calculate"}
            arguments = json.dumps({"dataset": "vendor", "entity_ids": ["V001"], "origin": "2024-12-01", "horizon": 5})
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "predict-1", "type": "function",
                                                          "function": {"name": "predict", "arguments": arguments}}]}
            reason = "tool_calls"
        else:
            last = payload["messages"][-1]
            if finalize:
                assert not payload.get("tools") and '"tool": "predict"' in last["content"]
            else:
                assert last["role"] == "tool" and last["tool_call_id"] == "predict-1"
                data = json.loads(last["content"])["data"]
                assert data["horizon"] == 5 and data["model_id"] == "vendor_xgboost"
            assert "artifact" not in last
            delta, reason = {"role": "assistant", "content": "Forecast ready."}, "stop"
        chunk = {"object": "chat.completion.chunk", "id": "mock", "model": "example/tool-model",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    configured = settings.model_copy(update={
        "openrouter_model": "example/tool-model",
        "openrouter_api_key": SecretStr("test-key"),
        "max_model_steps": 2 if finalize else settings.max_model_steps,
    })
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr("gsk.agent.openrouter.ChatOpenAI", lambda **kwargs: ChatOpenAI(http_client=client, **kwargs))
        agent = Conversations(configured, service=service)
        events = list(agent.stream(agent.new_chat().id, "Forecast V001 five months from December 2024."))
    assert len(requests) == 2 and events[0].kind == "tool" and events[-1].value == "Forecast ready."
    assert events[0].value["result"]["data"]["rows"][0]["vendor_id"] == "V001"
