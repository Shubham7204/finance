import pytest
from langchain_groq import ChatGroq
from pydantic import SecretStr

from gsk.agent.config import Settings
from gsk.agent.llm import build_llm


def test_groq_settings_resolve_env_file(monkeypatch, settings):
    for name in ("GROQ_API_KEY", "GROQ_MODEL", "CHECKPOINT_DB_PATH"):
        monkeypatch.delenv(name, raising=False)
    env = settings.checkpoint_db.with_name(".env")
    env.write_text(
        "GROQ_API_KEY=test-key\nGROQ_MODEL=example/tool-model\nCHECKPOINT_DB_PATH=storage/custom.sqlite\n",
        encoding="utf-8",
    )
    configured = Settings.from_env(env)
    assert configured.groq_api_key == SecretStr("test-key")
    assert configured.active_model == "example/tool-model"
    assert configured.checkpoint_db.parts[-3:] == ("gsk", "storage", "custom.sqlite")
    assert not configured.tracing and "test-key" not in repr(configured)


def test_build_llm_creates_chat_groq():
    llm = build_llm(Settings(groq_api_key=SecretStr("test-key"), model_retries=3))
    assert isinstance(llm, ChatGroq)
    assert llm.model_name == "openai/gpt-oss-120b" and llm.max_tokens == 2048 and llm.max_retries == 3


def test_build_llm_requires_groq_key():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_llm(Settings())
