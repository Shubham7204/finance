"""Environment-backed configuration for the GSK forecasting agent."""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from gsk.forecasting import ROOT

DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    openrouter_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    checkpoint_db: Path = ROOT / "storage/checkpoints.sqlite"
    data_dir: Path = ROOT / "data"
    artifacts: Path = ROOT / "pickle"
    max_model_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=12, ge=1, le=32)
    context_tokens: int = Field(default=12000, ge=3000, le=32000)
    max_prompt_chars: int = Field(default=4000, ge=500, le=8000)
    model_timeout: float = Field(default=45, gt=0, le=120)
    turn_timeout: float = Field(default=120, gt=0, le=240)
    model_retries: int = Field(default=1, ge=0, le=2)
    tracing: bool = False
    langsmith_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    langsmith_endpoint: str = DEFAULT_LANGSMITH_ENDPOINT
    langsmith_agent_id: str | None = None
    langsmith_agent_environment: str | None = None

    @classmethod
    def from_env(cls, env_file: Path = ROOT / ".env") -> "Settings":
        file_values = dotenv_values(env_file)

        def read_raw(name: str, default=None):
            if name in os.environ:
                return os.environ[name]
            val = file_values.get(name)
            return default if val is None else val

        def read_nonempty(name: str, default):
            raw = read_raw(name, default)
            if isinstance(raw, str):
                stripped = raw.strip()
                return stripped if stripped else default
            return raw

        def read_secret(name: str) -> str | None:
            raw = read_raw(name, "")
            cleaned = raw.strip() if isinstance(raw, str) else ""
            return cleaned or None

        def read_path(name: str, default: str) -> Path:
            return (ROOT / Path(read_nonempty(name, default)).expanduser()).resolve()

        tracing_raw = read_raw("LANGSMITH_TRACING", None)
        if tracing_raw is None or (isinstance(tracing_raw, str) and not tracing_raw.strip()):
            tracing_raw = read_nonempty("AGENT_TRACING", False)

        return cls(
            openrouter_api_key=read_secret("OPENROUTER_API_KEY"),
            openrouter_model=read_nonempty("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            checkpoint_db=read_path("CHECKPOINT_DB_PATH", "storage/checkpoints.sqlite"),
            data_dir=read_path("GSK_DATA_DIR", "data"),
            artifacts=read_path("GSK_ARTIFACT_DIR", "pickle"),
            max_model_steps=read_nonempty("AGENT_MAX_MODEL_STEPS", 8),
            max_tool_calls=read_nonempty("AGENT_MAX_TOOL_CALLS", 12),
            context_tokens=read_nonempty("AGENT_CONTEXT_TOKENS", 12000),
            max_prompt_chars=read_nonempty("AGENT_MAX_PROMPT_CHARS", 4000),
            model_timeout=read_nonempty("AGENT_MODEL_TIMEOUT_SECONDS", 45),
            turn_timeout=read_nonempty("AGENT_TURN_TIMEOUT_SECONDS", 120),
            model_retries=read_nonempty("AGENT_MODEL_RETRIES", 1),
            tracing=tracing_raw,
            langsmith_api_key=read_secret("LANGSMITH_API_KEY"),
            langsmith_endpoint=read_nonempty("LANGSMITH_ENDPOINT", DEFAULT_LANGSMITH_ENDPOINT),
            langsmith_agent_id=read_nonempty("LANGSMITH_AGENT_ID", None),
            langsmith_agent_environment=read_nonempty("LANGSMITH_AGENT_ENVIRONMENT", None),
        )
