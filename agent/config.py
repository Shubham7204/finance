from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gsk.forecasting import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore", frozen=True, populate_by_name=True)

    llm_provider: Literal["groq", "databricks"] = "groq"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    data_source: Literal["local", "databricks"] = Field("local", validation_alias="GSK_DATA_SOURCE")
    data_dir: Path = Field(ROOT / "data", validation_alias="GSK_DATA_DIR")
    artifacts: Path = Field(ROOT / "pickle", validation_alias="GSK_ARTIFACT_DIR")
    checkpoint_db: Path = Field(ROOT / "storage/checkpoints.sqlite", validation_alias="CHECKPOINT_DB_PATH")

    databricks_host: str | None = None
    databricks_token: SecretStr | None = None
    databricks_model: str = "databricks-gpt-oss-120b"
    databricks_schema: str = Field("workspace.gsk_finance", pattern=r"^\w+\.\w+$")
    databricks_model_version: int = Field(1, ge=1)
    databricks_warehouse_id: str | None = None
    mlflow_experiment: str | None = Field(None, validation_alias="GSK_MLFLOW_EXPERIMENT")

    max_model_steps: int = Field(8, ge=1, le=20, validation_alias="AGENT_MAX_MODEL_STEPS")
    max_tool_calls: int = Field(12, ge=1, le=32, validation_alias="AGENT_MAX_TOOL_CALLS")
    context_tokens: int = Field(5000, ge=3000, le=32000, validation_alias="AGENT_CONTEXT_TOKENS")
    max_output_tokens: int = Field(2048, ge=256, le=8192, validation_alias="AGENT_MAX_OUTPUT_TOKENS")
    max_prompt_chars: int = Field(4000, ge=500, le=8000, validation_alias="AGENT_MAX_PROMPT_CHARS")
    model_timeout: float = Field(45, gt=0, le=120, validation_alias="AGENT_MODEL_TIMEOUT_SECONDS")
    model_retries: int = Field(2, ge=0, le=10, validation_alias="AGENT_MODEL_RETRIES")
    turn_timeout: float = Field(120, gt=0, le=240, validation_alias="AGENT_TURN_TIMEOUT_SECONDS")

    tracing: bool = Field(False, validation_alias="LANGSMITH_TRACING")
    langsmith_api_key: SecretStr | None = None
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_agent_id: str | None = None
    langsmith_agent_environment: str | None = None

    @field_validator("data_dir", "artifacts", "checkpoint_db")
    @classmethod
    def resolve_from_root(cls, path: Path) -> Path:
        return (ROOT / path.expanduser()).resolve()

    @property
    def provider_label(self) -> str:
        return "Databricks" if self.llm_provider == "databricks" else "Groq"

    @property
    def active_model(self) -> str:
        return self.databricks_model if self.llm_provider == "databricks" else self.groq_model

    @classmethod
    def from_env(cls, env_file: Path = ROOT / ".env") -> "Settings":
        return cls(_env_file=env_file)
