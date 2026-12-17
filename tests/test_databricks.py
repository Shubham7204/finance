import json

from gsk.agent import databricks_runtime as runtime
from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations


def test_defaults_stay_local_and_env_switches_to_databricks(monkeypatch, settings):
    for name in ("LLM_PROVIDER", "GSK_DATA_SOURCE", "DATABRICKS_HOST", "DATABRICKS_TOKEN", "GSK_MLFLOW_EXPERIMENT"):
        monkeypatch.delenv(name, raising=False)
    missing = settings.checkpoint_db.with_name(".env")
    local = Settings.from_env(missing)
    assert (local.llm_provider, local.data_source, local.mlflow_experiment) == ("groq", "local", None)

    monkeypatch.setenv("LLM_PROVIDER", "databricks")
    monkeypatch.setenv("GSK_DATA_SOURCE", "databricks")
    monkeypatch.setenv("DATABRICKS_TOKEN", "secret-token")
    hosted = Settings.from_env(missing)
    assert hosted.provider_label == "Databricks" and hosted.active_model == hosted.databricks_model
    assert "secret-token" not in repr(hosted)
    assert Conversations(hosted).ready


def test_tracing_failure_does_not_block_the_app(monkeypatch, settings):
    def fail(_):
        raise RuntimeError("offline")

    monkeypatch.setattr(runtime, "configure_mlflow", fail)
    configured = settings.model_copy(update={"mlflow_experiment": "123"})
    assert runtime.connect(configured) == configured


def test_latest_vendor_forecast_discloses_carried_contract_rate(service):
    everyone = service.predict("vendor", "all", "latest", horizon=12, start_horizon=1)["data"]
    assert len(everyone["entities"]) == 24
    assert len(everyone["warnings"]) == 1 and everyone["warnings"][0].startswith("V014: contract rate is missing")
    assert service.predict("vendor", ["V001"], "latest")["data"]["warnings"] == []

    scenario = service.predict("vendor", ["V014"], "latest", overrides={"fx_to_gbp": 5}, override_mode="percent")["data"]
    assert any("last known rate" in note for note in scenario["warnings"])
    json.dumps(everyone)
