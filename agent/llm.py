from langchain_core.language_models import BaseChatModel
from langchain_groq import ChatGroq

from gsk.agent.config import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "databricks":
        from databricks_langchain import ChatDatabricks

        from gsk.agent.databricks_runtime import workspace_client

        return ChatDatabricks(
            model=settings.databricks_model,
            workspace_client=workspace_client(settings),
            temperature=0,
            max_tokens=settings.max_output_tokens,
            timeout=settings.model_timeout,
            max_retries=settings.model_retries,
        )

    if settings.groq_api_key is None:
        raise ValueError("Set GROQ_API_KEY in gsk/.env to send a message.")
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=settings.max_output_tokens,
        timeout=settings.model_timeout,
        max_retries=settings.model_retries,
    )
