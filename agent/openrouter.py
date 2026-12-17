"""ChatOpenAI client factory configured for OpenRouter."""

from langchain_openai import ChatOpenAI

from gsk.agent.config import Settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TOKENS = 4096


def openrouter(settings: Settings) -> ChatOpenAI:
    """Create a LangChain `ChatOpenAI` model routed through OpenRouter."""
    if settings.openrouter_api_key is None:
        raise ValueError("Set OPENROUTER_API_KEY in gsk/.env to send a message.")

    return ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=OPENROUTER_BASE_URL,
        use_responses_api=False,
        timeout=settings.model_timeout,
        max_retries=0,
        stream_usage=False,
        extra_body={
            "max_tokens": DEFAULT_MAX_TOKENS,
            "provider": {"require_parameters": True, "max_price": {"prompt": 0, "completion": 0}},
            "reasoning": {"enabled": True},
        },
    )
