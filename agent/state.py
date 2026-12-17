"""LangGraph state schema (`MessagesState`) and message helpers."""

import json

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph import MessagesState


class AgentState(MessagesState, total=False):
    """Internal LangGraph state including per-turn execution guardrails."""

    steps: int              # LLM calls made in the current turn
    deadline: float         # Wall-clock epoch deadline for the current turn
    limit_reason: str | None  # Set when a turn limit triggers the final summary step


def tool_result(message: ToolMessage, *, full: bool = True) -> dict:
    """Return the structured tool payload (full artifact for UI, compact JSON for LLM)."""
    if full and isinstance(message.artifact, dict):
        return message.artifact
    if isinstance(message.content, str):
        try:
            parsed = json.loads(message.content)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {"ok": False, "error": str(message.content)}


def visible_text(message: BaseMessage) -> str:
    """Extract plain user-visible text from a LangChain message (excluding hidden thoughts)."""
    if isinstance(message.content, str):
        return message.content

    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text" and not block.get("thought"):
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def is_tool_request(message: BaseMessage) -> bool:
    """Return True if an AI message is requesting one or more tool calls."""
    return isinstance(message, AIMessage) and bool(message.tool_calls or message.invalid_tool_calls)
