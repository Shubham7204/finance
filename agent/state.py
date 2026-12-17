import json

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph import MessagesState


class AgentState(MessagesState, total=False):
    steps: int
    deadline: float  # epoch seconds
    limit_reason: str | None


def tool_result(message: ToolMessage, *, full: bool = True) -> dict:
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
    if isinstance(message.content, str):
        return message.content

    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def is_tool_request(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.tool_calls or message.invalid_tool_calls)
