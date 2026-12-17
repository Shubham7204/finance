"""LangGraph ReAct agent following the official LangGraph 1.x Graph API.

Uses native `StateGraph`, `MessagesState`, `ToolNode`, `tools_condition`, and `Command`:

    START -> begin -> assistant --(tools_condition == END)--> END
                         ^  |
                         |  +--(within limits)--------------> tools (native ToolNode) -> assistant
                         |  +--(limit hit)------------------> limit --(Command)--> assistant | END
                         +-------------------------------------------------------+
"""

import json
import logging
import time
from typing import Literal

from httpx import TimeoutException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from openai import APIConnectionError, APIStatusError

from gsk.agent.config import Settings
from gsk.agent.prompts import SYSTEM_PROMPT
from gsk.agent.service import ForecastService
from gsk.agent.state import AgentState, is_tool_request, tool_result, visible_text
from gsk.agent.tools import make_tools, tool_error

LOGGER = logging.getLogger(__name__)
MAX_HISTORY_TURNS = 8


# ---------------------------------------------------------------------------
# Message & guardrail helpers
# ---------------------------------------------------------------------------

def _current_turn(messages: list) -> list:
    """Return messages from the latest HumanMessage through the end of history."""
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return messages[idx:]
    return messages


def _executed_tool_calls(messages: list) -> int:
    """Count tool calls already executed in the current turn."""
    return sum(
        1
        for msg in _current_turn(messages)
        if isinstance(msg, ToolMessage) and tool_result(msg, full=False).get("executed") is not False
    )


def _split_into_turns(messages: list) -> list[list]:
    """Group flat message history into chronological user turns."""
    turns: list[list] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            turns.append([msg])
        elif turns:
            turns[-1].append(msg)
    return turns


def _is_complete_turn(turn: list) -> bool:
    """Return True when every AI tool call in the turn has a matching ToolMessage."""
    open_calls: set[str] = set()
    for msg in turn:
        if isinstance(msg, AIMessage):
            if open_calls or msg.invalid_tool_calls:
                return False
            open_calls = {call["id"] for call in msg.tool_calls}
        elif isinstance(msg, ToolMessage):
            if msg.tool_call_id not in open_calls:
                return False
            open_calls.remove(msg.tool_call_id)
    return not open_calls


def _compact_tool_message(msg: ToolMessage) -> ToolMessage:
    """Trim large tool payloads so older turns still fit inside the token budget."""
    if not isinstance(msg.content, str) or len(msg.content) <= 2200:
        return msg
    body = tool_result(msg, full=False)
    data = dict(body.get("data", {}))
    for key in ("rows", "entities", "monthly", "models"):
        if isinstance(data.get(key), list):
            data[key] = data[key][:4]
    body.update(data=data, context_compacted=True)
    return msg.model_copy(update={"content": json.dumps(body, ensure_ascii=False)})


def _system_message(settings: Settings, *, finalize: bool) -> SystemMessage:
    instructions = f"{SYSTEM_PROMPT}\nConfigured provider: OpenRouter ({settings.openrouter_model})"
    if finalize:
        instructions += "\nFinal response step: summarize the completed tool results clearly and note anything unfinished."
    return SystemMessage(content=instructions)


def _prepare_messages(state: AgentState, settings: Settings) -> list | None:
    """Build system prompt + recent complete turns fitting within `context_tokens`."""
    system = _system_message(settings, finalize=False)
    kept: list = []
    for turn in reversed(_split_into_turns(state["messages"])[-MAX_HISTORY_TURNS:]):
        if not _is_complete_turn(turn):
            continue
        if count_tokens_approximately([system, *turn, *kept]) > settings.context_tokens:
            turn = [_compact_tool_message(m) if isinstance(m, ToolMessage) else m for m in turn]
            if count_tokens_approximately([system, *turn, *kept]) > settings.context_tokens:
                break
        kept = turn + kept
    return [system, *kept] if kept else None


def _summary_messages(state: AgentState, settings: Settings, *, compact: bool = False) -> list:
    """Collapse the current turn's tool outputs into one prompt for the final summary step."""
    turn = _current_turn(state["messages"])
    tool_msgs = [m for m in turn[1:] if isinstance(m, ToolMessage)]
    if compact:
        tool_msgs = [_compact_tool_message(m) for m in tool_msgs]
    evidence = [{"tool": m.name, **tool_result(m, full=False)} for m in tool_msgs]
    content = (
        f"User request\n{visible_text(turn[0])}\n\n"
        f"Completed tool responses (data)\n{json.dumps(evidence, ensure_ascii=False)}"
    )
    return [_system_message(settings, finalize=True), HumanMessage(content=content)]


def _stop_message(state: AgentState, reason: str) -> AIMessage:
    """Build a clear notice explaining which execution limit was reached."""
    completed = [
        (msg.name or "tool").replace("_", " ")
        for msg in _current_turn(state["messages"])
        if isinstance(msg, ToolMessage) and tool_result(msg).get("ok")
    ]
    unique = ", ".join(dict.fromkeys(completed))
    detail = f" Results from {unique} are available below." if unique else ""
    return AIMessage(
        content=f"This turn reached the {reason}.{detail} You can continue in a follow-up.",
        additional_kwargs={"turn_limit": reason},
    )


def _provider_error(exc: Exception) -> AIMessage:
    """Convert a provider/network exception into a concise user-facing AIMessage."""
    status = exc.status_code if isinstance(exc, APIStatusError) else None
    detail = f"HTTP {status}" if status is not None else type(exc).__name__
    is_provider_exc = isinstance(exc, (APIStatusError, APIConnectionError, TimeoutException))
    LOGGER.warning("OpenRouter request failed: %s", detail, exc_info=not is_provider_exc)

    if status == 429:
        advice = "The provider rate limit was reached. Try again later."
    elif status in (401, 403):
        advice = "Check the API key and model access."
    else:
        advice = "Try the request again in a follow-up."

    return AIMessage(
        content=f"OpenRouter could not complete the request ({detail}). {advice}",
        additional_kwargs={"provider_error": f"OpenRouter {detail}"},
    )


def _invoke_model(chat, messages: list, config: RunnableConfig, state: AgentState, settings: Settings) -> AIMessage:
    """Invoke the chat model with bounded retries on transient timeouts or 5xx errors."""
    for attempt in range(settings.model_retries + 1):
        remaining = state["deadline"] - time.time()
        if remaining <= 0:
            return _stop_message(state, "turn time limit")
        try:
            answer = chat.invoke(messages, config, timeout=min(settings.model_timeout, remaining))
            return _stop_message(state, "turn time limit") if time.time() >= state["deadline"] else answer
        except Exception as exc:
            if time.time() >= state["deadline"]:
                return _stop_message(state, "turn time limit")
            status = exc.status_code if isinstance(exc, APIStatusError) else None
            transient = isinstance(exc, (TimeoutException, APIConnectionError)) or (
                status is not None and 500 <= status < 600
            )
            if transient and attempt < settings.model_retries:
                continue
            return _provider_error(exc)


def _limit_exceeded(state: AgentState, settings: Settings) -> str | None:
    """Return a reason string if the pending tool batch exceeds any turn limit."""
    if time.time() >= state["deadline"]:
        return "turn time limit"
    if state["steps"] >= settings.max_model_steps:
        return f"model step limit ({settings.max_model_steps})"
    executed = _executed_tool_calls(state["messages"])
    if executed + len(state["messages"][-1].tool_calls) > settings.max_tool_calls:
        return f"tool call limit ({settings.max_tool_calls})"
    return None


# ---------------------------------------------------------------------------
# LangGraph Graph API definition
# ---------------------------------------------------------------------------

def build_graph(service: ForecastService, model, settings: Settings, saver=None):
    """Build and compile the GSK ReAct agent using LangGraph's Graph API."""
    tools = make_tools(service)
    model_with_tools = model.bind_tools(tools)

    def begin(_state: AgentState) -> dict:
        return {
            "steps": 0,
            "deadline": time.time() + settings.turn_timeout,
            "limit_reason": None,
        }

    def assistant(state: AgentState, config: RunnableConfig) -> dict:
        if time.time() >= state["deadline"]:
            return {"messages": [_stop_message(state, "turn time limit")]}

        limit_reason = state.get("limit_reason")
        if limit_reason is None:
            if _executed_tool_calls(state["messages"]) >= settings.max_tool_calls:
                limit_reason = f"tool call limit ({settings.max_tool_calls})"
            elif state["steps"] + 1 >= settings.max_model_steps:
                limit_reason = f"model step limit ({settings.max_model_steps})"

        finalize = limit_reason is not None
        if finalize:
            messages = _summary_messages(state, settings)
            if count_tokens_approximately(messages) > settings.context_tokens:
                messages = _summary_messages(state, settings, compact=True)
            if count_tokens_approximately(messages) > settings.context_tokens:
                return {"messages": [_stop_message(state, "conversation context limit")]}
        else:
            messages = _prepare_messages(state, settings)
            if messages is None:
                return {"messages": [_stop_message(state, "conversation context limit")]}

        chat = model if finalize else model_with_tools
        answer = _invoke_model(chat, messages, config, state, settings)

        if finalize and (is_tool_request(answer) or not visible_text(answer).strip()):
            answer = _stop_message(state, limit_reason)
        elif answer.invalid_tool_calls:
            answer = AIMessage(content="The chat model supplied an invalid tool request. Try rephrasing with specific details.")
        elif not answer.tool_calls and not visible_text(answer).strip():
            answer = AIMessage(content="The chat model returned no answer. Try asking a more specific question.")

        return {"messages": [answer], "steps": state["steps"] + 1}

    def handle_limit(state: AgentState) -> Command[Literal["assistant", "__end__"]]:
        reason = _limit_exceeded(state, settings) or "turn limit"
        notice = _stop_message(state, reason)
        cancelled = [
            ToolMessage(
                content=json.dumps({"ok": False, "error": visible_text(notice), "executed": False}),
                name=call["name"],
                tool_call_id=call["id"],
                status="error",
            )
            for call in state["messages"][-1].tool_calls
        ]
        if state["steps"] < settings.max_model_steps and time.time() < state["deadline"]:
            return Command(update={"messages": cancelled, "limit_reason": reason}, goto="assistant")
        return Command(update={"messages": [*cancelled, notice]}, goto=END)

    def should_continue(state: AgentState) -> Literal["tools", "limit", "__end__"]:
        if tools_condition(state) == END:
            return END
        return "limit" if _limit_exceeded(state, settings) else "tools"

    graph = (
        StateGraph(AgentState, input_schema=MessagesState, output_schema=MessagesState)
        .add_node("begin", begin)
        .add_node("assistant", assistant)
        .add_node("tools", ToolNode(tools, handle_tool_errors=tool_error))
        .add_node("limit", handle_limit)
        .add_edge(START, "begin")
        .add_edge("begin", "assistant")
        .add_conditional_edges("assistant", should_continue)
        .add_edge("tools", "assistant")
        .compile(checkpointer=saver)
    )
    graph.step_timeout = settings.turn_timeout
    return graph
