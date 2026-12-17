"""SQLite-backed thread manager and LangGraph streaming bridge.

Follows the official LangGraph persistence and streaming APIs:
- `SqliteSaver(conn)` for thread checkpointing
- `RunnableConfig` with `configurable={"thread_id": chat_id}`
- `CompiledStateGraph.copy(update={"checkpointer": ...})` to reuse one compiled graph
- `graph.stream(..., config, stream_mode=["messages", "updates"])`
"""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
import sqlite3
from threading import Lock
import time
from typing import Any, Iterator, Literal
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
import langsmith as ls
from langsmith import tracing_context

from gsk.agent.config import Settings
from gsk.agent.graph import build_graph
from gsk.agent.openrouter import openrouter
from gsk.agent.service import ForecastService
from gsk.agent.state import is_tool_request, tool_result, visible_text

_THREAD_LOCKS = tuple(Lock() for _ in range(64))


@dataclass(frozen=True)
class Chat:
    id: str
    title: str


@dataclass(frozen=True)
class Event:
    kind: Literal["text", "tool", "notice", "limit"]
    value: Any


def _events_from_message(message) -> Iterator[Event]:
    """Convert a completed LangGraph node message into clean UI events."""
    if isinstance(message, ToolMessage):
        yield Event("tool", {"name": message.name, "result": tool_result(message)})
        return

    if not isinstance(message, AIMessage):
        return

    if error := message.additional_kwargs.get("provider_error"):
        yield Event("notice", error)
    if reason := message.additional_kwargs.get("turn_limit"):
        yield Event("limit", reason)

    if not is_tool_request(message):
        if final_text := visible_text(message):
            yield Event("text", final_text)


class Conversations:
    """Manages saved SQLite threads and streams turns through the LangGraph ReAct agent."""

    def __init__(self, settings: Settings, *, model=None, service: ForecastService | None = None):
        self.settings = settings
        self._model = model
        self._service = service
        self._chats_ready = False
        self._chats_lock = Lock()

    @cached_property
    def service(self) -> ForecastService:
        return self._service or ForecastService(self.settings)

    @cached_property
    def llm(self):
        return self._model if self._model is not None else openrouter(self.settings)

    @cached_property
    def _base_graph(self):
        """Compile the StateGraph once; bind per-turn SQLite checkpointers via `.copy()`."""
        return build_graph(self.service, self.llm, self.settings, saver=None)

    @cached_property
    def _langsmith_client(self) -> ls.Client | None:
        if not self.settings.tracing or self.settings.langsmith_api_key is None:
            return None
        return ls.Client(
            api_key=self.settings.langsmith_api_key.get_secret_value(),
            api_url=self.settings.langsmith_endpoint,
        )

    def _tracing_kwargs(self) -> dict[str, Any]:
        if not self.settings.tracing:
            return {"enabled": False}
        kwargs: dict[str, Any] = {"enabled": True}
        if self._langsmith_client is not None:
            kwargs["client"] = self._langsmith_client
        if self.settings.langsmith_agent_id and self.settings.langsmith_agent_environment:
            kwargs["address"] = ls.agent_address(
                self.settings.langsmith_agent_id,
                self.settings.langsmith_agent_environment,
            )
        return kwargs

    @property
    def ready(self) -> bool:
        return self._model is not None or self.settings.openrouter_api_key is not None

    @contextmanager
    def _db(self):
        self.settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.settings.checkpoint_db, timeout=10, check_same_thread=False)) as conn:
            if not self._chats_ready:
                with self._chats_lock:
                    if not self._chats_ready:
                        conn.execute("PRAGMA synchronous=NORMAL")
                        with conn:
                            conn.execute(
                                "CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT NOT NULL, updated REAL NOT NULL)"
                            )
                        self._chats_ready = True
            yield conn

    @staticmethod
    def _thread_config(chat_id: str, *, recursion_limit: int | None = None) -> RunnableConfig:
        config: RunnableConfig = {"configurable": {"thread_id": chat_id}, "max_concurrency": 4}
        if recursion_limit is not None:
            config["recursion_limit"] = recursion_limit
        return config

    @staticmethod
    def _require_chat(conn: sqlite3.Connection, chat_id: str) -> None:
        exists = conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if exists is None:
            raise ValueError("Choose an existing chat or start a new chat.")

    def chats(self) -> list[Chat]:
        with self._db() as conn:
            rows = conn.execute("SELECT id, title FROM chats ORDER BY updated DESC, id").fetchall()
            return [Chat(*row) for row in rows]

    def new_chat(self) -> Chat:
        chat = Chat(uuid4().hex, "New chat")
        with self._db() as conn, conn:
            conn.execute("INSERT INTO chats VALUES (?, ?, ?)", (chat.id, chat.title, time.time()))
        return chat

    def restore(self, chat_id: str) -> dict:
        """Load saved messages for a thread without requiring an active LLM provider key."""
        with self._db() as conn:
            self._require_chat(conn, chat_id)
            snapshot = SqliteSaver(conn).get_tuple(self._thread_config(chat_id))
        if not snapshot:
            return {"messages": []}
        return {"messages": snapshot.checkpoint["channel_values"].get("messages", [])}

    def stream(self, chat_id: str, prompt: str) -> Iterator[Event]:
        """Run one user turn through the compiled LangGraph agent and stream UI events."""
        prompt = prompt.strip()
        if not prompt or len(prompt) > self.settings.max_prompt_chars:
            raise ValueError(f"Enter a message of 1–{self.settings.max_prompt_chars} characters.")

        base_graph = self._base_graph
        lock = _THREAD_LOCKS[hash(chat_id) % len(_THREAD_LOCKS)]
        with lock, self._db() as conn, tracing_context(**self._tracing_kwargs()):
            self._require_chat(conn, chat_id)
            self._touch_chat(conn, chat_id, prompt)

            graph = base_graph.copy(update={"checkpointer": SqliteSaver(conn)})
            config = self._thread_config(chat_id, recursion_limit=2 * self.settings.max_model_steps + 4)
            yield from self._stream_graph(graph, prompt, config)

    @staticmethod
    def _touch_chat(conn: sqlite3.Connection, chat_id: str, prompt: str) -> None:
        title = " ".join(prompt.split())[:65]
        with conn:
            conn.execute(
                "UPDATE chats SET title = CASE WHEN title = 'New chat' THEN ? ELSE title END, updated = ? WHERE id = ?",
                (title, time.time(), chat_id),
            )

    @staticmethod
    def _stream_graph(graph, prompt: str, config: RunnableConfig) -> Iterator[Event]:
        try:
            events = graph.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config,
                stream_mode=["messages", "updates"],
            )
            for mode, update in events:
                if mode != "updates":
                    continue
                for node_output in update.values():
                    for message in (node_output or {}).get("messages", []):
                        yield from _events_from_message(message)
        except TimeoutError:
            yield Event("limit", "turn time limit")
            yield Event("text", "This turn timed out. Try a smaller request in the same chat.")
