"""LangGraph Studio entrypoint for the GSK spend forecasting agent."""

from functools import lru_cache
from pathlib import Path
import sys

from langchain_core.runnables import RunnableConfig

_WORKSPACE = str(Path(__file__).resolve().parents[2])
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

from gsk.agent.config import Settings
from gsk.agent.graph import build_graph
from gsk.agent.openrouter import openrouter
from gsk.agent.service import ForecastService


@lru_cache(maxsize=1)
def _cached_graph():
    """Compile once and reuse across Studio requests (persistence is managed by Studio)."""
    settings = Settings.from_env()
    service = ForecastService(settings)
    llm = openrouter(settings)
    return build_graph(service, llm, settings, saver=None)


def make_graph(config: RunnableConfig | None = None):
    """LangGraph Studio graph factory (`langgraph dev`)."""
    del config
    return _cached_graph()
