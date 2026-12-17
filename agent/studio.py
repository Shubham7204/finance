import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gsk.agent.config import Settings
from gsk.agent.databricks_runtime import connect
from gsk.agent.graph import build_graph
from gsk.agent.llm import build_llm
from gsk.agent.service import ForecastService

settings = connect(Settings.from_env())
graph = build_graph(ForecastService(settings), build_llm(settings), settings)
