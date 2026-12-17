from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from gsk.agent.config import ROOT, Settings
from gsk.agent.service import ForecastService


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def bind_tools(self, tools):
        self.tools = {tool.name: tool for tool in tools}
        return self

    def invoke(self, messages, config, **kwargs):
        self.inputs.append(messages)
        response = next(self.responses)
        return response(messages) if callable(response) else response


def call(name, args, call_id="call-1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture(scope="session")
def service():
    return ForecastService(Settings())


@pytest.fixture
def settings():
    directory = Path(ROOT, f".pytest-run-{uuid4().hex}")
    directory.mkdir()
    try:
        yield Settings(checkpoint_db=directory / "checkpoints.sqlite")
    finally:
        for file in directory.iterdir():
            file.unlink()
        directory.rmdir()
