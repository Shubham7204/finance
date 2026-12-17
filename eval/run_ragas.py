import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

GSK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GSK_ROOT.parent))

import instructor
import mlflow
import pandas as pd
from langchain_core.messages import AIMessage
from openai import AsyncOpenAI
from pydantic import ValidationError
from ragas import Dataset, experiment
from ragas.backends import LocalJSONLBackend
from ragas.experiment import Experiment
from ragas.integrations.langgraph import convert_to_ragas_messages
from ragas.llms import llm_factory
from ragas.messages import ToolCall
from ragas.metrics import DiscreteMetric
from ragas.metrics.collections import (
    AgentGoalAccuracyWithReference,
    ToolCallAccuracy,
    ToolCallF1,
)

from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations
from gsk.agent.databricks_runtime import enable_tracing
from gsk.agent.service import ForecastService
from gsk.agent.state import visible_text
from gsk.agent.tools import make_tools

JUDGE_MODEL = "openai/gpt-oss-20b"
BACKEND = LocalJSONLBackend(root_dir=str(GSK_ROOT / "eval"))
SCORES = ["tool_call_accuracy", "tool_call_f1", "agent_goal_accuracy", "answer_correct", "gbp_labeled", "warning_disclosed"]
WARNING_WORDS = ("warn", "outside", "training range", "exceed", "extrapolat", "limited")

settings = Settings.from_env().model_copy(update={"turn_timeout": 240, "model_retries": 8, "tracing": False})
service = ForecastService(settings)
tool_schemas = {tool.name: tool.args_schema for tool in make_tools(service)}
judge = llm_factory(
    JUDGE_MODEL,
    client=AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.groq_api_key.get_secret_value(),
        max_retries=8,
    ),
    mode=instructor.Mode.JSON_SCHEMA,
    temperature=0,
    max_tokens=2048,
)

tool_call_accuracy = ToolCallAccuracy(strict_order=False)
tool_call_f1 = ToolCallF1()
agent_goal_accuracy = AgentGoalAccuracyWithReference(llm=judge)
answer_correctness = DiscreteMetric(
    name="answer_correctness",
    prompt=(
        "Compare a finance assistant's answer with the reference.\n"
        "Return 'pass' only if every figure, period, entity and conclusion in the reference is stated or clearly "
        "implied in the answer. Allow rounding and extra detail. Return 'fail' if a key figure is missing or different.\n\n"
        "Question: {question}\n\nReference: {reference}\n\nAnswer: {response}"
    ),
    allowed_values=["pass", "fail"],
)
one_at_a_time = asyncio.Semaphore(1)


def run_agent(question: str) -> list:
    with TemporaryDirectory() as tmp:
        agent = Conversations(settings.model_copy(update={"checkpoint_db": Path(tmp) / "eval.sqlite"}), service=service)
        chat = agent.new_chat()
        for event in agent.stream(chat.id, question):
            if event.kind == "notice":
                raise RuntimeError(event.value)
        return agent.restore(chat.id)["messages"]


def with_defaults(args: dict, name: str) -> dict:
    # Omitting a default such as origin="latest" is the same call, so it should score the same.
    # The RAGAS loader also parses ISO date strings into dates; default=str turns them back.
    args = json.loads(json.dumps(args, default=str))
    try:
        return tool_schemas[name].model_validate(args).model_dump()
    except (KeyError, ValidationError):
        return args


def to_ragas_messages(messages: list) -> list:
    # RAGAS reads OpenAI-style tool calls from additional_kwargs; LangChain 1.x keeps them in tool_calls.
    converted = []
    for message in messages:
        if isinstance(message, AIMessage):
            tool_calls = [
                {"function": {"name": call["name"], "arguments": json.dumps(with_defaults(call["args"], call["name"]))}}
                for call in message.tool_calls
            ]
            message = AIMessage(content=visible_text(message), additional_kwargs={"tool_calls": tool_calls})
        converted.append(message)
    return convert_to_ragas_messages(converted)


@experiment()
async def evaluate_agent(row):
    async with one_at_a_time:
        messages = await asyncio.to_thread(run_agent, row["question"])
        trace = to_ragas_messages(messages)
        reference_tool_calls = [ToolCall(name=call["name"], args=with_defaults(call["args"], call["name"])) for call in row["reference_tool_calls"]]

        accuracy = await tool_call_accuracy.ascore(user_input=trace, reference_tool_calls=reference_tool_calls)
        f1 = await tool_call_f1.ascore(user_input=trace, reference_tool_calls=reference_tool_calls)
        goal = await agent_goal_accuracy.ascore(user_input=trace, reference=row["reference"])
        response = trace[-1].content
        correct = await answer_correctness.ascore(
            llm=judge, question=row["question"], reference=row["reference"], response=response
        )

    text = response.lower()
    return {
        "id": row["id"],
        "bucket": row["bucket"],
        "question": row["question"],
        "response": response,
        "reference": row["reference"],
        "tool_calls": [
            {"name": call["name"], "args": call["args"]}
            for message in messages if isinstance(message, AIMessage)
            for call in message.tool_calls
        ],
        "tool_call_accuracy": accuracy.value,
        "tool_call_f1": f1.value,
        "agent_goal_accuracy": goal.value,
        "answer_correct": float(correct.value == "pass"),
        "answer_correct_reason": correct.reason,
        "gbp_labeled": float(not row["expects_gbp"] or "£" in response or "gbp" in text),
        "warning_disclosed": float(not row["expects_warning"] or any(word in text for word in WARNING_WORDS)),
    }


def log_to_mlflow(results: pd.DataFrame) -> None:
    with mlflow.start_run(run_name="ragas_agent_eval"):
        mlflow.log_params({"agent_model": settings.active_model, "judge_model": JUDGE_MODEL, "cases": len(results)})
        mlflow.log_metrics({f"ragas_{name}": results[name].mean() for name in SCORES})
        mlflow.log_table(results, artifact_file="ragas_results.json")


async def main(limit: int | None, name: str, resume: bool) -> None:
    if settings.mlflow_experiment:
        enable_tracing(settings)

    cases = list(Dataset.load(name="golden_dataset", backend=BACKEND))[:limit]
    name = f"{name}_limit{limit}" if limit else name
    finished = list(Experiment.load(name=name, backend=BACKEND)) if resume else []
    finished_ids = {row["id"] for row in finished}
    remaining = [case for case in cases if case["id"] not in finished_ids]

    results = await evaluate_agent.arun(Dataset(name="remaining", backend=BACKEND, data=remaining), name=name)
    rows = [*finished, *results]
    Experiment(name=name, backend=BACKEND, data=rows).save()
    if len(rows) != len(cases):
        raise SystemExit(f"{len(rows)} of {len(cases)} cases finished. Run again with --resume for the rest.")

    frame = pd.DataFrame(rows)
    print(frame[["id", *SCORES]].round(3).to_string(index=False))
    print(frame[SCORES].mean().round(3).to_string())
    if settings.mlflow_experiment and not limit:
        log_to_mlflow(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true", help="run only the cases missing from the saved results")
    parser.add_argument("--name", default="groq_gpt_oss_120b")
    args = parser.parse_args()
    asyncio.run(main(args.limit, args.name, args.resume))
