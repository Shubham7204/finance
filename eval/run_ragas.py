"""Official RAGAS 0.4.x evaluation harness for the GSK LangGraph ReAct agent.

Follows official `docs.ragas.io` APIs:
- `ragas.integrations.langgraph.convert_to_ragas_messages`
- `ragas.metrics.collections.ToolCallAccuracy`
- `ragas.metrics.collections.ToolCallF1`
- `ragas.metrics.collections.AgentGoalAccuracyWithReference` (live LLM-as-a-judge)
- `ragas.llms.llm_factory` with `openai.AsyncOpenAI` (OpenRouter)

Usage:
    python gsk/eval/run_ragas.py --mode offline
    python gsk/eval/run_ragas.py --mode live
"""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

WORKSPACE = Path(__file__).resolve().parents[2]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import instructor
from langchain_core.messages import AIMessage
from openai import AsyncOpenAI
import pandas as pd
from ragas.integrations.langgraph import convert_to_ragas_messages
from ragas.llms import llm_factory
from ragas.messages import ToolCall
from ragas.metrics.collections import (
    AgentGoalAccuracyWithReference,
    ToolCallAccuracy,
    ToolCallF1,
)

from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations
from gsk.agent.openrouter import OPENROUTER_BASE_URL
from gsk.agent.service import ForecastService
from gsk.agent.state import visible_text

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_PATH = EVAL_DIR / "last_results.csv"


class _OracleModel:
    """Offline model that replays each case's golden tool calls through real LangGraph + ForecastService."""

    def __init__(self, tool_calls: list[dict], final_answer: str):
        self._steps = iter([
            AIMessage(
                content="",
                tool_calls=[
                    {"name": tc["name"], "args": tc["args"], "id": f"call-{i}"}
                    for i, tc in enumerate(tool_calls, 1)
                ],
            ),
            AIMessage(content=final_answer),
        ])

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config, **kwargs):
        return next(self._steps)


def _deterministic_checks(case: dict, final_text: str) -> dict[str, float]:
    """Exact finance guardrails paired alongside RAGAS metrics."""
    lower = final_text.lower()
    has_gbp = 1.0 if (not case["expects_gbp"] or ("£" in final_text or "gbp" in lower)) else 0.0
    warning_ok = 1.0 if (
        not case["expects_warning"]
        or any(word in lower for word in ("warning", "warn", "outside", "training range", "exceeds", "extrapolat", "limited"))
    ) else 0.0
    return {"gbp_labeled": has_gbp, "warning_disclosed": warning_ok}


def _to_ragas_trace(lc_messages: list) -> list:
    """Normalize LangChain 1.x `AIMessage.tool_calls` for `ragas.integrations.langgraph.convert_to_ragas_messages`."""
    normalized = []
    for msg in lc_messages:
        if isinstance(msg, AIMessage):
            updates: dict = {"content": visible_text(msg)}
            if msg.tool_calls and "tool_calls" not in msg.additional_kwargs:
                updates["additional_kwargs"] = {
                    **msg.additional_kwargs,
                    "tool_calls": [
                        {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))},
                        }
                        for tc in msg.tool_calls
                    ],
                }
            msg = msg.model_copy(update=updates)
        normalized.append(msg)
    return convert_to_ragas_messages(normalized)


def _run_case_messages(case: dict, base_settings: Settings, service: ForecastService, mode: str) -> list:
    with TemporaryDirectory() as tmp:
        settings = base_settings.model_copy(update={"checkpoint_db": Path(tmp) / "eval.sqlite", "tracing": False})
        model = None if mode == "live" else _OracleModel(case["reference_tool_calls"], case["reference"])
        conv = Conversations(settings, model=model, service=service)
        chat = conv.new_chat()
        list(conv.stream(chat.id, case["question"]))
        return conv.restore(chat.id)["messages"]


def _build_judge_llm(settings: Settings):
    if settings.openrouter_api_key is None:
        raise ValueError("Set OPENROUTER_API_KEY in gsk/.env to run --mode live.")
    client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=settings.openrouter_api_key.get_secret_value(),
    )
    # Give reasoning-capable judge models generous max_tokens and disable verbose reasoning when supported.
    return llm_factory(
        settings.openrouter_model,
        provider="openai",
        client=client,
        mode=instructor.Mode.MD_JSON,
        max_tokens=4096,
        temperature=0.0,
        extra_body={"reasoning": {"enabled": False}},
    )


async def evaluate_all(mode: str, limit: int | None = None) -> pd.DataFrame:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    settings = Settings.from_env()
    service = ForecastService(settings)

    tool_acc = ToolCallAccuracy(strict_order=False)
    tool_f1 = ToolCallF1()
    goal_scorer = AgentGoalAccuracyWithReference(llm=_build_judge_llm(settings)) if mode == "live" else None

    rows = []
    for idx, case in enumerate(cases, 1):
        print(f"[{idx}/{len(cases)}] Running {case['id']}...", flush=True)
        lc_messages = _run_case_messages(case, settings, service, mode)
        ragas_trace = _to_ragas_trace(lc_messages)
        ref_calls = [ToolCall(name=tc["name"], args=tc["args"]) for tc in case["reference_tool_calls"]]

        acc_res = await tool_acc.ascore(user_input=ragas_trace, reference_tool_calls=ref_calls)
        f1_res = await tool_f1.ascore(user_input=ragas_trace, reference_tool_calls=ref_calls)

        called_names = [
            tc["name"]
            for m in lc_messages
            if isinstance(m, AIMessage)
            for tc in (m.tool_calls or [])
        ]
        final_ai = next((m for m in reversed(lc_messages) if isinstance(m, AIMessage)), None)
        final_text = visible_text(final_ai) if final_ai else ""
        checks = _deterministic_checks(case, final_text)

        row = {
            "id": case["id"],
            "bucket": case.get("bucket", "general"),
            "tools_called": len(called_names),
            "tool_names": ",".join(called_names),
            "tool_call_accuracy": round(float(acc_res.value), 3),
            "tool_call_f1": round(float(f1_res.value), 3),
            **checks,
        }
        if goal_scorer is not None:
            try:
                goal_res = await goal_scorer.ascore(user_input=ragas_trace, reference=case["reference"])
                row["agent_goal_accuracy"] = round(float(goal_res.value), 3)
                if getattr(goal_res, "reason", None):
                    row["judge_reason"] = str(goal_res.reason).replace("\n", " ")[:180]
            except Exception as exc:
                row["agent_goal_accuracy"] = None
                row["judge_reason"] = f"ERROR {type(exc).__name__}: {str(exc)[:140]}"

        rows.append(row)
        print(f"    -> {row}", flush=True)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS agent evaluation on the GSK LangGraph agent.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of golden cases to run.")
    args = parser.parse_args()

    results = asyncio.run(evaluate_all(args.mode, limit=args.limit))
    results.to_csv(RESULTS_PATH, index=False)
    print(f"\n=== RAGAS Evaluation Results ({args.mode} mode) ===")
    print(results.to_string(index=False))
    numeric = results.select_dtypes(include="number").drop(columns=["tools_called"], errors="ignore")
    print("\nMean scores:")
    print(numeric.mean().round(3).to_string())
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
