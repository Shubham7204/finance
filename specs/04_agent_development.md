# Agent Development

## 1. Objective

Build a single LangGraph ReAct agent that enables natural language interaction with the GSK OPEX and vendor spend models. Read `01_project.md`, `03_model_development_findings.md` and the inference code. Reuse the saved models, registry, preprocessing and source datasets without retraining.

## 2. Backend and Agent Architecture

- Build a single ReAct loop with LangGraph `StateGraph`. Extend `MessagesState` with turn counters and execution deadlines. Keep tool calls explicit and stateless rather than mutating hidden selection state across turns. Connect to OpenRouter through the OpenAI-compatible LangChain client and use `bind_tools()` to expose the tools.
- Start each turn by resetting its counters and deadline. Route tool calls to `ToolNode` and return to the assistant. End on a final answer or an execution limit. Reserve a final tool-less model step for summarizing completed tool results when the budget is about to run out.
- Separate graph orchestration, state, prompts, tools, ML services, configuration and UI. Use flat, simple typed tool schemas and structured errors so tool-calling LLMs can invoke and self-correct reliably. Avoid duplicating dataset schemas or hardcoding business workflows that the LLM can compose dynamically.
- Enforce tool-call and graph-step limits, timeouts and bounded retries. Keep configuration and cached model loading centralized.

## 3. ML Interaction and Tools

- Keep the tool surface minimal and composable rather than creating separate hardcoded tools for each question type. Expose general primitives covering:
  - Model discovery, schema, scenario metadata, training bounds, and native XGBoost feature importance (extracted directly from the saved pipelines without SHAP, LIME or separate report CSVs).
  - Read-only data querying over both historical datasets (so the agent can dynamically perform entity lookup, historical aggregation, vendor fact/capacity/contract inspection, and cross-dataset vendor-to-OPEX reconciliation without hardcoded column workflows).
  - Unified forecasting and conditional scenario simulation resolving each dataset through the registry, supporting both monthly and cumulative horizons and absolute/relative/delta overrides.
  - Safe exact arithmetic for combining forecast deltas, spare capacity and one-time fees.
- Support all integer horizons from 1 to 12. For a monthly request, return the forecast for the requested target month. For a cumulative request, sum the requested monthly forecasts from a common origin. For example, the next six months sum horizons 1 through 6. Label the origin, target month or range, entities and GBP units.
- Let the agent compose tools dynamically from the question and conversation context without hardcoded search loops or rigid workflows. Use native feature importance to prioritize candidate inputs and verify effects iteratively through model inference. State material assumptions and ask a focused question only if an essential input cannot be resolved.
- Support headcount changes, cost reduction, inflation, vendor switching, contract pricing and service volume changes, including target-driven scenarios where supported. Compare reference and scenario results using the same model, origin, horizon and scope. Validate physical bounds and reject unsupported levers, while surfacing soft statistical caveats (such as out-of-training-range inputs, limited support or joint overrides) as warnings the agent can disclose. Preserve realized history and derive numerical results from data, model outputs and documented calculations.
- Compare vendors only for equivalent services, units and volumes. Check supplier approval, prior service quality and on-time delivery, and capacity available after existing commitments. Consider contract rates and currencies, renewal timing, escalation and inflation pass-through, and applicable contractual restrictions. Include one-time switching costs in the applicable month, separately from recurring spend. Report unknown eligibility or contract terms and qualify comparisons they affect.
- For departmental OPEX impact, use a common origin and align the vendor reference and scenario by `cost_center_id` and target month. Verify the vendor-to-OPEX relationship against historical `vendor_expense_gbp` and resolve or disclose any mapping or coverage gaps. Apply the net vendor scenario change to the reference OPEX forecast once per cost center and month. Compute the change from scenario vendor spend minus reference vendor spend, including any incremental switching costs once if they are in scope and absent from the vendor totals. Keep other OPEX drivers fixed for a vendor-only scenario. Use the monthly adjusted OPEX values to calculate cumulative expenditure. If material overlap or attribution is unresolved, show the individual results and explain what prevents a combined estimate.

## 4. Conversation Memory and Persistence

- Use LangGraph `SqliteSaver` (`langgraph-checkpoint-sqlite`) with a local file-backed SQLite database. Preserve conversation messages across turns and restarts so follow-up questions can rely on prior context naturally.
- Use a unique `thread_id` per conversation. Restore saved conversations and support new chats with thread isolation. Manage the database connection lifetime and bound the context passed to the LLM.
- Keep the CSVs and trained model artifacts in their existing files. Use SQLite for chat and agent state.

## 5. Streamlit and Configuration

- Build a clean Streamlit chat interface with saved chats, follow-up questions, charts and actual tool-call traces, without dead or unused UI branches. Show tool progress as nodes complete and release buffered answer chunks after the assistant node produces a final reply. Display the model or models used, forecast origin, target period, monthly or cumulative results, warnings, assumptions and data limitations.
- Keep app files, tests, dependencies and local storage under `gsk/`. Use `gsk/.env.example` as the template for `gsk/.env`. Centralize `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `CHECKPOINT_DB_PATH` and execution limits there. Resolve relative paths from `gsk/` and default to `gsk/storage/checkpoints.sqlite`. Ignore local secrets and database files in Git. Keep external tracing disabled by default.
- Use compatible dependency versions without breaking saved model artifacts.

## 6. Testing and Acceptance Criteria

Use `pytest`, fixtures, temporary SQLite databases and mocked LLM tool calls. Test the following behavior.

- ML tools and prediction parity with direct inference for both models across all 12 horizons. Verify independent use of each model, rejected horizons and correct monthly and cumulative amounts.
- Read-only enforcement on data queries, safe arithmetic validation, and structured errors for invalid arguments or unsupported levers.
- Graph routing to OPEX only, vendor spend only and both models within one turn. Verify iterative tool execution, feature-prioritized decisions, missing inputs, scenario warnings and execution limits.
- Supported scenario overrides and vendor comparisons at equivalent service volume. Cover quality, capacity, contract constraints and one-time switching costs.
- Cross-dataset attribution by cost center and month, including reference and scenario alignment and application of vendor spend changes without double-counting. Verify switching costs appear once in monthly and cumulative results.
- Follow-up context, session isolation and restoring a conversation after reopening the database.
- Streamlit chat flow and tool traces, mocked OpenRouter tool calls, and a live OpenRouter forecast and follow-up smoke test when credentials are available. Keep live tests separate from offline tests.

Execute the tests and document actual results, setup instructions and limitations. Do not report unexecuted tests as passed.

## References

- [LangGraph quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Application structure](https://docs.langchain.com/oss/python/langgraph/application-structure)
- [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory) and [SQLite checkpointer](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)
- [LangGraph testing](https://docs.langchain.com/oss/python/langgraph/test)
- [OpenRouter tool calling](https://openrouter.ai/docs/guides/features/tool-calling)
- [Streamlit chat UI](https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps)

Use APIs compatible with the installed package versions.
