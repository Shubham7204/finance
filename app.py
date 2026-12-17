import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

if not __package__:
    parent = str(Path(__file__).resolve().parents[1])
    if parent not in sys.path:
        sys.path.insert(0, parent)

from gsk.agent.config import Settings
from gsk.agent.conversation import Conversations
from gsk.agent.databricks_runtime import connect
from gsk.agent.state import is_tool_request, tool_result, visible_text


@st.cache_resource(max_entries=4, hash_funcs={Settings: hash})
def runtime(settings):
    return Conversations(connect(settings))


def outcome(result: dict) -> str:
    if result.get("code") == "invalid_tool_arguments":
        return "Invalid input"
    if result.get("executed") is False:
        return "Skipped"
    return "Completed" if result.get("ok") else "Error"


def render_table(rows, alt="Exact values from the local tool"):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    for col in ("month", "target_month", "forecast_origin"):
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.date
    fmt = {col: st.column_config.NumberColumn(format="£%.2f") for col in frame if col.endswith("_gbp")}
    if "delta_pct" in frame:
        fmt["delta_pct"] = st.column_config.NumberColumn("Change (%)", format="%.2f%%")
    st.dataframe(frame, hide_index=True, column_config=fmt, height="auto", alt=alt)


def result_view(result: dict):
    if not result.get("ok"):
        return
    kind, data = result["kind"], result["data"]

    if kind == "predict":
        period = data["target_start"] if data["target_start"] == data["target_end"] else f"{data['target_start']} to {data['target_end']}"
        st.caption(f"{data['model_id']} · Origin {data['origin']} · {data['mode'].capitalize()} · {period} · GBP")
        for note in data.get("warnings", []):
            st.warning(note)
        for note in data.get("limitations", []):
            st.caption(note)
        if data.get("assumptions"):
            st.caption("Scenario overrides")
            st.json(data["assumptions"], expanded=False)
        rows = data.get("rows", [])
        if (totals := data.get("period_totals")) and len(rows) != 1:
            st.caption("Cumulative period totals" if data["mode"] == "cumulative" else "Monthly totals")
            render_table([totals])
        monthly = pd.DataFrame(data.get("monthly", []))
        if len(monthly) > 1:
            cols = [c for c in ("predicted_gbp", "reference_gbp", "scenario_gbp") if c in monthly]
            if cols:
                monthly["target_month"] = pd.to_datetime(monthly["target_month"])
                labels = {"predicted_gbp": "Forecast", "reference_gbp": "Reference", "scenario_gbp": "Scenario"}
                st.line_chart(
                    monthly.rename(columns=labels), x="target_month", y=[labels[c] for c in cols],
                    x_label="Target month", y_label="Monthly spend (GBP)", height=230,
                    alt="Monthly model forecasts for the selected period",
                )
        elif len(data.get("entities", [])) > 1 and not data.get("is_scenario"):
            st.bar_chart(
                pd.DataFrame(data["entities"]), x=data["entity_column"], y="predicted_gbp",
                x_label="Entity", y_label="Monthly spend (GBP)", height=210, alt="Forecast spend by entity",
            )
        render_table(rows)

    elif kind == "query":
        st.code(data["sql"], language="sql")
        if data.get("truncated"):
            st.caption(f"Showing first {data['row_count']} rows.")
        render_table(data["rows"])

    elif kind == "models":
        for model in data.get("models", []):
            st.caption(f"{model['model_id']} · Latest origin {model['latest_origin']} · SQL table `{model['sql_table']}`")
            if importance := model.get("feature_importance"):
                st.bar_chart(
                    pd.DataFrame(importance[:8]), x="feature", y="gain_share",
                    y_label="Native gain share", height=180, alt=f"Native gain for {model['model_id']}",
                )

    elif kind == "calculation":
        st.caption(f"`{data['expression']}` = **{data['value']:,.12g}**")


def render_evidence(messages):
    calls, tools = {}, []
    for message in messages:
        if isinstance(message, AIMessage):
            calls.update({item["id"]: item for item in message.tool_calls})
        elif isinstance(message, ToolMessage):
            tools.append((message, calls.get(message.tool_call_id, {}), tool_result(message)))
    if tools:
        with st.expander(f"Tool trace · {len(tools)}", expanded=False, type="compact"):
            for message, call, result in tools:
                name = (message.name or call.get("name") or "Tool").replace("_", " ")
                st.markdown(f"**{name}** · {outcome(result)}")
                result_view(result)
                st.json({"arguments": call.get("args", {}), "result": result}, expanded=False)


def render_history(messages):
    turns = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(turns) > 12:
        st.caption("Showing the latest 12 turns. Earlier messages remain in local storage.")
    turns = turns[-12:]
    for start, end in zip(turns, [*turns[1:], len(messages)]):
        with st.chat_message("user"):
            st.markdown(visible_text(messages[start]))
        with st.chat_message("assistant"):
            for message in messages[start + 1:end]:
                if isinstance(message, AIMessage) and not is_tool_request(message) and visible_text(message):
                    st.markdown(visible_text(message))
            render_evidence(messages[start:end])


def streaming_text(events, status, completion):
    for event in events:
        if event.kind == "text":
            yield event.value
        elif event.kind == "tool":
            tool = event.value
            label = (tool["name"] or "Tool").replace("_", " ").capitalize()
            status.markdown(f"{label} · {outcome(tool['result'])}")
        elif event.kind in ("notice", "limit"):
            completion["error"] = f"Stopped at the {event.value}" if event.kind == "limit" else "Chat provider request failed"


st.set_page_config(page_title="GSK spend forecasts", layout="centered")
st.title("GSK spend forecasts")
st.caption("Work with monthly operating expenditure and vendor spend forecasts in GBP.")

try:
    settings = Settings.from_env()
    chats = runtime(settings)
    # Databricks Apps sends the signed-in user's email, so each person sees only their own chats.
    owner = st.context.headers.get("X-Forwarded-Email") or "local"
    catalog = chats.chats(owner)
except Exception:
    logging.getLogger(__name__).exception("App startup failed")
    st.error("The app could not start. Check its configuration, Databricks access, and conversation storage.")
    st.stop()

with st.sidebar:
    st.header("Conversations")
    if st.button("New chat", icon=":material/add:", width="stretch") or not catalog:
        st.session_state["gsk_chat"] = chats.new_chat(owner).id
        catalog = chats.chats(owner)
    titles = {item.id: item.title for item in catalog}
    chat_id = st.selectbox("Saved chats", list(titles), format_func=titles.get, key="gsk_chat")
    st.caption("Saved in SQLite")
    st.caption(f"{settings.provider_label} · {settings.active_model}")
    st.caption("Data and models: " + ("Unity Catalog" if settings.data_source == "databricks" else "local files"))

snapshot = chats.restore(chat_id)
if not snapshot["messages"]:
    st.markdown("Ask about a cost center, a vendor, or how a change in vendor spend could affect OPEX.")
    st.caption("The models use proof-of-concept data. Equivalent-workload checks have limited evidence for vendor rankings.")

render_history(snapshot["messages"])
if not chats.ready:
    st.info("Set GROQ_API_KEY in gsk/.env and refresh to send messages. Saved chats are available.")

if prompt := st.chat_input(
    "Ask about forecasts or scenarios", disabled=not chats.ready,
    max_chars=settings.max_prompt_chars, submit_mode="disable",
):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        progress = st.empty()
        status = progress.status("Working on your request", expanded=False, type="compact")
        try:
            completion = {}
            st.write_stream(streaming_text(chats.stream(chat_id, prompt), status, completion))
            if failure := completion.get("error"):
                status.update(label=failure, state="error")
            else:
                progress.empty()
            current = chats.restore(chat_id)["messages"]
            latest = max((i for i, m in enumerate(current) if isinstance(m, HumanMessage)), default=-1)
            if latest >= 0:
                render_evidence(current[latest:])
        except (OSError, ValueError, sqlite3.Error):
            status.update(label="Request stopped", state="error")
            st.error("The request could not be completed. Check the local configuration and try again.")
