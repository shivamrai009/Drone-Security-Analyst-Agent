from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .storage import SQLiteIndex


def create_security_agent(
    index: SQLiteIndex, model: str = "qwen3:8b", chat_model: Any | None = None
) -> Any:
    """Create an optional, local LangChain agent over read-only index tools."""
    try:
        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langchain_ollama import ChatOllama
        from langgraph.checkpoint.memory import InMemorySaver
    except ImportError as exc:
        raise RuntimeError(
            "LangChain support is optional; install requirements-agent.txt first"
        ) from exc

    @tool
    def search_events(
        category: str = "", zone: str = "", term: str = "", since: str = "", until: str = ""
    ) -> str:
        """Search indexed frame observations.

        Filters: category (person/vehicle/animal/truck/car), zone, a visible
        attribute term, and ISO-8601 since/until bounds (naive = property time).
        """
        events = index.query_events(
            category=category or None,
            zone=zone or None,
            term=term or None,
            since=since or None,
            until=until or None,
        )
        tz = ZoneInfo(index.property_timezone)
        for event in events:
            event["observed_at_local"] = datetime.fromisoformat(
                event["observed_at"]
            ).astimezone(tz).isoformat(timespec="minutes")
        return json.dumps(events, ensure_ascii=False)

    @tool
    def list_alerts() -> str:
        """List alerts (with evidence and recommendations) produced by the rule engine."""
        alerts = index.query_alerts()
        tz = ZoneInfo(index.property_timezone)
        for alert in alerts:
            alert["created_at_local"] = datetime.fromisoformat(
                alert["created_at"]
            ).astimezone(tz).isoformat(timespec="minutes")
        return json.dumps(alerts, ensure_ascii=False)

    return create_agent(
        model=chat_model or ChatOllama(model=model, temperature=0),
        tools=[search_events, list_alerts],
        system_prompt=(
            "You are a property security analyst. Answer only from tool results. "
            "Use search_events for observations and list_alerts for alerts. "
            "Do not identify people or infer identity from appearance. "
            "State when the index has no supporting evidence. "
            "You may summarize evidence but never create or change alerts."
        ),
        checkpointer=InMemorySaver(),
    )


def ask_security_agent(agent: Any, question: str, thread_id: str = "demo") -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": thread_id}},
    )
    messages = result.get("messages", [])
    if not messages:
        raise RuntimeError("LangChain agent returned no messages")
    answer = messages[-1].content
    if not isinstance(answer, str):
        raise RuntimeError("LangChain agent returned a non-text final response")
    return answer
