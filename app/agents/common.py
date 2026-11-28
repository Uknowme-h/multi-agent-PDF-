import logging
import uuid
from collections.abc import Callable
from functools import wraps
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage
from sqlalchemy.orm import Session

from app.agents.state import AgentState
from app.core.errors import AppError
from app.services.documents import list_documents

logger = logging.getLogger(__name__)

HISTORY_WINDOW = 10

Node = Callable[[AgentState], dict[str, Any]]


def guarded(agent: str) -> Callable[[Node], Node]:
    """Turn expected failures (bad input, LLM outage) into a reply instead of a crashed run.

    The graph always completes; the chat service reads `error` to choose the HTTP status.
    """

    def decorator(fn: Node) -> Node:
        @wraps(fn)
        def wrapper(state: AgentState) -> dict[str, Any]:
            try:
                return fn(state)
            except AppError as exc:
                logger.warning("%s agent failed: %s", agent, exc.message)
                return {
                    "messages": [AIMessage(content=exc.message, name=agent)],
                    "error": {"code": exc.code, "message": exc.message, "status": exc.status_code},
                }

        return wrapper

    return decorator


def recent_history(state: AgentState, limit: int = HISTORY_WINDOW) -> list[AnyMessage]:
    return list(state.get("messages", []))[-limit:]


def latest_user_text(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if message.type == "human":
            return str(message.content)
    return ""


def conversation_uuid(state: AgentState) -> uuid.UUID:
    return uuid.UUID(state["conversation_id"])


def describe_documents(db: Session, conversation_id: uuid.UUID) -> str:
    documents = list_documents(db, conversation_id)
    if not documents:
        return "No documents have been uploaded in this conversation yet."
    lines = []
    for doc in documents:
        latest = doc.latest_version
        edited = f", edited (latest version v{latest.version})" if latest.version > 1 else ""
        lines.append(f"- {doc.filename} ({latest.page_count} pages{edited})")
    return "\n".join(lines)
