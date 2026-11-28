"""Runs one conversation turn through the agent graph and persists every message."""

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage
from sqlalchemy.orm import Session

from app.agents.graph import get_graph
from app.agents.state import AgentState, new_turn_input
from app.core.config import get_settings
from app.core.errors import AppError
from app.db.models import Message
from app.services.conversations import add_message, get_conversation

_DEFAULT_TITLE = "New conversation"


@dataclass
class TurnResult:
    route: str | None
    messages: list[Message] = field(default_factory=list)
    error: dict[str, Any] | None = None

    def raise_for_error(self) -> None:
        if self.error:
            exc = AppError(self.error["message"])
            exc.code = self.error["code"]
            exc.status_code = self.error["status"]
            raise exc


def send_message(db: Session, conversation_id: uuid.UUID, content: str) -> TurnResult:
    return _run_turn(db, conversation_id, content, meta={"type": "chat"})


def upload_document(
    db: Session, conversation_id: uuid.UUID, filename: str, data: bytes
) -> TurnResult:
    get_conversation(db, conversation_id)
    # Bytes are staged on disk; only the path goes into (checkpointed) graph state.
    staged = get_settings().storage_dir / "_incoming" / f"{uuid.uuid4()}.pdf"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(data)
    try:
        return _run_turn(
            db,
            conversation_id,
            f"Uploaded {filename}",
            meta={"type": "upload", "filename": filename},
            pending_upload={"filename": filename, "path": str(staged)},
        )
    finally:
        staged.unlink(missing_ok=True)


def _run_turn(
    db: Session,
    conversation_id: uuid.UUID,
    content: str,
    *,
    meta: dict[str, Any],
    pending_upload: dict[str, str] | None = None,
) -> TurnResult:
    conversation = get_conversation(db, conversation_id)
    if conversation.title == _DEFAULT_TITLE and meta.get("type") == "chat":
        conversation.title = content[:60]
    persisted = [add_message(db, conversation_id, "user", content, meta=meta)]

    config = {
        "configurable": {"thread_id": str(conversation_id)},
        # Shown in LangSmith when tracing is enabled: filter traces by conversation.
        "run_name": f"turn:{meta.get('type', 'chat')}",
        "metadata": {"conversation_id": str(conversation_id), **meta},
        "tags": [meta.get("type", "chat")],
    }
    turn = new_turn_input(str(conversation_id), HumanMessage(content), pending_upload)
    state: AgentState = get_graph().invoke(turn, config)

    persisted += _persist_outputs(db, conversation_id, state)
    return TurnResult(route=state.get("route"), messages=persisted, error=state.get("error"))


def _persist_outputs(db: Session, conversation_id: uuid.UUID, state: AgentState) -> list[Message]:
    rows: list[Message] = []
    for event in state.get("tool_events") or []:
        rows.append(
            add_message(
                db,
                conversation_id,
                "tool",
                _describe_tool_event(event),
                agent=event.get("agent"),
                meta=event,
            )
        )

    messages = state.get("messages", [])
    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    meta = {
        "route": state.get("route"),
        "route_reason": state.get("route_reason"),
        "citations": state.get("citations") or [],
    }
    if state.get("error"):
        meta["error"] = state["error"]
    for message in messages[last_human + 1 :]:
        if message.type == "ai" and message.text:
            rows.append(
                add_message(
                    db, conversation_id, "agent", message.text, agent=message.name, meta=meta
                )
            )
    return rows


def _describe_tool_event(event: dict[str, Any]) -> str:
    args = json.dumps(event.get("args", {}), ensure_ascii=False)
    status = "error" if event.get("error") else "ok"
    return f"{event['tool']}({args}) -> {status}"
