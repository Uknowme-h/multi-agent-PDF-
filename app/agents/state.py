from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Shared state passed between all agents and checkpointed per conversation.

    `messages` is the conversation itself (user turns + final agent replies) and accumulates
    across turns. Every other field is per-turn: the chat service resets it on each invoke.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str

    # Per-turn fields
    pending_upload: dict[str, str] | None  # {"filename", "path"} of a staged upload
    route: str | None
    route_reason: str | None
    tool_events: list[dict[str, Any]]  # tool calls made this turn, persisted as tool messages
    citations: list[dict[str, Any]]
    error: dict[str, Any] | None  # {"code", "message", "status"} when an agent failed


def new_turn_input(
    conversation_id: str, message: AnyMessage, pending_upload: dict[str, str] | None = None
) -> AgentState:
    return {
        "messages": [message],
        "conversation_id": conversation_id,
        "pending_upload": pending_upload,
        "route": None,
        "route_reason": None,
        "tool_events": [],
        "citations": [],
        "error": None,
    }
