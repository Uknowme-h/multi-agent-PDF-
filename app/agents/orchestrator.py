"""Orchestrator: decides which agent handles the current turn. It routes; it never answers."""

from typing import Any, Literal

from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field, create_model

from app.agents.common import (
    Node,
    conversation_uuid,
    describe_documents,
    guarded,
    recent_history,
)
from app.agents.state import AgentState
from app.core.errors import LLMError
from app.db.session import SessionLocal
from app.llm.provider import get_chat_model, llm_call

UPLOAD_ROUTE = "upload"

PROMPT = """You are the router of a multi-agent PDF assistant. Pick the single agent that
should handle the user's latest message. Do not answer the message yourself.

Agents:
{agents}

Documents in this conversation:
{documents}

Rules:
- Questions about the content of uploaded documents go to "rag", even if phrased casually.
- Requests to change a PDF (replace/redact/remove/delete/rewrite text or pages) go to "edit".
- Greetings, questions about what you can do, and unclear requests go to "respond".
- Use the conversation history to resolve follow-ups like "and on page 3?" or "undo that".
"""


def make_orchestrator(agent_descriptions: dict[str, str]) -> Node:
    """Build the router node for the given routable agents ({name: description})."""
    names = tuple(agent_descriptions)
    route_model: type[BaseModel] = create_model(
        "Route",
        next=(Literal[names], Field(description="Agent that should handle the message.")),
        reason=(str, Field(description="One short sentence explaining the choice.")),
    )
    agents_text = "\n".join(f'- "{name}": {desc}' for name, desc in agent_descriptions.items())

    @guarded("orchestrator")
    def orchestrator(state: AgentState) -> dict[str, Any]:
        # Deterministic shortcut: a turn that carries a file is always an upload.
        if state.get("pending_upload"):
            return {"route": UPLOAD_ROUTE, "route_reason": "A file was uploaded."}
        if len(names) == 1:
            return {"route": names[0], "route_reason": "Only one agent is available."}

        with SessionLocal() as db:
            documents = describe_documents(db, conversation_uuid(state))
        prompt = PROMPT.format(agents=agents_text, documents=documents)

        with llm_call("routing"):
            router = get_chat_model().with_structured_output(route_model)
            decision = router.invoke([SystemMessage(prompt), *recent_history(state, 6)])
        if decision is None or getattr(decision, "next", None) not in names:
            raise LLMError("I couldn't work out how to handle that request. Please rephrase it.")
        return {"route": decision.next, "route_reason": decision.reason}

    return orchestrator
