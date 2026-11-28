"""Fallback agent for greetings, capability questions and clarifications."""

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage

from app.agents.common import conversation_uuid, describe_documents, guarded, recent_history
from app.agents.state import AgentState
from app.db.session import SessionLocal
from app.llm.provider import get_chat_model, llm_call

DESCRIPTION = "Greetings, small talk, questions about what the assistant can do, unclear requests."

PROMPT = """You are a helpful assistant inside a PDF tool. Users can:
- upload PDF files (with the upload button),
- ask questions about their documents and get answers with page citations,
- ask for edits such as replacing text, redacting text, or removing pages
  (the original file is always kept; edits create a new downloadable version).

Documents in this conversation:
{documents}

Reply briefly and helpfully. If the request is ambiguous, ask one clarifying question.
You cannot see document contents here, so never invent what a document says."""


@guarded("respond")
def respond_agent(state: AgentState) -> dict[str, Any]:
    with SessionLocal() as db:
        documents = describe_documents(db, conversation_uuid(state))
    with llm_call("replying"):
        reply = get_chat_model().invoke(
            [SystemMessage(PROMPT.format(documents=documents)), *recent_history(state)]
        )
    return {"messages": [AIMessage(content=reply.text, name="respond")]}
