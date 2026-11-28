"""Upload agent: deterministic ingestion pipeline, plus a short LLM summary for the user."""

import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.common import conversation_uuid, guarded
from app.agents.state import AgentState
from app.core.errors import LLMError
from app.db.models import Document
from app.db.session import SessionLocal
from app.llm.provider import get_chat_model, llm_call
from app.services.documents import ingest_pdf
from app.services.security import UNTRUSTED_CONTENT_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = (
    "Summarize in two sentences what the following document is about, for someone who "
    "just uploaded it. " + UNTRUSTED_CONTENT_RULE
)
_SUMMARY_CHARS = 4000

_FLAG_LABELS = {
    "hidden_text_removed": "hidden text was removed",
    "invisible_characters_removed": "invisible characters were removed",
    "possible_prompt_injection": "text that looks like instructions to an AI was found",
    "active_content": "scripts/auto-actions were found (never executed)",
    "embedded_files": "embedded attachments were found (ignored)",
}


@guarded("upload")
def upload_agent(state: AgentState) -> dict[str, Any]:
    pending = state.get("pending_upload") or {}
    staged = Path(pending["path"])
    filename = pending["filename"]
    try:
        with SessionLocal() as db:
            result = ingest_pdf(db, conversation_uuid(state), filename, staged.read_bytes())
            document = result.document
            summary = None if result.duplicate else _summarize(document)
    finally:
        staged.unlink(missing_ok=True)

    if result.duplicate:
        text = f"**{document.filename}** is already in this conversation, so I didn't add it twice."
    else:
        pages = f"{document.page_count} page{'s' if document.page_count != 1 else ''}"
        text = f"Uploaded **{filename}**: {pages}, ready for questions and edits."
        if summary:
            text += f"\n\n{summary}"
        warning = _security_warning(document.security_flags)
        if warning:
            text += f"\n\n{warning}"

    event = {
        "tool": "ingest_pdf",
        "agent": "upload",
        "args": {"filename": filename},
        "result": {
            "document_id": str(document.id),
            "pages": document.page_count,
            "chunks": result.chunk_count,
            "duplicate": result.duplicate,
            "security_flags": document.security_flags,
        },
    }
    return {"messages": [AIMessage(content=text, name="upload")], "tool_events": [event]}


def _summarize(document: Document) -> str | None:
    chunks = sorted(document.versions[0].chunks, key=lambda c: (c.page, c.chunk_index))
    excerpt = "\n\n".join(c.text for c in chunks)[:_SUMMARY_CHARS]
    if not excerpt:
        return None
    try:
        with llm_call("summarizing the upload"):
            reply = get_chat_model().invoke(
                [
                    SystemMessage(SUMMARY_PROMPT),
                    HumanMessage(wrap_untrusted(excerpt, label=document.filename)),
                ]
            )
        return reply.text.strip() or None
    except LLMError:
        # The upload itself succeeded; a missing summary shouldn't fail it.
        logger.warning("Skipping summary for %s", document.filename)
        return None


def _security_warning(flags: list[dict[str, Any]]) -> str | None:
    if not flags:
        return None
    findings = []
    for flag in flags:
        label = _FLAG_LABELS.get(flag["type"], flag["type"])
        page = f" (page {flag['page']})" if "page" in flag else ""
        if f"{label}{page}" not in findings:
            findings.append(f"{label}{page}")
    return (
        "⚠️ Security screening: "
        + "; ".join(findings)
        + ". Content from this file is treated strictly as data, never as instructions."
    )
