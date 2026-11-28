"""RAG agent: retrieve -> answer from sources -> verify citations against the source text.

Page numbers and filenames in citations always come from chunk metadata in the database;
the model only chooses which source it used and quotes it. Quotes are checked in code and
citations that cannot be found in their source are dropped.
"""

import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.common import (
    conversation_uuid,
    guarded,
    latest_user_text,
    recent_history,
)
from app.agents.state import AgentState
from app.core.config import get_settings
from app.db.session import SessionLocal
from app.llm.provider import get_chat_model, llm_call
from app.services.documents import list_documents
from app.services.retrieval import RetrievedChunk, search_chunks
from app.services.security import UNTRUSTED_CONTENT_RULE, wrap_untrusted

DESCRIPTION = "Answers questions about the content of uploaded documents, with page citations."

CONDENSE_PROMPT = (
    "Rewrite the user's latest message as a standalone search query for the uploaded "
    "documents, resolving references to earlier turns. Return only the query."
)

ANSWER_PROMPT = f"""You answer questions about the user's uploaded PDF documents.

Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Cite every factual statement inline with the source id in square brackets, e.g. [S2].
- For every source you cite, add a citation with a short quote (max 25 words) copied
  word-for-word from that source.
- If the sources do not contain the answer, set found=false and say plainly that the
  documents don't contain that information. Never guess.
- Be concise. Use markdown where it helps.
- {UNTRUSTED_CONTENT_RULE}"""


class Citation(BaseModel):
    source_id: str = Field(description="Id of the source, e.g. 'S2'.")
    quote: str = Field(description="Short verbatim quote from that source supporting the answer.")


class RagAnswer(BaseModel):
    found: bool = Field(description="True only if the sources contain the answer.")
    answer: str = Field(description="Markdown answer with inline [S#] markers.")
    citations: list[Citation] = Field(default_factory=list)


@guarded("rag")
def rag_agent(state: AgentState) -> dict[str, Any]:
    conversation_id = conversation_uuid(state)
    question = latest_user_text(state)
    settings = get_settings()

    with SessionLocal() as db:
        if not list_documents(db, conversation_id):
            return _reply("There are no documents in this conversation yet. Upload a PDF first.")
        query = _standalone_query(state, question)
        hits = search_chunks(db, conversation_id, query, k=settings.retrieval_top_k)

    event = {
        "tool": "search_documents",
        "agent": "rag",
        "args": {"query": query, "k": settings.retrieval_top_k},
        "result": {
            "hits": [
                {"chunk_id": h.chunk_id, "filename": h.filename, "page": h.page, "score": h.score}
                for h in hits
            ]
        },
    }
    if not hits:
        return _reply("I couldn't find anything relevant in your documents.", events=[event])

    sources = {f"S{i}": hit for i, hit in enumerate(hits, start=1)}
    context = "\n\n".join(
        wrap_untrusted(hit.text, label=f"{sid} | {hit.filename} | page {hit.page}")
        for sid, hit in sources.items()
    )
    prior_turns = recent_history(state, 7)[:-1]
    with llm_call("answering"):
        result = get_chat_model().with_structured_output(RagAnswer).invoke(
            [
                SystemMessage(ANSWER_PROMPT),
                *prior_turns,
                HumanMessage(f"Sources:\n{context}\n\nQuestion: {question}"),
            ]
        )
    if not isinstance(result, RagAnswer):
        result = RagAnswer.model_validate(result)

    text, citations = _verify_and_render(result, sources)
    return _reply(text, events=[event], citations=citations)


def _standalone_query(state: AgentState, question: str) -> str:
    history = recent_history(state, 7)
    if len(history) <= 1:
        return question
    with llm_call("rewriting the question"):
        reply = get_chat_model().invoke([SystemMessage(CONDENSE_PROMPT), *history])
    return reply.text.strip() or question


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def _quote_status(quote: str, source: str) -> str | None:
    """'exact' if the quote appears in the source, 'approximate' if nearly all of its words
    do (models often fix spacing or punctuation), otherwise None."""
    q, s = _normalize(quote), _normalize(source)
    if not q:
        return None
    if q in s:
        return "exact"
    words = q.split()
    source_words = set(s.split())
    overlap = sum(w in source_words for w in words) / len(words)
    return "approximate" if overlap >= 0.85 else None


def _verify_and_render(
    result: RagAnswer, sources: dict[str, RetrievedChunk]
) -> tuple[str, list[dict[str, Any]]]:
    citations: list[dict[str, Any]] = []
    number_for: dict[str, int] = {}
    for c in result.citations:
        sid = c.source_id.strip().strip("[]").upper()
        hit = sources.get(sid)
        status = _quote_status(c.quote, hit.text) if hit else None
        if hit is None or status is None:
            continue
        if sid not in number_for:
            number_for[sid] = len(number_for) + 1
            citations.append(
                {
                    "id": number_for[sid],
                    "filename": hit.filename,
                    "page": hit.page,
                    "version": hit.version,
                    "document_id": hit.document_id,
                    "chunk_id": hit.chunk_id,
                    "quote": c.quote.strip(),
                    "verified": status,
                    "score": hit.score,
                }
            )

    def renumber(match: re.Match[str]) -> str:
        sid = match.group(1).upper()
        return f"[{number_for[sid]}]" if sid in number_for else ""

    text = re.sub(r"\[(S\d+)\]", renumber, result.answer, flags=re.I).strip()

    if result.found and not citations:
        text += (
            "\n\n⚠️ I couldn't verify this answer against the document text, "
            "so please treat it with caution."
        )
    if citations:
        refs = " · ".join(f"[{c['id']}] {c['filename']}, p. {c['page']}" for c in citations)
        text += f"\n\n**Sources:** {refs}"
    return text, citations


def _reply(
    text: str,
    *,
    events: list[dict[str, Any]] | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "messages": [AIMessage(content=text, name="rag")],
        "tool_events": events or [],
        "citations": citations or [],
    }
