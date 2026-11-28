import uuid
from dataclasses import dataclass
from typing import Any

from langsmith import traceable
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, aliased

from app.db.models import Chunk, Document, DocumentVersion
from app.llm.provider import embed_query


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    version: int
    page: int
    text: str
    score: float  # cosine similarity, higher is better


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {k: str(v) for k, v in inputs.items() if k in ("conversation_id", "query", "k")}


def _trace_outputs(hits: list[RetrievedChunk]) -> dict[str, Any]:
    return {
        "documents": [
            {
                "page_content": h.text,
                "metadata": {"filename": h.filename, "page": h.page, "version": h.version,
                             "score": h.score, "chunk_id": h.chunk_id},
            }
            for h in hits
        ]
    }


@traceable(
    run_type="retriever",
    name="search_documents",
    process_inputs=_trace_inputs,
    process_outputs=_trace_outputs,
)
def search_chunks(
    db: Session,
    conversation_id: uuid.UUID,
    query: str,
    *,
    k: int = 6,
    document_ids: list[uuid.UUID] | None = None,
) -> list[RetrievedChunk]:
    """Vector search over the latest version of each document in the conversation."""
    query_vector = embed_query(query)

    newer = aliased(DocumentVersion)
    latest_version = (
        select(func.max(newer.version))
        .where(newer.document_id == DocumentVersion.document_id)
        .scalar_subquery()
    )
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    stmt = (
        select(Chunk, DocumentVersion.version, Document.id, Document.filename, distance)
        .join(DocumentVersion, Chunk.document_version_id == DocumentVersion.id)
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(Document.conversation_id == conversation_id)
        .where(DocumentVersion.version == latest_version)
        .order_by(distance)
        .limit(k)
    )
    if document_ids:
        stmt = stmt.where(Document.id.in_(document_ids))

    # With filters, a plain HNSW scan can return fewer than k rows; let pgvector keep scanning.
    # SET LOCAL only lasts until the current transaction ends.
    db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    rows = db.execute(stmt).all()
    return [
        RetrievedChunk(
            chunk_id=str(chunk.id),
            document_id=str(doc_id),
            filename=filename,
            version=version,
            page=chunk.page,
            text=chunk.text,
            score=round(1 - dist, 4),
        )
        for chunk, version, doc_id, filename, dist in rows
    ]
