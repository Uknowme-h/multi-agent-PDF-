import logging
import uuid
from dataclasses import dataclass

from langsmith import traceable
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import NotFoundError
from app.db.models import Chunk, Document, DocumentVersion
from app.llm.provider import embed_documents
from app.services import storage
from app.services.chunking import TextChunk, chunk_pages
from app.services.conversations import get_conversation
from app.services.pdf_validation import PageText, validate_and_extract

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    document: Document
    chunk_count: int
    duplicate: bool = False


@traceable(
    name="ingest_pdf",
    # Never send raw PDF bytes to the tracing backend.
    process_inputs=lambda i: {"filename": i["filename"], "size_bytes": len(i["data"])},
    process_outputs=lambda r: {
        "document_id": str(r.document.id),
        "pages": r.document.page_count,
        "chunks": r.chunk_count,
        "duplicate": r.duplicate,
        "security_flags": r.document.security_flags,
    },
)
def ingest_pdf(db: Session, conversation_id: uuid.UUID, filename: str, data: bytes) -> IngestResult:
    """Validate, embed and store an uploaded PDF as version 1 of a new document."""
    get_conversation(db, conversation_id)
    extracted = validate_and_extract(data, filename, get_settings())

    existing = db.scalar(
        select(Document).where(
            Document.conversation_id == conversation_id, Document.sha256 == extracted.sha256
        )
    )
    if existing is not None:
        return IngestResult(document=existing, chunk_count=0, duplicate=True)

    # Embed first: if the provider fails, nothing has been written yet.
    chunks = chunk_pages(extracted.pages)
    vectors = embed_documents([c.text for c in chunks])

    document = Document(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        filename=filename,
        sha256=extracted.sha256,
        page_count=extracted.page_count,
        security_flags=extracted.flags,
    )
    path = storage.write_version(document.id, 1, data)
    try:
        version = DocumentVersion(
            document=document,
            version=1,
            path=str(path),
            page_count=extracted.page_count,
            operations=[],
        )
        _add_chunks(version, chunks, vectors)
        db.add(document)
        db.commit()
    except Exception:
        db.rollback()
        path.unlink(missing_ok=True)
        raise
    logger.info("Ingested %s (%d pages, %d chunks)", filename, extracted.page_count, len(chunks))
    return IngestResult(document=document, chunk_count=len(chunks))


def index_pages(version: DocumentVersion, pages: list[PageText]) -> int:
    """Chunk + embed pages onto a (new) version. Caller commits."""
    chunks = chunk_pages(pages)
    _add_chunks(version, chunks, embed_documents([c.text for c in chunks]))
    return len(chunks)


def _add_chunks(
    version: DocumentVersion, chunks: list[TextChunk], vectors: list[list[float]]
) -> None:
    version.chunks = [
        Chunk(page=c.page, chunk_index=c.index, text=c.text, embedding=v)
        for c, v in zip(chunks, vectors, strict=True)
    ]


def list_documents(db: Session, conversation_id: uuid.UUID) -> list[Document]:
    get_conversation(db, conversation_id)
    stmt = (
        select(Document)
        .where(Document.conversation_id == conversation_id)
        .order_by(Document.created_at)
    )
    return list(db.scalars(stmt))


def get_document(db: Session, document_id: uuid.UUID) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return document


def get_version(db: Session, document_id: uuid.UUID, version: int) -> DocumentVersion:
    found = db.scalar(
        select(DocumentVersion).where(
            DocumentVersion.document_id == document_id, DocumentVersion.version == version
        )
    )
    if found is None:
        raise NotFoundError(f"Version {version} of document {document_id} not found.")
    return found
