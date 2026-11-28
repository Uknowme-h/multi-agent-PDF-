import uuid
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from app.api.deps import DbSession
from app.api.schemas import DocumentOut
from app.core.errors import NotFoundError
from app.services import documents as svc

router = APIRouter(tags=["documents"])


@router.get("/conversations/{conversation_id}/documents", response_model=list[DocumentOut])
def list_documents(conversation_id: uuid.UUID, db: DbSession) -> list[DocumentOut]:
    return [DocumentOut.model_validate(d) for d in svc.list_documents(db, conversation_id)]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, db: DbSession) -> DocumentOut:
    return DocumentOut.model_validate(svc.get_document(db, document_id))


@router.get("/documents/{document_id}/versions/{version}/download")
def download_version(document_id: uuid.UUID, version: int, db: DbSession) -> FileResponse:
    document = svc.get_document(db, document_id)
    found = svc.get_version(db, document_id, version)
    path = Path(found.path)
    if not path.is_file():
        raise NotFoundError("The file for this version is missing from storage.")
    stem = Path(document.filename).stem
    name = f"{stem}.pdf" if version == 1 else f"{stem}_v{version}.pdf"
    return FileResponse(path, media_type="application/pdf", filename=name)
