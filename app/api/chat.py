import uuid

from fastapi import APIRouter, UploadFile

from app.api.deps import DbSession
from app.api.schemas import ChatRequest, MessageOut, TurnOut
from app.core.config import get_settings
from app.core.errors import InvalidFileError, PayloadTooLargeError
from app.services import chat

router = APIRouter(prefix="/conversations", tags=["chat"])


def _turn_out(result: chat.TurnResult) -> TurnOut:
    # Messages (including the agent's explanation) are persisted before any error is raised,
    # so the history stays complete even when the request itself fails.
    result.raise_for_error()
    return TurnOut(
        route=result.route, messages=[MessageOut.model_validate(m) for m in result.messages]
    )


@router.post("/{conversation_id}/messages", response_model=TurnOut)
def send_message(conversation_id: uuid.UUID, body: ChatRequest, db: DbSession) -> TurnOut:
    return _turn_out(chat.send_message(db, conversation_id, body.content.strip()))


@router.post("/{conversation_id}/documents", response_model=TurnOut)
def upload_document(conversation_id: uuid.UUID, file: UploadFile, db: DbSession) -> TurnOut:
    settings = get_settings()
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"The file exceeds the {settings.max_upload_mb} MB limit.")
    filename = (file.filename or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1][:255]
    if not filename:
        raise InvalidFileError("A file name is required.")
    return _turn_out(chat.upload_document(db, conversation_id, filename, data))
