import uuid

from fastapi import APIRouter, status

from app.api.deps import DbSession
from app.api.schemas import ConversationCreate, ConversationOut, MessageOut
from app.services import conversations as svc

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(db: DbSession, body: ConversationCreate | None = None) -> ConversationOut:
    conversation = svc.create_conversation(db, body.title if body else None)
    return ConversationOut.model_validate(conversation)


@router.get("", response_model=list[ConversationOut])
def list_conversations(db: DbSession) -> list[ConversationOut]:
    return [ConversationOut.model_validate(c) for c in svc.list_conversations(db)]


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: uuid.UUID, db: DbSession) -> ConversationOut:
    return ConversationOut.model_validate(svc.get_conversation(db, conversation_id))


@router.get("/{conversation_id}/messages", response_model=list[MessageOut])
def list_messages(conversation_id: uuid.UUID, db: DbSession) -> list[MessageOut]:
    return [MessageOut.model_validate(m) for m in svc.list_messages(db, conversation_id)]
