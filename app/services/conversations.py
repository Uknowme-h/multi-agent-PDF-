import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.db.models import Conversation, Message


def create_conversation(db: Session, title: str | None = None) -> Conversation:
    conversation = Conversation(title=title or "New conversation")
    db.add(conversation)
    db.commit()
    return conversation


def list_conversations(db: Session) -> list[Conversation]:
    return list(db.scalars(select(Conversation).order_by(Conversation.created_at.desc())))


def get_conversation(db: Session, conversation_id: uuid.UUID) -> Conversation:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise NotFoundError(f"Conversation {conversation_id} not found.")
    return conversation


def list_messages(db: Session, conversation_id: uuid.UUID) -> list[Message]:
    get_conversation(db, conversation_id)
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )
    return list(db.scalars(stmt))


def add_message(
    db: Session,
    conversation_id: uuid.UUID,
    role: str,
    content: str,
    *,
    agent: str | None = None,
    meta: dict[str, Any] | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        agent=agent,
        content=content,
        meta=meta or {},
    )
    db.add(message)
    db.commit()
    return message
