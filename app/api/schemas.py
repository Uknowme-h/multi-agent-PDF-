import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationOut(ORMModel):
    id: uuid.UUID
    title: str
    created_at: datetime


class MessageOut(ORMModel):
    id: uuid.UUID
    role: str
    agent: str | None
    content: str
    metadata: dict[str, Any] = Field(validation_alias="meta")
    created_at: datetime
