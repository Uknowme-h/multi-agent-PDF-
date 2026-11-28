import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field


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


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class TurnOut(BaseModel):
    route: str | None
    messages: list[MessageOut]


class DocumentVersionOut(ORMModel):
    document_id: uuid.UUID
    version: int
    page_count: int
    operations: list[dict[str, Any]]
    created_at: datetime

    @computed_field
    @property
    def download_url(self) -> str:
        return f"/documents/{self.document_id}/versions/{self.version}/download"


class DocumentOut(ORMModel):
    id: uuid.UUID
    filename: str
    page_count: int
    security_flags: list[dict[str, Any]]
    created_at: datetime
    versions: list[DocumentVersionOut]
