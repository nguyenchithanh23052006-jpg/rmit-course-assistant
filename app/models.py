"""Pydantic models = the shapes of API requests and responses.

These are NOT database tables (the tables live in sql/schema.sql).
FastAPI uses these classes to validate input, serialise output, and generate
the interactive docs at /docs.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    pgvector_version: str | None


# ---------- Documents ----------
class DocumentOut(BaseModel):
    id: int
    filename: str
    num_pages: int
    num_chunks: int
    # False = indexed with a different embedding model than the active one,
    # so it's skipped by search until it's uploaded again.
    searchable: bool
    uploaded_at: datetime


# ---------- Chat ----------
class Source(BaseModel):
    """One citation shown under an answer, e.g. [COSC2123_guide.pdf, p.4]."""

    filename: str
    page: int
    chunk_id: int


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # None = start a new conversation.
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    message_id: int  # id of the assistant message (needed to send feedback)
    answer: str
    sources: list[Source]


class MessageOut(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source]
    rating: Literal[-1, 1] | None = None  # feedback already given (assistant only)
    created_at: datetime


class ConversationOut(BaseModel):
    id: int
    created_at: datetime
    messages: list[MessageOut]


class ConversationSummary(BaseModel):
    """One row in the sidebar's chat-history list."""

    id: int
    title: str  # start of the first question
    created_at: datetime


# ---------- Feedback ----------
class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal[-1, 1]  # mirrors the CHECK constraint in the database
    comment: str | None = Field(default=None, max_length=1000)


# ---------- Stats ----------
class StatsResponse(BaseModel):
    num_documents: int
    questions_asked: int
    # None when nobody has given feedback yet (avoids a misleading 0%).
    positive_feedback_pct: float | None
