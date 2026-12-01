"""FastAPI entry point.

Run locally:  uvicorn app.main:app --reload
Then open:    http://localhost:8000/docs

Phase 1 status:
- /health, GET /documents and GET /stats work (pure SQL).
- The other endpoints exist but return 501 Not Implemented until later phases.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, status

from app import db
from app.config import get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    ConversationOut,
    DocumentOut,
    FeedbackRequest,
    HealthResponse,
    StatsResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it runs at shutdown."""
    db.open_pool(get_settings().database_url)
    yield
    db.close_pool()


app = FastAPI(title="RMIT Course Assistant", version="0.1.0", lifespan=lifespan)

# Type alias so every endpoint can just say `conn: DbConn`.
DbConn = Annotated[psycopg.Connection, Depends(db.get_db)]


def _not_implemented(phase: int) -> HTTPException:
    """Helper for endpoints we haven't built yet."""
    return HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Coming in Phase {phase}.",
    )


# Note: endpoints are plain `def`, not `async def`. psycopg here is synchronous,
# and FastAPI runs sync endpoints in a thread pool so they don't block each other.


@app.get("/health", response_model=HealthResponse)
def health(conn: DbConn) -> HealthResponse:
    """Check that the database is reachable and pgvector is installed."""
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return HealthResponse(status="ok", pgvector_version=row["extversion"] if row else None)


# ---------------------------------------------------------------- Documents
@app.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document() -> DocumentOut:
    """Upload a PDF, chunk it, embed it, store it. (Phase 2)"""
    raise _not_implemented(2)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(conn: DbConn) -> list[DocumentOut]:
    """List the current user's documents, newest first."""
    rows = conn.execute(
        """
        SELECT id, filename, num_pages, uploaded_at
        FROM documents
        WHERE user_id = %s
        ORDER BY uploaded_at DESC
        """,
        # %s is a parameter placeholder: psycopg sends the value separately,
        # so it can never be interpreted as SQL (prevents SQL injection).
        (get_settings().demo_user_id,),
    ).fetchall()
    return [DocumentOut(**row) for row in rows]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int) -> None:
    """Delete a document and (via ON DELETE CASCADE) its chunks. (Phase 2)"""
    raise _not_implemented(2)


# ---------------------------------------------------------------- Chat
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question from the uploaded documents, with citations. (Phase 3)"""
    raise _not_implemented(3)


@app.get("/conversations/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: int) -> ConversationOut:
    """Return a conversation and all its messages. (Phase 4)"""
    raise _not_implemented(4)


# ---------------------------------------------------------------- Feedback
@app.post("/feedback", status_code=status.HTTP_204_NO_CONTENT)
def give_feedback(request: FeedbackRequest) -> None:
    """Thumbs up/down on an assistant answer. (Phase 4)"""
    raise _not_implemented(4)


# ---------------------------------------------------------------- Stats
@app.get("/stats", response_model=StatsResponse)
def stats(conn: DbConn) -> StatsResponse:
    """Usage numbers computed with plain SQL aggregates."""
    row = conn.execute(
        """
        SELECT
            (SELECT count(*) FROM documents)                     AS num_documents,
            (SELECT count(*) FROM messages WHERE role = 'user')  AS questions_asked,
            -- (rating = 1)::int turns true/false into 1/0, so AVG = share of thumbs-up.
            -- AVG over zero rows is NULL, which becomes None in Python.
            (SELECT round(100.0 * avg((rating = 1)::int), 1)
             FROM feedback)                                      AS positive_feedback_pct
        """
    ).fetchone()
    return StatsResponse(**row)
