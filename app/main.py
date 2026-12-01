"""FastAPI entry point.

Run locally:  uvicorn app.main:app --reload
Then open:    http://localhost:8000/docs

Status:
- Phase 1: /health, GET /stats
- Phase 2: POST /documents, GET /documents, DELETE /documents/{id}
- Phase 3: POST /chat
- Phase 4: GET /conversations, GET /conversations/{id}, POST /feedback
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, RedirectResponse

from app import chat as chat_service
from app import db, embeddings, ingest, llm
from app.config import get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    ConversationOut,
    ConversationSummary,
    DocumentOut,
    FeedbackRequest,
    HealthResponse,
    StatsResponse,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs at startup, code after it runs at shutdown."""
    settings = get_settings()
    db.apply_schema(settings.database_url)  # must run before the pool opens
    db.open_pool(settings.database_url)
    # Prepare embeddings now, so the first upload isn't slow and a config
    # mistake (wrong model name, missing key) fails at startup, not on a
    # user's request. For "local" this loads the model; for "gemini" it
    # only creates the API client.
    embeddings.get_embedder()
    embeddings.get_tokenizer()
    logger.info("Embeddings: %s", embeddings.model_id())
    yield
    db.close_pool()


app = FastAPI(title="RMIT Course Assistant", version="0.1.0", lifespan=lifespan)

# Type alias so every endpoint can just say `conn: DbConn`.
DbConn = Annotated[psycopg.Connection, Depends(db.get_db)]


def get_llm_client() -> llm.LLMClient:
    """Dependency for the LLM. Tests replace it with a fake via
    `app.dependency_overrides`, so they never call the real API."""
    return llm.get_llm()


LLM = Annotated[llm.LLMClient, Depends(get_llm_client)]


@app.exception_handler(llm.LLMError)
@app.exception_handler(embeddings.EmbeddingError)
def handle_external_service_error(request: Request, exc: Exception) -> JSONResponse:
    """LLM or embedding-API failures, from any endpoint, become a clear 503.

    503 Service Unavailable = "our side is fine, but a service we depend on
    isn't working right now; try again later".
    """
    logger.warning("External service error: %s", exc)
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})


# Note: endpoints are plain `def`, not `async def`. psycopg here is synchronous,
# and FastAPI runs sync endpoints in a thread pool so they don't block each other.


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Opening the API's bare URL in a browser used to show {"detail":"Not Found"},
    which looks broken. Send visitors to the interactive API docs instead."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health(conn: DbConn) -> HealthResponse:
    """Check that the database is reachable and pgvector is installed."""
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return HealthResponse(status="ok", pgvector_version=row["extversion"] if row else None)


# ---------------------------------------------------------------- Documents
@app.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(conn: DbConn, file: UploadFile) -> DocumentOut:
    """Upload a PDF: extract text per page, chunk, embed, and store it."""
    settings = get_settings()

    raw_name = file.filename or "upload.pdf"
    if not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only .pdf files are accepted.")
    # Never trust client filenames: drop paths and odd characters (see safe_filename).
    filename = ingest.safe_filename(raw_name)

    # Read at most limit+1 bytes: if we got more than the limit, it's too big.
    # (Reading the whole file first could use unlimited memory.)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {settings.max_upload_mb} MB.",
        )

    try:
        doc = ingest.ingest_pdf(
            conn,
            user_id=settings.demo_user_id,
            filename=filename,
            data=data,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
    except ingest.DuplicateDocument as exc:
        # 409 Conflict = "this clashes with something that already exists".
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ingest.IngestError as exc:
        # 422 = "I understood the request, but this file can't be processed."
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return DocumentOut(**doc)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(conn: DbConn) -> list[DocumentOut]:
    """List the current user's documents with their chunk counts, newest first."""
    rows = conn.execute(
        """
        SELECT d.id, d.filename, d.num_pages, d.uploaded_at,
               count(c.id) AS num_chunks,
               d.embedding_model = %s AS searchable  -- made with the active model?
        FROM documents d
        LEFT JOIN chunks c ON c.document_id = d.id   -- LEFT: keep docs with 0 chunks
        WHERE d.user_id = %s
        GROUP BY d.id
        ORDER BY d.uploaded_at DESC
        """,
        # %s is a parameter placeholder: psycopg sends the value separately,
        # so it can never be interpreted as SQL (prevents SQL injection).
        (embeddings.model_id(), get_settings().demo_user_id),
    ).fetchall()
    return [DocumentOut(**row) for row in rows]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(conn: DbConn, document_id: int) -> None:
    """Delete a document; ON DELETE CASCADE removes its chunks too."""
    deleted = conn.execute(
        # The user_id check stops one user from deleting another user's file.
        "DELETE FROM documents WHERE id = %s AND user_id = %s RETURNING id",
        (document_id, get_settings().demo_user_id),
    ).fetchone()
    if deleted is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")


# ---------------------------------------------------------------- Chat
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, conn: DbConn, llm_client: LLM) -> ChatResponse:
    """Answer a question from the uploaded documents, with citations.

    Everything runs in one transaction: if the LLM fails, the new
    conversation and the question are rolled back too, so the history
    never contains a question without an answer.
    """
    settings = get_settings()
    user_id = settings.demo_user_id

    # 1. Check the conversation first: a cheap 404 before an expensive LLM call.
    if request.conversation_id is not None:
        try:
            chat_service.check_conversation(conn, request.conversation_id, user_id)
        except chat_service.ConversationNotFound:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")

    # 2. Retrieve + generate (may raise LLMError -> 503 via the handler above).
    history = (
        chat_service.recent_history(conn, request.conversation_id)
        if request.conversation_id is not None else []
    )
    answer = chat_service.generate_answer(
        conn, llm_client, request.question, user_id, settings.top_k, history
    )

    # 3. Save the question and the answer.
    conversation_id = request.conversation_id or chat_service.create_conversation(conn, user_id)
    chat_service.save_message(conn, conversation_id, "user", request.question)
    message_id = chat_service.save_message(
        conn, conversation_id, "assistant", answer.text, answer.sources
    )

    return ChatResponse(
        conversation_id=conversation_id,
        message_id=message_id,
        answer=answer.text,
        sources=answer.sources,
    )


@app.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(conn: DbConn) -> list[ConversationSummary]:
    """The current user's conversations, newest first (for the sidebar)."""
    rows = chat_service.list_conversations(conn, get_settings().demo_user_id)
    return [ConversationSummary(**row) for row in rows]


@app.get("/conversations/{conversation_id}", response_model=ConversationOut)
def get_conversation(conn: DbConn, conversation_id: int) -> ConversationOut:
    """Return a conversation and all its messages, with any feedback given."""
    try:
        data = chat_service.get_conversation(conn, conversation_id, get_settings().demo_user_id)
    except chat_service.ConversationNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")
    # Pydantic validates the nested dicts (messages, sources) into models.
    return ConversationOut.model_validate(data)


@app.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conn: DbConn, conversation_id: int) -> None:
    """Delete a conversation; ON DELETE CASCADE removes its messages and feedback."""
    deleted = conn.execute(
        "DELETE FROM conversations WHERE id = %s AND user_id = %s RETURNING id",
        (conversation_id, get_settings().demo_user_id),
    ).fetchone()
    if deleted is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")


# ---------------------------------------------------------------- Feedback
@app.post("/feedback", status_code=status.HTTP_204_NO_CONTENT)
def give_feedback(conn: DbConn, request: FeedbackRequest) -> None:
    """Thumbs up (1) / down (-1) on an assistant answer. Sending again updates it."""
    try:
        chat_service.save_feedback(
            conn, request.message_id, get_settings().demo_user_id, request.rating, request.comment
        )
    except chat_service.MessageNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Message not found.")
    except chat_service.NotAnAnswer:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Feedback can only be given on assistant answers."
        )


@app.delete("/feedback/{message_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_feedback(conn: DbConn, message_id: int) -> None:
    """Remove the rating on an answer (the user clicked the same thumb again)."""
    if not chat_service.delete_feedback(conn, message_id, get_settings().demo_user_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No feedback on this message.")


# ---------------------------------------------------------------- Stats
@app.get("/stats", response_model=StatsResponse)
def stats(conn: DbConn) -> StatsResponse:
    """Usage numbers for the current user, computed with plain SQL aggregates."""
    row = conn.execute(
        """
        SELECT
            (SELECT count(*) FROM documents WHERE user_id = %(user)s) AS num_documents,
            (SELECT count(*)
             FROM messages m JOIN conversations c ON c.id = m.conversation_id
             WHERE c.user_id = %(user)s AND m.role = 'user')      AS questions_asked,
            -- (rating = 1)::int turns true/false into 1/0, so AVG = share of thumbs-up.
            -- AVG over zero rows is NULL, which becomes None in Python.
            (SELECT round(100.0 * avg((f.rating = 1)::int), 1)
             FROM feedback f
             JOIN messages m ON m.id = f.message_id
             JOIN conversations c ON c.id = m.conversation_id
             WHERE c.user_id = %(user)s)                          AS positive_feedback_pct
        """,
        {"user": get_settings().demo_user_id},
    ).fetchone()
    return StatsResponse(**row)
