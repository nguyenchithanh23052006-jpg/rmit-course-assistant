"""The RAG pipeline for one question, plus saving chat history.

Split in two on purpose:
- generate_answer(): retrieve + prompt + LLM. Writes nothing to the database,
  so the Phase 5 evaluation script can call it thousands of times safely.
- conversation/message helpers: used by the /chat endpoint to save history.
"""

from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb

from app import embeddings, prompts, retrieval
from app.llm import LLMClient
from app.models import Source


class ConversationNotFound(Exception):
    """The conversation doesn't exist or belongs to another user."""


@dataclass
class Answer:
    text: str
    sources: list[Source]                       # chunks the answer cites
    retrieved: list[retrieval.RetrievedChunk]   # all top-k chunks (for evaluation)


def generate_answer(
    conn: psycopg.Connection, llm: LLMClient, question: str, user_id: int, top_k: int
) -> Answer:
    """Answer one question from the user's documents (no database writes)."""
    # 1. Retrieve: embed the question, find the closest chunks with SQL.
    query_vector = embeddings.embed_query(question)
    chunks = retrieval.search(conn, query_vector, user_id, top_k)

    # No documents at all: answer directly, don't spend an LLM call.
    if not chunks:
        return Answer(text=prompts.NO_DOCUMENTS, sources=[], retrieved=[])

    # 2. Augment: put the chunks into the prompt.
    user_prompt = prompts.build_user_prompt(question, chunks)

    # 3. Generate: the LLM writes an answer with [file, p.X] citations.
    text = llm.generate(prompts.SYSTEM_PROMPT, user_prompt)

    sources = prompts.extract_cited_sources(text, chunks)
    return Answer(text=text, sources=sources, retrieved=chunks)


def check_conversation(conn: psycopg.Connection, conversation_id: int, user_id: int) -> None:
    """Raise ConversationNotFound unless the conversation exists and is the user's."""
    row = conn.execute(
        "SELECT 1 FROM conversations WHERE id = %s AND user_id = %s",
        (conversation_id, user_id),
    ).fetchone()
    if row is None:
        raise ConversationNotFound(conversation_id)


def create_conversation(conn: psycopg.Connection, user_id: int) -> int:
    """Start a new conversation and return its id."""
    row = conn.execute(
        "INSERT INTO conversations (user_id) VALUES (%s) RETURNING id", (user_id,)
    ).fetchone()
    return row["id"]


def save_message(
    conn: psycopg.Connection,
    conversation_id: int,
    role: str,
    content: str,
    sources: list[Source] | None = None,
) -> int:
    """Insert one chat message and return its id."""
    # Jsonb() tells psycopg to send this Python list as a JSONB value.
    sources_json = Jsonb([s.model_dump() for s in sources or []])
    row = conn.execute(
        """
        INSERT INTO messages (conversation_id, role, content, sources)
        VALUES (%s, %s, %s, %s)
        RETURNING id
        """,
        (conversation_id, role, content, sources_json),
    ).fetchone()
    return row["id"]
