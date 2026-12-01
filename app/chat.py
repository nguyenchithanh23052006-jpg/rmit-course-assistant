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
from app.llm import LLMClient, LLMError
from app.models import Source


class ConversationNotFound(Exception):
    """The conversation doesn't exist or belongs to another user."""


class MessageNotFound(Exception):
    """The message doesn't exist or belongs to another user."""


class NotAnAnswer(Exception):
    """Feedback was sent for a user message instead of an assistant answer."""


@dataclass
class Answer:
    text: str
    sources: list[Source]                       # chunks the answer cites
    retrieved: list[retrieval.RetrievedChunk]   # all top-k chunks (for evaluation)


def generate_answer(
    conn: psycopg.Connection,
    llm: LLMClient,
    question: str,
    user_id: int,
    top_k: int,
    history: list[dict] | None = None,
) -> Answer:
    """Answer one question from the user's documents (no database writes).

    Args:
        history: earlier messages of the conversation ({"role", "content"}),
            oldest first, so follow-ups like "tell me more about that" work.
    """
    # 0. Rewrite: a follow-up ("what about the second one?") or a non-English
    #    question becomes a standalone English question (one small LLM call).
    standalone = None
    if history or looks_non_english(question):
        standalone = rewrite_question(llm, question, history or [])
        if standalone and standalone.lower() == question.lower():
            standalone = None

    # 1. Retrieve: search with the original AND the rewritten question, then
    #    merge the two result lists by taking turns.
    queries = [question] + ([standalone] if standalone else [])
    result_lists = [
        retrieval.search(conn, embeddings.embed_query(q), user_id, top_k) for q in queries
    ]
    chunks = retrieval.interleave(result_lists, top_k)

    # No documents at all: answer directly, don't spend an LLM call.
    if not chunks:
        return Answer(text=prompts.NO_DOCUMENTS, sources=[], retrieved=[])

    # 2. Augment: put the chunks into the prompt.
    user_prompt = prompts.build_user_prompt(standalone or question, chunks,
                                            original=question if standalone else None)

    # 3. Generate: the LLM writes an answer with [file, p.X] citations.
    text = llm.generate(prompts.SYSTEM_PROMPT, user_prompt)

    sources = prompts.extract_cited_sources(text, chunks)
    return Answer(text=text, sources=sources, retrieved=chunks)


# ------------------------------------------- follow-ups and other languages
# Why rewrite? Retrieval only sees the text it is given:
# - "Tell me more about that." contains no keywords, so nothing relevant is
#   found (bug found by the QA tester agent).
# - The embedding model ranks pages in the SAME language as the question
#   higher: in eval/, a Vietnamese question about an English page was almost
#   never ranked first (hit@1 = 0.10).
# A standalone English version of the question fixes both.
def looks_non_english(text: str) -> bool:
    """True if the text contains letters outside plain ASCII (e.g. "ộ", "ữ").

    A cheap check with no extra API call. An English question with an
    accented name ("café") just costs one unnecessary rewrite.
    """
    return any(ch.isalpha() and not ch.isascii() for ch in text)


def rewrite_question(llm: LLMClient, question: str, history: list[dict]) -> str | None:
    """Ask the LLM for a standalone English version of the question.

    Returns None if that fails: not fatal, we still search with the original.
    """
    try:
        return llm.generate(
            prompts.REWRITE_SYSTEM_PROMPT, prompts.build_rewrite_prompt(question, history)
        ).strip() or None
    except LLMError:
        return None


def recent_history(conn: psycopg.Connection, conversation_id: int, limit: int = 4) -> list[dict]:
    """The last `limit` messages of a conversation, oldest first."""
    rows = conn.execute(
        """
        SELECT role, content FROM messages
        WHERE conversation_id = %s
        ORDER BY id DESC
        LIMIT %s
        """,
        (conversation_id, limit),
    ).fetchall()
    return list(reversed(rows))  # DESC + LIMIT gets the newest; flip to oldest-first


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


# ------------------------------------------------------------------ history
def list_conversations(conn: psycopg.Connection, user_id: int, limit: int = 50) -> list[dict]:
    """The user's conversations, newest first, titled by their first question."""
    return conn.execute(
        """
        SELECT c.id,
               c.created_at,
               -- Correlated subquery: runs once per conversation row.
               -- COALESCE handles a conversation with no messages yet.
               COALESCE(
                   (SELECT left(m.content, 60)
                    FROM messages m
                    WHERE m.conversation_id = c.id AND m.role = 'user'
                    ORDER BY m.id
                    LIMIT 1),
                   'New chat'
               ) AS title
        FROM conversations c
        WHERE c.user_id = %s
        ORDER BY c.created_at DESC
        LIMIT %s
        """,
        (user_id, limit),
    ).fetchall()


def get_conversation(conn: psycopg.Connection, conversation_id: int, user_id: int) -> dict:
    """A conversation with all its messages (and any feedback) in order.

    Raises:
        ConversationNotFound: missing or owned by another user.
    """
    conversation = conn.execute(
        "SELECT id, created_at FROM conversations WHERE id = %s AND user_id = %s",
        (conversation_id, user_id),
    ).fetchone()
    if conversation is None:
        raise ConversationNotFound(conversation_id)

    messages = conn.execute(
        """
        SELECT m.id, m.role, m.content, m.sources, m.created_at,
               f.rating               -- NULL when no feedback (LEFT JOIN)
        FROM messages m
        LEFT JOIN feedback f ON f.message_id = m.id
        WHERE m.conversation_id = %s
        ORDER BY m.id                 -- ids grow with time, and never tie
        """,
        (conversation_id,),
    ).fetchall()
    # psycopg turns the JSONB `sources` column back into Python lists/dicts.
    return {**conversation, "messages": messages}


# ----------------------------------------------------------------- feedback
def save_feedback(
    conn: psycopg.Connection, message_id: int, user_id: int, rating: int, comment: str | None
) -> None:
    """Store a thumbs up/down. Clicking again replaces the previous rating.

    Raises:
        MessageNotFound: missing or owned by another user.
        NotAnAnswer: the message is the user's own question.
    """
    row = conn.execute(
        """
        SELECT m.role
        FROM messages m
        JOIN conversations c ON c.id = m.conversation_id
        WHERE m.id = %s AND c.user_id = %s
        """,
        (message_id, user_id),
    ).fetchone()
    if row is None:
        raise MessageNotFound(message_id)
    if row["role"] != "assistant":
        raise NotAnAnswer(message_id)

    # "Upsert": INSERT, or if this message already has feedback (the UNIQUE
    # constraint fires), UPDATE that row instead. One atomic statement, so
    # two fast clicks can't create two rows.
    conn.execute(
        """
        INSERT INTO feedback (message_id, rating, comment)
        VALUES (%s, %s, %s)
        ON CONFLICT (message_id) DO UPDATE
            SET rating = EXCLUDED.rating,     -- EXCLUDED = the row we tried to insert
                comment = EXCLUDED.comment,
                created_at = now()
        """,
        (message_id, rating, comment),
    )


def delete_feedback(conn: psycopg.Connection, message_id: int, user_id: int) -> bool:
    """Remove the rating on a message (the user un-clicked the thumb).

    Returns False if there was no rating on that message for this user.
    """
    row = conn.execute(
        """
        DELETE FROM feedback f
        USING messages m, conversations c          -- Postgres' way to JOIN in a DELETE
        WHERE f.message_id = %s
          AND m.id = f.message_id
          AND c.id = m.conversation_id
          AND c.user_id = %s
        RETURNING f.id
        """,
        (message_id, user_id),
    ).fetchone()
    return row is not None
