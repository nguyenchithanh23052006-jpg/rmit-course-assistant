"""Retrieval: find the chunks most similar to a question, using SQL.

This is the "R" in RAG. The whole search is ONE SQL query:
    ORDER BY embedding <=> query_vector LIMIT k
pgvector computes the cosine distance and the HNSW index makes it fast.
"""

from dataclasses import dataclass

import numpy as np
import psycopg

from app import embeddings


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    page_number: int
    content: str
    similarity: float  # 1 = same meaning, lower = less related


def search(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    user_id: int,
    top_k: int,
    model_id: str | None = None,
) -> list[RetrievedChunk]:
    """Return the `top_k` chunks from this user's documents closest to the query.

    Args:
        query_vector: normalised embedding of the question (embed_query()).
        model_id: only search documents embedded with this model; defaults
            to the active one. Comparing vectors from two different models
            would give meaningless similarities.
    """
    model_id = model_id or embeddings.model_id()
    # Why this setting? The HNSW index first finds the nearest chunks of ALL
    # users, THEN the WHERE clause removes other users' chunks, which can
    # leave fewer than k results. "Iterative scan" (pgvector >= 0.8) keeps
    # searching the index until k rows pass the filter.
    # SET LOCAL only lasts until the end of the current transaction.
    conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")

    rows = conn.execute(
        """
        SELECT c.id          AS chunk_id,
               c.document_id,
               d.filename,
               c.page_number,
               c.content,
               1 - (c.embedding <=> %(q)s) AS similarity  -- distance -> similarity
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.user_id = %(user_id)s
          AND d.embedding_model = %(model)s
        ORDER BY c.embedding <=> %(q)s   -- must be exactly this form to use the index
        LIMIT %(k)s
        """,
        # Named placeholders: the vector is used twice, so we name it once.
        {"q": query_vector, "user_id": user_id, "k": top_k, "model": model_id},
    ).fetchall()
    return [RetrievedChunk(**row) for row in rows]


def interleave(result_lists: list[list[RetrievedChunk]], top_k: int) -> list[RetrievedChunk]:
    """Merge several ranked lists by taking turns: 1st of each, then 2nd of each...

    Used when one question is searched twice (original + English translation).
    Taking turns guarantees each search contributes its best results, even if
    one of them has higher similarity numbers overall (scores from different
    queries aren't directly comparable). Duplicates are kept only once.
    """
    merged: list[RetrievedChunk] = []
    seen: set[int] = set()
    for rank in range(max((len(r) for r in result_lists), default=0)):
        for results in result_lists:
            if rank < len(results) and results[rank].chunk_id not in seen:
                seen.add(results[rank].chunk_id)
                merged.append(results[rank])
    return merged[:top_k]
