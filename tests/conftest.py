"""Shared pytest fixtures.

Database tests need the Docker database running (`docker compose up -d`).
If it isn't reachable they are SKIPPED, not failed, so pure unit tests can
still run anywhere.
"""

import uuid
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.config import get_settings
from app.embeddings import EMBEDDING_DIM, embed_passages
from app.llm import LLMError
from app.main import app, get_llm_client


@pytest.fixture
def db_conn() -> Iterator[psycopg.Connection]:
    """A database connection in autocommit mode (each statement is saved at once),
    so the data is visible to the app's own connections during API tests."""
    try:
        conn = psycopg.connect(
            get_settings().database_url, autocommit=True, row_factory=dict_row, connect_timeout=3
        )
    except psycopg.OperationalError:
        pytest.skip("Database not reachable; run `docker compose up -d`")
    register_vector(conn)
    yield conn
    conn.close()


@pytest.fixture
def make_user(db_conn: psycopg.Connection) -> Iterator:
    """Factory: create throwaway users; all are deleted after the test.

    Deleting a user CASCADEs to their documents, chunks, conversations and
    messages, so one DELETE cleans up everything the test created.
    """
    created: list[int] = []

    def _make() -> int:
        email = f"test-{uuid.uuid4().hex[:8]}@example.com"
        user_id = db_conn.execute(
            "INSERT INTO users (email) VALUES (%s) RETURNING id", (email,)
        ).fetchone()["id"]
        created.append(user_id)
        return user_id

    yield _make
    db_conn.execute("DELETE FROM users WHERE id = ANY(%s)", (created,))


def add_document(
    conn: psycopg.Connection,
    user_id: int,
    filename: str,
    chunks: list[tuple[int, str, np.ndarray]],
) -> int:
    """Insert a document with (page_number, content, vector) chunks. Returns its id."""
    doc_id = conn.execute(
        "INSERT INTO documents (user_id, filename, num_pages) VALUES (%s, %s, %s) RETURNING id",
        (user_id, filename, max(page for page, _, _ in chunks)),
    ).fetchone()["id"]
    for index, (page, content, vector) in enumerate(chunks):
        conn.execute(
            """INSERT INTO chunks (document_id, page_number, chunk_index, content, embedding)
               VALUES (%s, %s, %s, %s, %s)""",
            (doc_id, page, index, content, vector),
        )
    return doc_id


def unit_vector(*weights: float) -> np.ndarray:
    """A normalised 384-dim vector whose first values are `weights`, rest 0.
    Makes similarities easy to predict: unit_vector(1) vs unit_vector(0, 1) = 0."""
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[: len(weights)] = weights
    return v / np.linalg.norm(v)


# ------------------------------------------------------------- API fixtures
class FakeLLM:
    """Returns a fixed answer and remembers the prompts it was given."""

    def __init__(self, answer: str = "", error: str | None = None) -> None:
        self.answer, self.error = answer, error
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(user_prompt)
        if self.error:
            raise LLMError(self.error)
        return self.answer


def use_llm(fake: FakeLLM) -> FakeLLM:
    """Make the API use `fake` instead of the real LLM for this test."""
    app.dependency_overrides[get_llm_client] = lambda: fake
    return fake


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:  # `with` runs startup (DB pool, model loading)
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def user_with_docs(db_conn, make_user, monkeypatch) -> int:
    """A test user with a 2-page guide, acting as the 'logged-in' user."""
    user = make_user()
    texts = [
        "The course coordinator is Dr. Jane Smith.",
        "Assignment 1 is worth 30% and is due Friday of week 6.",
    ]
    vectors = embed_passages(texts)
    add_document(db_conn, user, "guide.pdf", [(1, texts[0], vectors[0]), (2, texts[1], vectors[1])])
    monkeypatch.setattr(get_settings(), "demo_user_id", user)  # undone after the test
    return user
