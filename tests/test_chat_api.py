"""API tests for POST /chat with a fake LLM (needs the Docker database).

The fake LLM lets us test our own code (retrieval, citations, saving history,
error handling) without an API key, without cost, and with fixed answers.
"""

import pytest
from fastapi.testclient import TestClient

from app import prompts
from app.config import get_settings
from app.embeddings import embed_passages
from app.llm import LLMError
from app.main import app, get_llm_client
from tests.conftest import add_document


class FakeLLM:
    """Returns a fixed answer and remembers the prompt it was given."""

    def __init__(self, answer: str = "", error: str | None = None) -> None:
        self.answer, self.error = answer, error
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(user_prompt)
        if self.error:
            raise LLMError(self.error)
        return self.answer


@pytest.fixture
def client():
    with TestClient(app) as c:  # `with` runs startup (DB pool, model loading)
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def user_with_docs(db_conn, make_user, monkeypatch) -> int:
    """A test user with a 2-page guide, used as the 'logged-in' user."""
    user = make_user()
    texts = [
        "The course coordinator is Dr. Jane Smith.",
        "Assignment 1 is worth 30% and is due Friday of week 6.",
    ]
    vectors = embed_passages(texts)
    add_document(db_conn, user, "guide.pdf", [(1, texts[0], vectors[0]), (2, texts[1], vectors[1])])
    monkeypatch.setattr(get_settings(), "demo_user_id", user)  # undone after the test
    return user


def use_llm(fake: FakeLLM) -> FakeLLM:
    app.dependency_overrides[get_llm_client] = lambda: fake
    return fake


def count_messages(db_conn, user: int) -> int:
    return db_conn.execute(
        """SELECT count(*) AS n FROM messages m
           JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = %s""",
        (user,),
    ).fetchone()["n"]


def test_chat_answers_with_cited_sources_and_saves_history(client, db_conn, user_with_docs) -> None:
    fake = use_llm(FakeLLM("It is due Friday of week 6 [guide.pdf, p.2]. [fake.pdf, p.7]"))

    r = client.post("/chat", json={"question": "When is assignment 1 due?"})

    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("It is due Friday of week 6")
    # Only the real citation survives; the invented one is dropped.
    assert [(s["filename"], s["page"]) for s in body["sources"]] == [("guide.pdf", 2)]
    # The retrieved chunk really was sent to the LLM.
    assert "due Friday of week 6" in fake.prompts[0]
    # Question + answer saved.
    assert count_messages(db_conn, user_with_docs) == 2

    # A follow-up in the same conversation is added to it.
    r2 = client.post("/chat", json={"question": "Who is the coordinator?",
                                    "conversation_id": body["conversation_id"]})
    assert r2.json()["conversation_id"] == body["conversation_id"]
    assert count_messages(db_conn, user_with_docs) == 4


def test_unknown_conversation_returns_404(client, user_with_docs) -> None:
    fake = use_llm(FakeLLM("unused"))
    r = client.post("/chat", json={"question": "hi", "conversation_id": 999_999_999})
    assert r.status_code == 404
    assert fake.prompts == []  # we didn't waste an LLM call


def test_llm_failure_returns_503_and_saves_nothing(client, db_conn, user_with_docs) -> None:
    use_llm(FakeLLM(error="Gemini rate limit reached"))
    r = client.post("/chat", json={"question": "When is assignment 1 due?"})
    assert r.status_code == 503
    assert "rate limit" in r.json()["detail"]
    assert count_messages(db_conn, user_with_docs) == 0  # transaction rolled back


def test_no_documents_skips_the_llm(client, make_user, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "demo_user_id", make_user())
    fake = use_llm(FakeLLM("unused"))
    r = client.post("/chat", json={"question": "Anything?"})
    assert r.status_code == 200
    assert r.json()["answer"] == prompts.NO_DOCUMENTS
    assert fake.prompts == []


def test_empty_question_is_rejected(client) -> None:
    use_llm(FakeLLM("unused"))
    assert client.post("/chat", json={"question": ""}).status_code == 422
