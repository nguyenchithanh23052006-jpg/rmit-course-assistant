"""API tests for POST /chat with a fake LLM (needs the Docker database).

The fake LLM lets us test our own code (retrieval, citations, saving history,
error handling) without an API key, without cost, and with fixed answers.
"""

from app import prompts
from app.config import get_settings
from app.llm import LLMError
from tests.conftest import FakeLLM, use_llm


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


# ------------------------------------ rewriting (follow-ups, other languages)
class RewritingLLM:
    """Fake LLM: rewrites when asked to, otherwise answers; records calls."""

    def __init__(self, rewrite: str | None, answer: str = "ok") -> None:
        self.rewrite, self.answer = rewrite, answer
        self.calls: list[str] = []      # "rewrite" or "answer"
        self.prompts: dict[str, str] = {}

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        kind = "rewrite" if system_prompt == prompts.REWRITE_SYSTEM_PROMPT else "answer"
        self.calls.append(kind)
        self.prompts[kind] = user_prompt
        if kind == "rewrite":
            if self.rewrite is None:
                raise LLMError("rewrite failed")
            return self.rewrite
        return self.answer


def use(fake):
    from app.main import app, get_llm_client
    app.dependency_overrides[get_llm_client] = lambda: fake
    return fake


def test_non_english_question_is_also_searched_in_english(client, user_with_docs) -> None:
    fake = use(RewritingLLM("When is assignment 1 due?"))
    r = client.post("/chat", json={"question": "Khi nào nộp bài tập 1?"})
    assert r.status_code == 200
    assert fake.calls == ["rewrite", "answer"]
    assert "due Friday of week 6" in fake.prompts["answer"]       # English page retrieved
    assert "original wording: Khi nào nộp bài tập 1?" in fake.prompts["answer"]


def test_english_first_question_needs_no_rewrite(client, user_with_docs) -> None:
    fake = use(RewritingLLM("unused"))
    client.post("/chat", json={"question": "When is assignment 1 due?"})
    assert fake.calls == ["answer"]


def test_failed_rewrite_still_answers(client, user_with_docs) -> None:
    fake = use(RewritingLLM(None))
    r = client.post("/chat", json={"question": "Khi nào nộp bài tập 1?"})
    assert r.status_code == 200
    assert fake.calls == ["rewrite", "answer"]


def test_follow_up_is_rewritten_using_the_conversation(client, user_with_docs) -> None:
    first = use(RewritingLLM("unused", answer="Dr. Jane Smith [guide.pdf, p.1]."))
    cid = client.post("/chat", json={"question": "Who is the course coordinator?"}).json()["conversation_id"]
    assert first.calls == ["answer"]

    fake = use(RewritingLLM("When is assignment 1 due?"))
    r = client.post("/chat", json={"question": "And when is the first assignment due?",
                                   "conversation_id": cid})

    assert r.status_code == 200
    assert fake.calls == ["rewrite", "answer"]
    # The rewriter saw the earlier question and answer...
    assert "Who is the course coordinator?" in fake.prompts["rewrite"]
    assert "Dr. Jane Smith" in fake.prompts["rewrite"]
    # ...and the standalone question found the right page.
    assert "due Friday of week 6" in fake.prompts["answer"]


def test_root_redirects_to_api_docs(client) -> None:
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"
