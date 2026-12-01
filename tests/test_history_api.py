"""API tests for chat history and feedback (needs the Docker database)."""

from tests.conftest import FakeLLM, use_llm


def ask(client, question: str, conversation_id: int | None = None) -> dict:
    """POST /chat and return the JSON body."""
    r = client.post("/chat", json={"question": question, "conversation_id": conversation_id})
    assert r.status_code == 200, r.text
    return r.json()


# --------------------------------------------------------------- history
def test_conversation_returns_messages_in_order_with_sources(client, user_with_docs) -> None:
    use_llm(FakeLLM("Due Friday of week 6 [guide.pdf, p.2]."))
    first = ask(client, "When is assignment 1 due?")
    ask(client, "And the coordinator?", first["conversation_id"])

    r = client.get(f"/conversations/{first['conversation_id']}")

    assert r.status_code == 200
    messages = r.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "When is assignment 1 due?"
    assert messages[1]["sources"] == [
        {"filename": "guide.pdf", "page": 2, "chunk_id": messages[1]["sources"][0]["chunk_id"]}
    ]
    assert messages[1]["rating"] is None  # no feedback yet


def test_conversation_list_is_newest_first_with_titles(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    older = ask(client, "First question about the course")
    newer = ask(client, "Second question")

    rows = client.get("/conversations").json()

    assert [c["id"] for c in rows] == [newer["conversation_id"], older["conversation_id"]]
    assert rows[1]["title"] == "First question about the course"


def test_other_users_conversation_is_hidden(client, user_with_docs, make_user, monkeypatch) -> None:
    from app.config import get_settings

    use_llm(FakeLLM("ok"))
    mine = ask(client, "private question")["conversation_id"]

    monkeypatch.setattr(get_settings(), "demo_user_id", make_user())  # switch user
    assert client.get(f"/conversations/{mine}").status_code == 404
    assert client.get("/conversations").json() == []


# -------------------------------------------------------------- feedback
def test_feedback_is_saved_and_can_be_changed(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    answer = ask(client, "Question?")

    r = client.post("/feedback", json={"message_id": answer["message_id"], "rating": 1})
    assert r.status_code == 204
    # Clicking thumbs-down afterwards replaces the thumbs-up (upsert, no 2nd row).
    client.post("/feedback", json={"message_id": answer["message_id"], "rating": -1,
                                   "comment": "wrong week"})

    messages = client.get(f"/conversations/{answer['conversation_id']}").json()["messages"]
    assert messages[1]["rating"] == -1


def test_feedback_updates_stats_for_this_user_only(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    a1, a2, a3 = ask(client, "q1"), ask(client, "q2"), ask(client, "q3")
    for answer, rating in [(a1, 1), (a2, 1), (a3, -1)]:
        client.post("/feedback", json={"message_id": answer["message_id"], "rating": rating})

    stats = client.get("/stats").json()

    # The test user is new: only its own data is counted, not other users'.
    assert stats == {"num_documents": 1, "questions_asked": 3, "positive_feedback_pct": 66.7}


def test_feedback_can_be_removed(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    answer = ask(client, "Question?")
    client.post("/feedback", json={"message_id": answer["message_id"], "rating": 1})

    assert client.delete(f"/feedback/{answer['message_id']}").status_code == 204
    messages = client.get(f"/conversations/{answer['conversation_id']}").json()["messages"]
    assert messages[1]["rating"] is None
    assert client.delete(f"/feedback/{answer['message_id']}").status_code == 404


def test_feedback_on_a_question_is_rejected(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    answer = ask(client, "Question?")
    question_id = answer["message_id"] - 1  # the user message saved just before it

    r = client.post("/feedback", json={"message_id": question_id, "rating": 1})
    assert r.status_code == 400


def test_feedback_validation(client, user_with_docs) -> None:
    assert client.post("/feedback", json={"message_id": 999_999_999, "rating": 1}).status_code == 404
    # rating must be exactly -1 or 1 (Pydantic rejects it before our code runs);
    # true and 1.0 used to be silently accepted as 1.
    for bad in [0, 2, True, 1.0, "1"]:
        assert client.post("/feedback", json={"message_id": 1, "rating": bad}).status_code == 422, bad


# ----------------------------------------------------------------- delete
def test_delete_conversation_removes_messages_and_feedback(client, db_conn, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    answer = ask(client, "Question?")
    client.post("/feedback", json={"message_id": answer["message_id"], "rating": 1})

    assert client.delete(f"/conversations/{answer['conversation_id']}").status_code == 204
    assert client.get(f"/conversations/{answer['conversation_id']}").status_code == 404
    left = db_conn.execute(
        "SELECT count(*) AS n FROM feedback WHERE message_id = %s", (answer["message_id"],)
    ).fetchone()["n"]
    assert left == 0  # cascaded
    assert client.delete(f"/conversations/{answer['conversation_id']}").status_code == 404
