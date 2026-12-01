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


def test_feedback_updates_stats(client, user_with_docs, db_conn) -> None:
    use_llm(FakeLLM("ok"))
    before = client.get("/stats").json()
    a1, a2, a3 = ask(client, "q1"), ask(client, "q2"), ask(client, "q3")

    for answer, rating in [(a1, 1), (a2, 1), (a3, -1)]:
        client.post("/feedback", json={"message_id": answer["message_id"], "rating": rating})

    after = client.get("/stats").json()
    assert after["questions_asked"] == before["questions_asked"] + 3

    # Stats cover ALL users, so compute the expected % from every rating in
    # the table with plain Python and compare it to the SQL result.
    ratings = [r["rating"] for r in db_conn.execute("SELECT rating FROM feedback").fetchall()]
    expected = round(100 * ratings.count(1) / len(ratings), 1)
    assert after["positive_feedback_pct"] == expected


def test_feedback_on_a_question_is_rejected(client, user_with_docs) -> None:
    use_llm(FakeLLM("ok"))
    answer = ask(client, "Question?")
    question_id = answer["message_id"] - 1  # the user message saved just before it

    r = client.post("/feedback", json={"message_id": question_id, "rating": 1})
    assert r.status_code == 400


def test_feedback_validation(client, user_with_docs) -> None:
    assert client.post("/feedback", json={"message_id": 999_999_999, "rating": 1}).status_code == 404
    # rating must be -1 or 1 (Pydantic rejects it before our code runs)
    assert client.post("/feedback", json={"message_id": 1, "rating": 0}).status_code == 422
