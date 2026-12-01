"""Tests for the SQL similarity search (needs the Docker database).

We insert hand-made vectors, so we know exactly what the ranking should be
without depending on the embedding model.
"""

from app.retrieval import search
from tests.conftest import add_document, unit_vector


def test_results_are_ordered_by_similarity(db_conn, make_user) -> None:
    user = make_user()
    add_document(db_conn, user, "a.pdf", [
        (1, "far",   unit_vector(0, 1)),      # 90 degrees from query -> similarity 0
        (2, "exact", unit_vector(1)),         # same direction        -> similarity 1
        (3, "close", unit_vector(1, 1)),      # 45 degrees            -> similarity ~0.71
    ])

    results = search(db_conn, unit_vector(1), user, top_k=3)

    assert [r.content for r in results] == ["exact", "close", "far"]
    assert results[0].similarity > 0.99
    assert abs(results[1].similarity - 0.707) < 0.01
    assert results[0].filename == "a.pdf" and results[0].page_number == 2


def test_top_k_limits_the_number_of_results(db_conn, make_user) -> None:
    user = make_user()
    add_document(db_conn, user, "a.pdf", [(p, f"c{p}", unit_vector(1, p)) for p in range(1, 9)])

    assert len(search(db_conn, unit_vector(1), user, top_k=5)) == 5
    assert len(search(db_conn, unit_vector(1), user, top_k=20)) == 8  # only 8 exist


def test_only_the_users_own_documents_are_searched(db_conn, make_user) -> None:
    me, someone_else = make_user(), make_user()
    add_document(db_conn, me, "mine.pdf", [(1, "mine", unit_vector(0, 1))])
    # The other user's chunk is a PERFECT match, but must never be returned.
    add_document(db_conn, someone_else, "theirs.pdf", [(1, "theirs", unit_vector(1))])

    results = search(db_conn, unit_vector(1), me, top_k=5)

    assert [r.filename for r in results] == ["mine.pdf"]


def test_documents_from_another_embedding_model_are_skipped(db_conn, make_user) -> None:
    user = make_user()
    add_document(db_conn, user, "current.pdf", [(1, "current", unit_vector(0, 1))])
    old = add_document(db_conn, user, "old.pdf", [(1, "old", unit_vector(1))])  # perfect match...
    db_conn.execute(  # ...but indexed with a different model
        "UPDATE documents SET embedding_model = 'gemini:other@384' WHERE id = %s", (old,)
    )

    results = search(db_conn, unit_vector(1), user, top_k=5)

    assert [r.filename for r in results] == ["current.pdf"]
    # Asking explicitly for the other model finds only that document.
    assert [r.filename for r in search(db_conn, unit_vector(1), user, 5, "gemini:other@384")] == ["old.pdf"]


def test_no_documents_returns_empty_list(db_conn, make_user) -> None:
    assert search(db_conn, unit_vector(1), make_user(), top_k=5) == []


# ---------------------------------------------------------------- interleave
def _chunk(chunk_id: int):
    from app.retrieval import RetrievedChunk
    return RetrievedChunk(chunk_id=chunk_id, document_id=1, filename="f.pdf",
                          page_number=chunk_id, content="", similarity=0.5)


def test_interleave_takes_turns_and_skips_duplicates() -> None:
    from app.retrieval import interleave
    original = [_chunk(1), _chunk(2), _chunk(3)]
    translated = [_chunk(7), _chunk(1), _chunk(8)]
    merged = interleave([original, translated], top_k=4)
    assert [c.chunk_id for c in merged] == [1, 7, 2, 3]  # 1 appears once


def test_interleave_single_list_is_unchanged() -> None:
    from app.retrieval import interleave
    results = [_chunk(i) for i in range(6)]
    assert interleave([results], top_k=5) == results[:5]
