"""Tests for the evaluation helpers and the question set (no LLM, no database)."""

from pathlib import Path

import pytest

from app.ingest import extract_pages
from app.prompts import parse_judge_verdict
from app.retrieval import RetrievedChunk
from eval.run_eval import (
    EVAL_DIR,
    Question,
    first_hit_rank,
    hit_rate_at_k,
    load_questions,
    mrr_at_k,
    ranks_by_language,
)


def chunk(filename: str, page: int) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=0, document_id=0, filename=filename,
                          page_number=page, content="", similarity=0.0)


def question(pages: list[int], filename: str | None = "guide.pdf") -> Question:
    return Question(id="q", question="?", language="en", answerable=True,
                    expected_answer="a", expected_pages=pages, filename=filename)


# --------------------------------------------------------------- metrics
def test_first_hit_rank() -> None:
    results = [chunk("guide.pdf", 3), chunk("guide.pdf", 5), chunk("guide.pdf", 7)]
    assert first_hit_rank(results, question([5])) == 2
    assert first_hit_rank(results, question([7, 3])) == 1   # any expected page counts
    assert first_hit_rank(results, question([9])) is None


def test_right_page_in_wrong_file_is_not_a_hit() -> None:
    results = [chunk("other.pdf", 5), chunk("guide.pdf", 5)]
    assert first_hit_rank(results, question([5])) == 2


def test_hit_rate_and_mrr() -> None:
    ranks = [1, 2, None, 4]  # 4 questions
    assert hit_rate_at_k(ranks, 1) == 0.25
    assert hit_rate_at_k(ranks, 3) == 0.5          # ranks 1 and 2
    assert mrr_at_k(ranks, 5) == pytest.approx((1 + 1/2 + 0 + 1/4) / 4)
    assert mrr_at_k(ranks, 1) == 0.25              # rank 2 and 4 don't count at k=1


def test_ranks_by_language() -> None:
    qs = [question([1]), question([2]), question([3])]
    qs[1].language = "vi"
    assert ranks_by_language(qs, [1, None, 3]) == {"en": [1, 3], "vi": [None]}


# ----------------------------------------------------------------- judge
@pytest.mark.parametrize("reply, expected", [
    ('{"correct": 1, "reason": "matches"}', 1),
    ('```json\n{"correct": 0, "reason": "wrong week"}\n```', 0),
    ('Here is my verdict: {"correct":"1","reason":"ok"}', 1),
    ("I think it's right.", None),
])
def test_parse_judge_verdict(reply: str, expected: int | None) -> None:
    assert parse_judge_verdict(reply) == expected


# --------------------------------------------------------- question set
def test_question_set_is_valid() -> None:
    questions = load_questions(EVAL_DIR / "questions.json")
    assert 30 <= len(questions) <= 50
    assert {q.language for q in questions} == {"en", "vi"}
    assert any(not q.answerable for q in questions)


def test_expected_pages_exist_in_the_sample_pdf() -> None:
    pdf = EVAL_DIR / "docs" / "sample_course_guide.pdf"
    num_pages = len(extract_pages(pdf.read_bytes()))
    for q in load_questions(EVAL_DIR / "questions.json"):
        assert all(1 <= p <= num_pages for p in q.expected_pages), q.id


def test_invalid_question_file_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "q.json"
    bad.write_text('{"questions": [{"id": "x", "question": "?", "language": "en", '
                   '"answerable": true, "expected_answer": null, "expected_pages": [], '
                   '"filename": null}]}')
    with pytest.raises(ValueError, match="expected_pages"):
        load_questions(bad)
