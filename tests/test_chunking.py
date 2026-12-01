"""Unit tests for text cleaning, chunking and PDF extraction.

These tests use a simple whitespace "tokenizer" (1 word = 1 token) instead of
the real model, so they run in milliseconds and the expected output is easy
to work out by hand.
"""

import io
import re

import pytest
from pypdf import PdfWriter

from app.ingest import (
    safe_filename,
    IngestError,
    Page,
    chunk_text,
    clean_text,
    extract_pages,
    split_pages_into_chunks,
)


def word_spans(text: str) -> list[tuple[int, int]]:
    """Fake tokenizer: every run of non-space characters is one token."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def words(n: int) -> str:
    """'w0 w1 w2 ... w(n-1)'"""
    return " ".join(f"w{i}" for i in range(n))


# ----------------------------------------------------------------- chunk_text
def test_short_text_is_one_chunk() -> None:
    assert chunk_text("hello world", 10, 2, word_spans) == ["hello world"]


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("", 10, 2, word_spans) == []
    assert chunk_text("   \n  ", 10, 2, word_spans) == []


def test_chunks_overlap_by_the_right_amount() -> None:
    # size 4, overlap 1 -> window moves 3 tokens each time
    assert chunk_text(words(10), 4, 1, word_spans) == [
        "w0 w1 w2 w3",
        "w3 w4 w5 w6",
        "w6 w7 w8 w9",
    ]


def test_last_chunk_can_be_shorter() -> None:
    assert chunk_text(words(5), 3, 0, word_spans) == ["w0 w1 w2", "w3 w4"]


def test_no_chunk_is_longer_than_chunk_size() -> None:
    for chunk in chunk_text(words(1000), 50, 10, word_spans):
        assert len(word_spans(chunk)) <= 50


def test_every_token_appears_in_some_chunk() -> None:
    chunks = chunk_text(words(103), 10, 3, word_spans)
    seen = {w for chunk in chunks for w in chunk.split()}
    assert seen == set(words(103).split())


def test_original_text_is_kept_exactly() -> None:
    # Vietnamese accents and punctuation must survive chunking unchanged.
    text = "Hạn nộp bài: thứ Sáu, tuần 5."
    assert chunk_text(text, 100, 0, word_spans) == [text]


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError):
        chunk_text(words(10), 5, 5, word_spans)


# ---------------------------------------------------- split_pages_into_chunks
def test_chunks_keep_page_numbers_and_global_index() -> None:
    pages = [
        Page(page_number=1, text=words(5)),
        Page(page_number=2, text=""),          # blank page -> no chunks
        Page(page_number=3, text=words(3)),
    ]
    chunks = split_pages_into_chunks(pages, 3, 0, word_spans)

    assert [c.page_number for c in chunks] == [1, 1, 3]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]  # counts across pages


# ----------------------------------------------------------------- clean_text
def test_clean_text_removes_nul_and_extra_spaces() -> None:
    assert clean_text("  a\x00b   c\t\td \n\n\n\n e ") == "ab c d \n\n e"


def test_clean_text_normalises_vietnamese_accents() -> None:
    decomposed = "ế"   # "e" + circumflex + acute, 3 code points
    assert clean_text(decomposed) == "ế"  # 1 code point (NFC)


# -------------------------------------------------------------- extract_pages
def test_non_pdf_is_rejected() -> None:
    with pytest.raises(IngestError, match="not a PDF"):
        extract_pages(b"hello, I am a text file")


def test_pdf_without_text_is_rejected_as_scanned() -> None:
    # A PDF with only blank pages behaves like a scanned PDF: no text layer.
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(IngestError, match="scanned"):
        extract_pages(buffer.getvalue())


# ------------------------------------------------------------ safe_filename
@pytest.mark.parametrize("raw, expected", [
    ("guide.pdf", "guide.pdf"),
    ("../../a/My Guide [v2].pdf", "My Guide -v2.pdf"),
    ("..\\..\\win\\x.pdf", "x.pdf"),
    ("<script>alert(1)</script>.pdf", "script.pdf"),
    (".pdf", "document.pdf"),
    ("Hướng dẫn môn học.PDF", "Hướng dẫn môn học.pdf"),
])
def test_safe_filename(raw: str, expected: str) -> None:
    assert safe_filename(raw) == expected


def test_safe_filename_limits_length() -> None:
    assert len(safe_filename("a" * 300 + ".pdf")) == 104  # 100 + ".pdf"
