"""PDF ingestion: PDF bytes -> pages -> chunks -> embeddings -> database rows.

The pipeline is split into small pure functions (extract, clean, chunk) that
are easy to unit-test, plus one function (`ingest_pdf`) that wires them
together and writes to the database.
"""

import hashlib
import io
import logging
import re
import unicodedata
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import psycopg
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app import embeddings

logger = logging.getLogger(__name__)

# A function that splits text into tokens and returns their (start, end) positions.
# Production uses the model's tokenizer; tests use a simple whitespace version.
TokenSpans = Callable[[str], list[tuple[int, int]]]


class IngestError(Exception):
    """A problem with the uploaded file that the user should be told about."""


class DuplicateDocument(IngestError):
    """The user already uploaded this exact file."""


# Letters/digits of any language (\w), spaces and . , ( ) - are kept.
_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w\s.,()\-]")


def safe_filename(raw: str, max_stem: int = 100) -> str:
    """Turn a client-supplied filename into a safe, readable one.

    Filenames end up in the prompt, in citations and in the UI, so the QA
    tester found that weird names caused real bugs: a `"` faked the page
    number in the prompt, `[ ]` broke citation parsing, `..\\..\\x.pdf`
    kept its Windows path, and a 300-character name filled the sidebar.

        "../../a/My Guide [v2].pdf"  ->  "My Guide -v2-.pdf"
        'lab" page="99">.pdf'        ->  "lab- page--99--.pdf"
        ".pdf"                       ->  "document.pdf"
    """
    # Browsers send some characters percent-encoded (a quote arrives as %22).
    name = urllib.parse.unquote(raw)
    name = name.replace("\\", "/").rsplit("/", 1)[-1]    # drop any folder path
    name = unicodedata.normalize("NFC", name)
    name = "".join(ch for ch in name if ch.isprintable())  # no control chars
    stem, dot, extension = name.rpartition(".")
    if not dot:
        stem, extension = name, ""
    stem = _UNSAFE_FILENAME_CHARS.sub("-", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .-") or "document"
    return f"{stem[:max_stem].rstrip()}.{extension.lower() or 'pdf'}"


@dataclass
class Page:
    page_number: int  # 1-based, like a PDF viewer
    text: str


@dataclass
class Chunk:
    page_number: int
    chunk_index: int  # position within the whole document (0, 1, 2, ...)
    content: str


# --------------------------------------------------------------------- extract
def clean_text(text: str) -> str:
    """Tidy up text extracted from a PDF."""
    # Vietnamese letters like "ế" can be stored as 1 character or as
    # "e" + 2 combining accents. NFC picks the 1-character form, so the same
    # word always looks the same to the tokenizer.
    text = unicodedata.normalize("NFC", text)
    # Postgres TEXT columns reject the NUL character; some PDFs contain it.
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)      # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)   # at most one blank line in a row
    return text.strip()


def extract_pages(data: bytes) -> list[Page]:
    """Read a PDF and return the cleaned text of every page.

    Raises:
        IngestError: not a PDF, damaged, password-protected, or has no text
            at all (usually a scanned PDF made of images).
    """
    if not data.startswith(b"%PDF-"):  # every real PDF starts with these bytes
        raise IngestError("File is not a PDF.")

    try:
        reader = PdfReader(io.BytesIO(data))
        # Many course PDFs are "encrypted" only to block editing, with an empty
        # open-password. Trying "" unlocks those; real passwords still fail.
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError("PDF is password-protected.")
        raw_pages = list(reader.pages)
    except PdfReadError as exc:
        raise IngestError(f"Could not read PDF: {exc}") from exc

    pages: list[Page] = []
    for number, page in enumerate(raw_pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # one broken page shouldn't fail the whole upload
            logger.warning("Could not extract text from page %d", number)
            text = ""
        pages.append(Page(page_number=number, text=clean_text(text)))

    if not any(p.text for p in pages):
        raise IngestError(
            "No text found in this PDF. It is probably scanned (images only); "
            "OCR is not supported yet."
        )
    return pages


# ----------------------------------------------------------------------- chunk
def chunk_text(
    text: str, chunk_size: int, overlap: int, token_spans: TokenSpans
) -> list[str]:
    """Split text into windows of `chunk_size` tokens, each sharing `overlap`
    tokens with the previous one.

    Example with chunk_size=4, overlap=1 and tokens t0..t9:
        [t0 t1 t2 t3]  [t3 t4 t5 t6]  [t6 t7 t8 t9]

    Why overlap? A sentence cut in half at a chunk border still appears whole
    in one of the two neighbouring chunks.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    spans = token_spans(text)
    if not spans:
        return []

    step = chunk_size - overlap  # how far the window moves each time
    chunks: list[str] = []
    for start in range(0, len(spans), step):
        window = spans[start : start + chunk_size]
        # Slice the ORIGINAL text from the first token's start to the last
        # token's end, so spacing and accents are kept exactly as they were.
        chunk = text[window[0][0] : window[-1][1]].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(spans):
            break  # this window already reached the end; avoid a tiny duplicate
    return chunks


def split_pages_into_chunks(
    pages: list[Page], chunk_size: int, overlap: int, token_spans: TokenSpans
) -> list[Chunk]:
    """Chunk each page separately and number the chunks across the document.

    Design choice: chunks never cross a page border. That costs a little
    context at page breaks, but every chunk has exactly one page number,
    which makes citations ("p.4") always correct.
    """
    chunks: list[Chunk] = []
    for page in pages:
        for content in chunk_text(page.text, chunk_size, overlap, token_spans):
            chunks.append(
                Chunk(page_number=page.page_number, chunk_index=len(chunks), content=content)
            )
    return chunks


# ------------------------------------------------------------------------ save
def save_document(
    conn: psycopg.Connection,
    user_id: int,
    filename: str,
    num_pages: int,
    chunks: list[Chunk],
    vectors: np.ndarray,
    content_hash: str | None = None,
) -> dict:
    """Insert the document row and all its chunks. Returns the document row.

    Runs inside the request's transaction (see db.get_db), so if any INSERT
    fails, nothing is saved: no half-ingested documents.
    """
    try:
        doc = conn.execute(
            """
            INSERT INTO documents (user_id, filename, num_pages, embedding_model, content_hash)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, filename, num_pages, uploaded_at
            """,
            (user_id, filename, num_pages, embeddings.model_id(), content_hash),
        ).fetchone()
    except psycopg.errors.UniqueViolation as exc:
        # Two uploads of the same file at the same moment: the unique index
        # catches the one that the check in ingest_pdf() couldn't see yet.
        raise DuplicateDocument("This file has already been uploaded.") from exc

    with conn.cursor() as cur:
        # executemany sends all rows efficiently in one round of work.
        cur.executemany(
            """
            INSERT INTO chunks (document_id, page_number, chunk_index, content, embedding)
            VALUES (%s, %s, %s, %s, %s)
            """,
            [
                (doc["id"], c.page_number, c.chunk_index, c.content, vector)
                for c, vector in zip(chunks, vectors)
            ],
        )
    return {**doc, "num_chunks": len(chunks), "searchable": True}


# -------------------------------------------------------------------- pipeline
def ingest_pdf(
    conn: psycopg.Connection,
    user_id: int,
    filename: str,
    data: bytes,
    chunk_size: int,
    overlap: int,
) -> dict:
    """Full pipeline for one uploaded PDF. Returns the saved document row.

    chunk_size/overlap are parameters (not read from settings here) so the
    evaluation scripts in Phase 5 can try different values.
    """
    pages = extract_pages(data)

    # Refuse a document whose TEXT is already uploaded (checked before the slow
    # embedding step). Hashing the text, not the file bytes: re-exporting the
    # same PDF changes its bytes (e.g. a new creation date) but not its text,
    # and it would still put every chunk into search results twice.
    content_hash = hashlib.sha256(
        "\f".join(p.text for p in pages).encode("utf-8")  # \f = page break
    ).hexdigest()
    existing = conn.execute(
        "SELECT filename FROM documents WHERE user_id = %s AND content_hash = %s",
        (user_id, content_hash),
    ).fetchone()
    if existing:
        raise DuplicateDocument(
            f"This document has already been uploaded as {existing['filename']}."
        )

    chunks = split_pages_into_chunks(pages, chunk_size, overlap, embeddings.token_spans)

    # Embed BEFORE touching the database: embedding is the slow step, and we
    # don't want to hold a transaction open while it runs.
    vectors = embeddings.embed_passages([c.content for c in chunks])

    doc = save_document(conn, user_id, filename, len(pages), chunks, vectors, content_hash)
    logger.info("Ingested %s: %d pages, %d chunks", filename, len(pages), len(chunks))
    return doc
