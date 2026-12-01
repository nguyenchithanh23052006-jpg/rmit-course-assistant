"""Turning text into vectors, with two interchangeable providers.

- LocalE5Embedder: runs intfloat/multilingual-e5-small on this machine.
  Free and private, but PyTorch + the model need ~1 GB of RAM.
- GeminiEmbedder: calls Google's embedding API. Almost no memory, which is
  what lets the API fit Render's 512 MB free tier. Uses API quota.

Both return NORMALISED vectors of length 384 (EMBEDDING_DIM), matching
`vector(384)` in sql/schema.sql. Normalised = length 1, so cosine similarity
is a dot product and pgvector's `<=>` (cosine distance) behaves nicely.

The rest of the app uses only the module-level functions at the bottom
(embed_passages, embed_query, token_spans, model_id), so it never needs to
know which provider is active, the same idea as LLMClient in llm.py.
"""

from functools import lru_cache
from typing import Any, Protocol

import numpy as np
import sentencepiece as spm
from huggingface_hub import hf_hub_download

from app.config import get_settings

# Must match `vector(384)` in sql/schema.sql.
EMBEDDING_DIM = 384


class EmbeddingError(Exception):
    """Embedding failed (e.g. API error). The message is safe to show users."""


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


# ---------------------------------------------------------------- local
class LocalE5Embedder:
    """multilingual-e5-small via sentence-transformers.

    E5 was trained with "passage: " in front of documents and "query: " in
    front of questions. Leaving them out noticeably hurts search.
    """

    def __init__(self, model_name: str) -> None:
        try:
            # Imported here, not at the top: the deployed (Gemini) image
            # doesn't install sentence-transformers/PyTorch at all.
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=local needs sentence-transformers: "
                "pip install -r requirements-local.txt"
            ) from exc
        # First use downloads the model (~470 MB) into ~/.cache/huggingface.
        self._model = SentenceTransformer(model_name)
        dim = self._model.get_embedding_dimension()
        if dim != EMBEDDING_DIM:
            raise RuntimeError(f"{model_name} outputs {dim}-dim vectors, database expects {EMBEDDING_DIM}")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            [f"passage: {t}" for t in texts],
            batch_size=32,  # 32 chunks at a time to limit memory use
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(f"query: {text}", normalize_embeddings=True, convert_to_numpy=True)


# --------------------------------------------------------------- gemini
class GeminiEmbedder:
    """Google Gemini embedding API.

    Instead of E5's text prefixes, Gemini takes a `task_type` that says
    whether the text is a document or a search query.
    `output_dimensionality=384`: Gemini models are trained so that the first
    N numbers of a vector are still a good (smaller) embedding, so we can ask
    for 384 to match our database column. Those shortened vectors are not
    unit length, so we normalise them ourselves.
    """

    BATCH_SIZE = 100  # texts per API request

    def __init__(self, api_key: str, model: str, client: Any = None) -> None:
        if client is None:
            from google import genai  # imported here so tests can pass a fake client
            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import errors, types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[start : start + self.BATCH_SIZE]
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=EMBEDDING_DIM
                    ),
                )
            except errors.APIError as exc:
                if exc.code == 429:
                    raise EmbeddingError(
                        "Gemini embedding rate limit reached (free tier). Wait a minute and retry."
                    ) from exc
                raise EmbeddingError(f"Gemini embedding error {exc.code}: {exc.message}") from exc
            vectors.extend(e.values for e in response.embeddings)

        array = np.array(vectors, dtype=np.float32)
        if array.shape != (len(texts), EMBEDDING_DIM):
            raise EmbeddingError(f"Gemini returned vectors of shape {array.shape}, expected (n, {EMBEDDING_DIM})")
        return _normalise(array)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


# ------------------------------------------------------------ factories
@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Build the provider chosen in settings, once.

    Raises:
        EmbeddingError: Gemini selected but GEMINI_API_KEY missing.
    """
    settings = get_settings()
    if settings.embedding_provider == "local":
        return LocalE5Embedder(settings.embedding_model)
    key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
    if not key:
        raise EmbeddingError("EMBEDDING_PROVIDER=gemini but GEMINI_API_KEY is not set.")
    return GeminiEmbedder(key, settings.gemini_embedding_model)


@lru_cache(maxsize=1)
def get_tokenizer() -> spm.SentencePieceProcessor:
    """e5's tokenizer as a 5 MB SentencePiece model, used to count tokens.

    Why not the usual tokenizer.json? Loading it took ~290 MB of RAM
    (measured), versus ~70 MB for this file, and that difference decides
    whether the API fits Render's 512 MB free tier. Token counts are the same.
    """
    path = hf_hub_download(get_settings().tokenizer_model, "sentencepiece.bpe.model")
    return spm.SentencePieceProcessor(model_file=path)


def model_id() -> str:
    """Name of the active embedding model, stored with each document.

    Examples: "local:intfloat/multilingual-e5-small",
              "gemini:gemini-embedding-001@384"
    """
    s = get_settings()
    if s.embedding_provider == "local":
        return f"local:{s.embedding_model}"
    return f"gemini:{s.gemini_embedding_model}@{EMBEDDING_DIM}"


# ------------------------------------------- what the rest of the app calls
def embed_passages(texts: list[str]) -> np.ndarray:
    """Embed document chunks. Shape (len(texts), 384)."""
    return get_embedder().embed_passages(texts)


def embed_query(text: str) -> np.ndarray:
    """Embed a user question. Shape (384,)."""
    return get_embedder().embed_query(text)


def token_spans(text: str) -> list[tuple[int, int]]:
    """Split `text` into tokens and return each token's (start, end) position
    in the text, so the chunker can count tokens exactly AND cut the original
    text without changing it."""
    pieces = get_tokenizer().encode(text, return_type="proto").pieces
    # SentencePiece reports positions in BYTES of the UTF-8 text, but Python
    # slices strings by CHARACTER. Vietnamese letters like "ộ" take 3 bytes,
    # so build a table: byte position -> character position.
    char_index = []
    for i, ch in enumerate(text):
        char_index.extend([i] * len(ch.encode("utf-8")))
    char_index.append(len(text))  # position just after the last character
    return [(char_index[p.begin], char_index[p.end]) for p in pieces]
