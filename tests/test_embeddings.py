"""Tests for the embedding providers and tokenizer (no real API calls)."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr

from app import embeddings
from app.config import get_settings
from app.embeddings import EMBEDDING_DIM, EmbeddingError, GeminiEmbedder


# ------------------------------------------------------------- tokenizer
def test_token_spans_point_into_the_original_text() -> None:
    text = "Hạn nộp bài: thứ Sáu, tuần 8."
    spans = embeddings.token_spans(text)
    assert spans, "expected some tokens"
    # Every span is a valid slice and, stripped, a non-empty piece of the text.
    assert all(0 <= s < e <= len(text) and text[s:e].strip() for s, e in spans)


def test_long_text_is_not_truncated_at_512_tokens() -> None:
    # The tokenizer file is configured to cut at 512 tokens; we turned that off,
    # otherwise the chunker would silently drop the rest of long pages.
    text = "assignment deadline " * 600
    spans = embeddings.token_spans(text)
    assert len(spans) > 1000
    # Tokens reach the end of the text (the trailing space may be a token too).
    assert spans[-1][1] >= len(text.rstrip())


# ---------------------------------------------------------------- gemini
class FakeGeminiClient:
    """Mimics client.models.embed_content(model=, contents=, config=)."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.calls: list[dict] = []
        self.models = self  # so the code can call client.models.embed_content
        self.dim = dim

    def embed_content(self, model, contents, config):
        self.calls.append({"n": len(contents), "task": config.task_type,
                           "dim": config.output_dimensionality})
        # Not unit length on purpose: the embedder must normalise.
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0] * self.dim) for _ in contents])


def test_gemini_passages_are_batched_normalised_and_typed() -> None:
    fake = FakeGeminiClient()
    vectors = GeminiEmbedder("key", "gemini-embedding-001", client=fake).embed_passages(["t"] * 250)

    assert vectors.shape == (250, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert [c["n"] for c in fake.calls] == [100, 100, 50]          # batches of 100
    assert {c["task"] for c in fake.calls} == {"RETRIEVAL_DOCUMENT"}
    assert {c["dim"] for c in fake.calls} == {EMBEDDING_DIM}


def test_gemini_query_uses_query_task_type() -> None:
    fake = FakeGeminiClient()
    vector = GeminiEmbedder("key", "m", client=fake).embed_query("When is A2 due?")
    assert vector.shape == (EMBEDDING_DIM,)
    assert fake.calls[0]["task"] == "RETRIEVAL_QUERY"


def test_gemini_wrong_dimension_is_an_error() -> None:
    with pytest.raises(EmbeddingError, match="shape"):
        GeminiEmbedder("key", "m", client=FakeGeminiClient(dim=768)).embed_query("q")


# ------------------------------------------------------------- settings
@pytest.fixture
def fresh_embedder_cache():
    embeddings.get_embedder.cache_clear()
    yield
    embeddings.get_embedder.cache_clear()


def test_gemini_provider_without_key_fails_clearly(monkeypatch, fresh_embedder_cache) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr(""))
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        embeddings.get_embedder()


def test_model_id_names_provider_and_model(monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "embedding_provider", "local")
    assert embeddings.model_id() == "local:intfloat/multilingual-e5-small"
    monkeypatch.setattr(settings, "embedding_provider", "gemini")
    assert embeddings.model_id() == f"gemini:{settings.gemini_embedding_model}@{EMBEDDING_DIM}"
