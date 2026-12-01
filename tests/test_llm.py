"""Tests for choosing the LLM client from settings (no real API calls)."""

import pytest
from pydantic import SecretStr

from app import llm
from app.config import get_settings


@pytest.fixture(autouse=True)
def fresh_llm_cache():
    """get_llm() caches its result; clear it so each test sees its own settings."""
    llm.get_llm.cache_clear()
    yield
    llm.get_llm.cache_clear()


@pytest.mark.parametrize("key", [None, SecretStr(""), SecretStr("   ")])
def test_missing_or_empty_gemini_key_gives_clear_error(monkeypatch, key) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", key)
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY is not set"):
        llm.get_llm()


def test_gemini_client_is_built_when_key_present(monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("test-key-not-real"))
    assert isinstance(llm.get_llm(), llm.GeminiClient)


def test_ollama_provider_selects_ollama_client(monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "llm_provider", "ollama")
    assert isinstance(llm.get_llm(), llm.OllamaClient)
