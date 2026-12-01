"""LLM clients behind one small interface.

The rest of the app only knows `LLMClient.generate(system, user) -> str`.
Switching from Gemini to Ollama is a config change (LLM_PROVIDER=ollama),
not a code change. Tests use a fake client with the same method.
"""

from functools import lru_cache
from typing import Protocol

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.config import get_settings


class LLMError(Exception):
    """The LLM could not produce an answer. The message is safe to show users."""


class LLMClient(Protocol):
    """Anything with this method counts as an LLM client ("duck typing").

    Protocol means classes don't have to inherit from LLMClient; they just
    need a matching `generate` method. Type checkers verify it.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class GeminiClient:
    """Google Gemini via the official `google-genai` SDK."""

    def __init__(self, api_key: str, model: str, timeout_seconds: int) -> None:
        self._model = model
        self._client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=timeout_seconds * 1000),  # ms
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    # Low temperature = stick closely to the sources, less "creative".
                    temperature=0.1,
                ),
            )
        except genai_errors.APIError as exc:
            if exc.code == 429:
                raise LLMError(
                    "Gemini rate limit reached (free tier). Please wait a minute and try again."
                ) from exc
            raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except httpx.HTTPError as exc:  # timeouts, no internet, DNS errors...
            raise LLMError(f"Could not reach Gemini: {exc}") from exc

        text = response.text  # None if the answer was blocked (e.g. safety filter)
        if not text:
            raise LLMError("Gemini returned an empty answer. Try rephrasing the question.")
        return text.strip()


class OllamaClient:
    """A local model served by Ollama (https://ollama.com), via its REST API."""

    def __init__(self, base_url: str, model: str, timeout_seconds: int) -> None:
        self._url = f"{base_url.rstrip('/')}/api/chat"
        self._model = model
        self._timeout = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = httpx.post(
                self._url,
                json={
                    "model": self._model,
                    "stream": False,  # one complete JSON reply instead of a stream
                    "options": {"temperature": 0.1},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=self._timeout,
            )
            response.raise_for_status()  # turn 4xx/5xx into an exception
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        return response.json()["message"]["content"].strip()


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    """Build the client chosen in settings (once; then reuse it).

    Raises:
        LLMError: if Gemini is selected but GEMINI_API_KEY is not set.
    """
    settings = get_settings()
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.ollama_url, settings.ollama_model, settings.llm_timeout_seconds
        )
    # Unwrap the SecretStr. Note: a line "GEMINI_API_KEY=" in .env gives an
    # EMPTY string, not None, so we check for both.
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if not api_key.strip():
        raise LLMError(
            "GEMINI_API_KEY is not set. Add it to .env (get one at "
            "https://aistudio.google.com/apikey) and restart the server."
        )
    return GeminiClient(api_key.strip(), settings.gemini_model, settings.llm_timeout_seconds)
