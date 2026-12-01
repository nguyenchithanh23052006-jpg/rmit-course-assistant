"""Application settings, loaded from environment variables / the .env file.

Keeping all config in one class means:
- no secrets hardcoded in the source,
- one place to see every setting,
- the app fails at startup (not mid-request) if a value is missing or invalid.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. Field names match env vars case-insensitively
    (e.g. `database_url` <- DATABASE_URL)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required: no default, so startup fails loudly if it's missing.
    database_url: str

    # No login system yet: every request acts as the seeded demo user.
    demo_user_id: int = 1

    # --- Embeddings ---
    # "local": run multilingual-e5-small on this machine (needs PyTorch, ~1 GB RAM).
    # "gemini": call Google's embedding API (tiny memory use; for Render free tier).
    # Vectors from different models can't be compared: documents indexed with
    # one provider are only searched while that same provider is active.
    embedding_provider: Literal["local", "gemini"] = "local"
    embedding_model: str = "intfloat/multilingual-e5-small"   # used when provider=local
    gemini_embedding_model: str = "gemini-embedding-001"      # used when provider=gemini
    # Tokenizer used to COUNT tokens when chunking (both providers), so chunk
    # sizes mean the same thing whichever embedding model is used.
    tokenizer_model: str = "intfloat/multilingual-e5-small"

    # --- Chunking (measured in model tokens, not characters) ---
    # Max 500: the model reads at most 512 tokens, and we need a few for the
    # "passage: " prefix and special tokens. Anything longer is silently cut off.
    chunk_size: int = Field(default=500, ge=50, le=500)
    chunk_overlap: int = Field(default=50, ge=0)

    # --- Uploads ---
    max_upload_mb: int = Field(default=20, ge=1)

    # --- Retrieval ---
    top_k: int = Field(default=5, ge=1, le=20)  # chunks sent to the LLM per question

    # --- LLM ---
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    # SecretStr hides the value in logs/print(): it shows as '**********'.
    # Optional so the app still starts (for uploads) before you have a key;
    # /chat returns a clear 503 error until it's set.
    gemini_api_key: SecretStr | None = None
    # A fast, free-tier model. Model names change often: list the ones your key
    # can use with client.models.list() (see README) and set GEMINI_MODEL.
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_timeout_seconds: int = Field(default=60, ge=5)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        # If overlap >= chunk_size, the chunker would never move forward.
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (the .env file is read only once)."""
    return Settings()
