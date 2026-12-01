"""Application settings, loaded from environment variables / the .env file.

Keeping all config in one class means:
- no secrets hardcoded in the source,
- one place to see every setting,
- the app fails at startup (not mid-request) if a value is missing or invalid.
"""

from functools import lru_cache

from pydantic import Field, model_validator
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
    embedding_model: str = "intfloat/multilingual-e5-small"

    # --- Chunking (measured in model tokens, not characters) ---
    # Max 500: the model reads at most 512 tokens, and we need a few for the
    # "passage: " prefix and special tokens. Anything longer is silently cut off.
    chunk_size: int = Field(default=500, ge=50, le=500)
    chunk_overlap: int = Field(default=50, ge=0)

    # --- Uploads ---
    max_upload_mb: int = Field(default=20, ge=1)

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
