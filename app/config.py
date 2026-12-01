"""Application settings, loaded from environment variables / the .env file.

Keeping all config in one class means:
- no secrets hardcoded in the source,
- one place to see every setting,
- the app fails at startup (not mid-request) if a required value is missing.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. Field names match env vars case-insensitively
    (e.g. `database_url` <- DATABASE_URL)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required: no default, so startup fails loudly if it's missing.
    database_url: str

    # No login system yet: every request acts as the seeded demo user.
    demo_user_id: int = 1


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (the .env file is read only once)."""
    return Settings()
