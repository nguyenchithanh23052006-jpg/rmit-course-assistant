"""The schema must work on an empty database AND be safe to run again,
because the API applies it at every startup (that's how Render gets tables)."""

import uuid

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.config import get_settings
from app.db import apply_schema


@pytest.fixture
def empty_database_url():
    """Create a throwaway empty database, yield its URL, then drop it."""
    url = get_settings().database_url
    name = f"schema_test_{uuid.uuid4().hex[:8]}"
    try:
        # CREATE DATABASE can't run inside a transaction, hence autocommit.
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Database not reachable; run `docker compose up -d`")
    try:
        admin.execute(f'CREATE DATABASE "{name}"')
    except psycopg.errors.InsufficientPrivilege:
        admin.close()
        pytest.skip("No permission to create databases")
    params = conninfo_to_dict(url)
    params["dbname"] = name
    yield make_conninfo(**params)
    admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
    admin.close()


def test_schema_applies_to_empty_database_and_is_idempotent(empty_database_url) -> None:
    apply_schema(empty_database_url)
    apply_schema(empty_database_url)  # second run must not fail or duplicate

    with psycopg.connect(empty_database_url) as conn:
        tables = {r[0] for r in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )}
        assert tables == {"users", "documents", "chunks", "conversations", "messages", "feedback"}
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 1  # demo user once
        assert conn.execute(
            "SELECT count(*) FROM pg_indexes WHERE indexname = 'idx_chunks_embedding_hnsw'"
        ).fetchone()[0] == 1
