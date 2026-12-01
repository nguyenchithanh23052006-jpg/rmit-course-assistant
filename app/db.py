"""Database access: a psycopg 3 connection pool and a FastAPI dependency.

Why raw SQL instead of an ORM (like SQLAlchemy)?
- You already know SQL, and the interesting parts of this project
  (vector search, stats) are SQL queries anyway.
- Less "magic": every query that runs is written in our code.

Why a pool? Opening a Postgres connection takes ~10-50 ms. A pool keeps a few
connections open and lends them to requests, so each request skips that cost.
"""

from collections.abc import Iterator
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# Module-level pool, created once at app startup (see main.py `lifespan`).
_pool: ConnectionPool | None = None

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


def apply_schema(database_url: str, schema_file: Path = SCHEMA_FILE) -> None:
    """Create the extension, tables and indexes if they don't exist yet.

    Safe to run at every startup because schema.sql is idempotent. This is how
    a brand-new cloud database (e.g. on Render) gets its tables.

    Uses its own short-lived connection, NOT the pool: the pool registers the
    `vector` type on each connection, which fails until the extension exists.
    """
    with psycopg.connect(database_url) as conn:
        # With no parameters, psycopg can run a whole file of statements at once.
        conn.execute(schema_file.read_text(encoding="utf-8"))
        # Leaving the `with` block commits the transaction.


def _configure_connection(conn: psycopg.Connection) -> None:
    """Run once for every new connection the pool opens.

    register_vector teaches psycopg to convert numpy arrays <-> the Postgres
    `vector` type, so we can pass embeddings directly as query parameters.
    It runs a small query to look up the type, so we commit afterwards:
    the pool requires new connections to be idle (not inside a transaction).
    """
    register_vector(conn)
    conn.commit()


def open_pool(database_url: str) -> None:
    """Create the connection pool and wait until the database is reachable.

    Raises:
        psycopg_pool.PoolTimeout: if no connection can be made within 10 s
            (e.g. the Docker container is not running).
    """
    global _pool
    _pool = ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=5,
        # dict_row: rows come back as {"id": 1, "filename": ...} instead of tuples.
        kwargs={"row_factory": dict_row},
        configure=_configure_connection,
        open=True,
    )
    _pool.wait(timeout=10)  # fail fast at startup instead of on the first request


def close_pool() -> None:
    """Close all pooled connections (called on app shutdown)."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def get_db() -> Iterator[psycopg.Connection]:
    """FastAPI dependency: lend one connection for the duration of a request.

    `pool.connection()` is a context manager that:
    - COMMITs if the request handler finishes normally,
    - ROLLBACKs if it raises an exception,
    - then returns the connection to the pool.
    """
    if _pool is None:
        raise RuntimeError("Database pool is not open. Did the app start correctly?")
    with _pool.connection() as conn:
        yield conn
