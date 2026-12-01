-- RMIT Course Assistant: database schema.
-- This file is IDEMPOTENT: running it again changes nothing ("IF NOT EXISTS",
-- "ON CONFLICT DO NOTHING"). The API runs it at every startup (app/db.py),
-- which is how the schema gets created on Render. Docker also runs it once
-- when the local database volume is first created.
-- To start completely fresh locally:  docker compose down -v && docker compose up -d

-- pgvector adds the `vector` column type and distance operators (<=> etc.).
CREATE EXTENSION IF NOT EXISTS vector;

-- Note on ids: `BIGINT GENERATED ALWAYS AS IDENTITY` is the modern,
-- SQL-standard replacement for SERIAL. Postgres creates the sequence for us.

-- ---------------------------------------------------------------------------
-- users: we have no login yet; a single demo user is inserted at the bottom.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email       TEXT        NOT NULL UNIQUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- documents: one row per uploaded PDF.
-- ON DELETE CASCADE: deleting a user deletes their documents automatically.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id      BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename     TEXT        NOT NULL,
    num_pages    INT         NOT NULL CHECK (num_pages >= 0),
    uploaded_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Which embedding model produced this document's vectors (added in Phase 6).
-- Vectors from different models live in different "spaces" and can't be
-- compared, so search only looks at documents made with the active model.
-- ADD COLUMN IF NOT EXISTS = a tiny "migration" that is safe to re-run;
-- the DEFAULT fills in existing rows (all made with the local e5 model).
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS embedding_model TEXT NOT NULL
    DEFAULT 'local:intfloat/multilingual-e5-small';

-- SHA-256 "fingerprint" of the document's extracted text, to refuse uploading
-- the same document twice (its chunks would otherwise appear twice in every
-- search). Text, not file bytes: a re-exported PDF has new bytes, same text.
-- Older rows have NULL; the index only covers rows that have a hash.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_user_hash
    ON documents (user_id, content_hash) WHERE content_hash IS NOT NULL;

-- ---------------------------------------------------------------------------
-- chunks: small pieces of text from a document, plus their embedding.
-- vector(384) because multilingual-e5-small outputs 384 numbers per text.
-- Deleting a document deletes all its chunks (CASCADE).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  BIGINT      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number  INT         NOT NULL CHECK (page_number >= 1),  -- 1-based, like a PDF viewer
    chunk_index  INT         NOT NULL CHECK (chunk_index >= 0),  -- order within the document
    content      TEXT        NOT NULL,
    embedding    vector(384) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- ---------------------------------------------------------------------------
-- conversations + messages: chat history.
-- `sources` stores the citations for an assistant answer as JSON, e.g.
--   [{"filename": "COSC2123_guide.pdf", "page": 4, "chunk_id": 17}]
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conversations (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id  BIGINT      NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT        NOT NULL,
    sources          JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- feedback: thumbs up (1) / down (-1) on an assistant message.
-- UNIQUE(message_id): one rating per answer; clicking again updates it.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    message_id  BIGINT      NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    rating      SMALLINT    NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Indexes
-- Postgres does NOT index foreign-key columns automatically, so we add them
-- for the lookups we do often ("all chunks of document X", etc.).
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_documents_user_id         ON documents (user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id        ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_conversations_user_id     ON conversations (user_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation_id  ON messages (conversation_id);

-- HNSW = approximate nearest-neighbour index. `vector_cosine_ops` means the
-- index speeds up queries that ORDER BY embedding <=> query_vector
-- (<=> is pgvector's cosine DISTANCE operator: 0 = same direction).
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- Seed data: one demo user (id = 1) until we add real accounts.
-- ---------------------------------------------------------------------------
INSERT INTO users (email) VALUES ('demo@example.com')
    ON CONFLICT (email) DO NOTHING;   -- already there on later runs
