-- RMIT Course Assistant: database schema.
-- Docker runs this file automatically the FIRST time the database volume is created.
-- To re-run it from scratch:  docker compose down -v && docker compose up -d

-- pgvector adds the `vector` column type and distance operators (<=> etc.).
CREATE EXTENSION IF NOT EXISTS vector;

-- Note on ids: `BIGINT GENERATED ALWAYS AS IDENTITY` is the modern,
-- SQL-standard replacement for SERIAL. Postgres creates the sequence for us.

-- ---------------------------------------------------------------------------
-- users: we have no login yet; a single demo user is inserted at the bottom.
-- ---------------------------------------------------------------------------
CREATE TABLE users (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email       TEXT        NOT NULL UNIQUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- documents: one row per uploaded PDF.
-- ON DELETE CASCADE: deleting a user deletes their documents automatically.
-- ---------------------------------------------------------------------------
CREATE TABLE documents (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id      BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename     TEXT        NOT NULL,
    num_pages    INT         NOT NULL CHECK (num_pages >= 0),
    uploaded_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- chunks: small pieces of text from a document, plus their embedding.
-- vector(384) because multilingual-e5-small outputs 384 numbers per text.
-- Deleting a document deletes all its chunks (CASCADE).
-- ---------------------------------------------------------------------------
CREATE TABLE chunks (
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
CREATE TABLE conversations (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE messages (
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
CREATE TABLE feedback (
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
CREATE INDEX idx_documents_user_id         ON documents (user_id);
CREATE INDEX idx_chunks_document_id        ON chunks (document_id);
CREATE INDEX idx_conversations_user_id     ON conversations (user_id);
CREATE INDEX idx_messages_conversation_id  ON messages (conversation_id);

-- HNSW = approximate nearest-neighbour index. `vector_cosine_ops` means the
-- index speeds up queries that ORDER BY embedding <=> query_vector
-- (<=> is pgvector's cosine DISTANCE operator: 0 = same direction).
CREATE INDEX idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- ---------------------------------------------------------------------------
-- Seed data: one demo user (id = 1) until we add real accounts.
-- ---------------------------------------------------------------------------
INSERT INTO users (email) VALUES ('demo@example.com');
