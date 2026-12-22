"""SQLite schema. Embeddings are deliberately absent: they live only in Qdrant."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    owner_id     TEXT NOT NULL DEFAULT 'local',   -- hook for future authentication
    name         TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    size_bytes   INTEGER NOT NULL,
    page_count   INTEGER NOT NULL,
    chunk_count  INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL,                   -- processing | ready | failed | delete_failed
    stage        TEXT,                            -- extracting | chunking | embedding | indexing
    error        TEXT,
    warning      TEXT,
    uploaded_at  TEXT NOT NULL,
    UNIQUE (owner_id, sha256)
);

CREATE TABLE IF NOT EXISTS conversations (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    title        TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    meta            TEXT,                         -- JSON: citations, rewritten query, flags
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS insights (
    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    status      TEXT NOT NULL,                    -- generating | ready | failed
    data        TEXT NOT NULL DEFAULT '{}',       -- JSON, saved section by section
    error       TEXT,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conv_doc ON conversations(document_id);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id);
"""
