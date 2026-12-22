"""All SQL lives here. One short-lived connection per operation keeps threading simple."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.database.models import SCHEMA
from app.errors import ConflictError


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """Commit on success, roll back on any error, always close."""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _all(self, sql: str, params=()) -> list[dict]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params)]

    def _one(self, sql: str, params=()) -> dict | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    def _run(self, sql: str, params=()) -> int:
        with self.connect() as conn:
            return conn.execute(sql, params).rowcount

    # ---- documents ----
    def create_document(self, doc_id, name, sha256, size_bytes, page_count):
        try:
            self._run(
                "INSERT INTO documents (id, name, sha256, size_bytes, page_count, status, stage, uploaded_at) "
                "VALUES (?, ?, ?, ?, ?, 'processing', 'extracting', ?)",
                (doc_id, name, sha256, size_bytes, page_count, now()),
            )
        except sqlite3.IntegrityError as exc:
            raise ConflictError("This document has already been uploaded.") from exc

    def get_document(self, doc_id):
        return self._one("SELECT * FROM documents WHERE id = ?", (doc_id,))

    def find_by_hash(self, sha256):
        return self._one("SELECT * FROM documents WHERE sha256 = ?", (sha256,))

    def list_documents(self):
        return self._all("SELECT * FROM documents ORDER BY uploaded_at DESC")

    def update_document(self, doc_id, **fields):
        allowed = {"status", "stage", "error", "warning", "chunk_count"}
        if not fields or set(fields) - allowed:
            raise ValueError(f"Unsupported fields: {fields}")
        columns = ", ".join(f"{k} = ?" for k in fields)
        self._run(f"UPDATE documents SET {columns} WHERE id = ?", (*fields.values(), doc_id))

    def delete_document(self, doc_id):
        self._run("DELETE FROM documents WHERE id = ?", (doc_id,))  # cascades

    def fail_interrupted_jobs(self):
        """A restart kills background jobs, so anything still 'in progress' has failed."""
        self._run(
            "UPDATE documents SET status='failed', stage=NULL, "
            "error='Processing was interrupted. Upload the file again.' WHERE status='processing'"
        )
        self._run("UPDATE insights SET status='failed', error='Generation was interrupted.' WHERE status='generating'")

    # ---- conversations ----
    def create_conversation(self, document_id, title="New conversation"):
        conv_id, stamp = str(uuid.uuid4()), now()
        self._run("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)", (conv_id, document_id, title[:80], stamp, stamp))
        return self.get_conversation(conv_id)

    def get_conversation(self, conv_id):
        return self._one("SELECT * FROM conversations WHERE id = ?", (conv_id,))

    def list_conversations(self, document_id=None, limit=100):
        where = "WHERE c.document_id = ?" if document_id else ""
        params = (document_id, limit) if document_id else (limit,)
        return self._all(
            "SELECT c.*, d.name AS document_name, "
            "(SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
            f"FROM conversations c JOIN documents d ON d.id = c.document_id {where} "
            "ORDER BY c.updated_at DESC LIMIT ?",
            params,
        )

    def delete_conversation(self, conv_id) -> bool:
        return self._run("DELETE FROM conversations WHERE id = ?", (conv_id,)) > 0

    def clear_conversations(self) -> int:
        return self._run("DELETE FROM conversations")

    def add_exchange(self, conv_id, question, answer, meta: dict):
        """Question and answer are saved in one transaction: never one without the other."""
        stamp = now()
        with self.connect() as conn:
            conn.execute(
                "UPDATE conversations SET updated_at = ?, "
                "title = CASE WHEN title = 'New conversation' THEN ? ELSE title END WHERE id = ?",
                (stamp, question[:80], conv_id),
            )
            conn.executemany(
                "INSERT INTO messages (conversation_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                [(conv_id, "user", question, None, stamp), (conv_id, "assistant", answer, json.dumps(meta), stamp)],
            )

    def get_messages(self, conv_id):
        rows = self._all("SELECT role, content, meta, created_at FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,))
        for row in rows:
            row["meta"] = json.loads(row["meta"]) if row["meta"] else None
        return rows

    # ---- insights ----
    def get_insights(self, document_id):
        row = self._one("SELECT * FROM insights WHERE document_id = ?", (document_id,))
        if row:
            row["data"] = json.loads(row["data"])
        return row

    def save_insights(self, document_id, status, data: dict, error=None):
        self._run(
            "INSERT INTO insights VALUES (?, ?, ?, ?, ?) ON CONFLICT(document_id) DO UPDATE SET "
            "status=excluded.status, data=excluded.data, error=excluded.error, updated_at=excluded.updated_at",
            (document_id, status, json.dumps(data), error, now()),
        )

    # ---- settings ----
    def get_app_settings(self) -> dict:
        return {r["key"]: json.loads(r["value"]) for r in self._all("SELECT * FROM app_settings")}

    def set_app_settings(self, values: dict):
        with self.connect() as conn:
            conn.executemany(
                "INSERT INTO app_settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(k, json.dumps(v)) for k, v in values.items()],
            )
