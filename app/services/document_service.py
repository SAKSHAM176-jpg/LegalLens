"""Upload, indexing and deletion: the operations that touch files, SQLite and Qdrant together."""
import hashlib
import logging
import re
import uuid
from pathlib import Path

from app.errors import AppError, ConflictError, NotFoundError, ServiceUnavailable
from app.services import pdf_processor
from app.services.chunking import chunk_pages

log = logging.getLogger(__name__)


def safe_name(filename: str) -> str:
    """Display name only. The file on disk is named by document ID, never by user input."""
    name = Path((filename or "").replace("\\", "/")).name
    return re.sub(r"[^\w .()\-]", "_", name).strip(" .")[-120:] or "document.pdf"


class DocumentService:
    def __init__(self, settings, db, store, embedder):
        self.settings, self.db, self.store, self.embedder = settings, db, store, embedder

    def get(self, document_id: str) -> dict:
        doc = self.db.get_document(document_id)
        if not doc:
            raise NotFoundError("Document not found.")
        return doc

    def file_path(self, document_id: str) -> Path:
        self.get(document_id)  # only IDs we issued ever become paths
        return self.settings.upload_path / f"{document_id}.pdf"

    def register(self, filename: str, data: bytes) -> dict:
        """Validate, save and record a new upload. Indexing happens afterwards."""
        name = safe_name(filename)
        pages = pdf_processor.validate_upload(filename or "", data, self.settings.max_upload_mb, self.settings.max_pages)
        digest = hashlib.sha256(data).hexdigest()
        existing = self.db.find_by_hash(digest)
        if existing:
            if existing["status"] != "failed":
                raise ConflictError("This document has already been uploaded.", document_id=existing["id"])
            self.delete(existing["id"])  # a failed upload may be retried
        document_id = str(uuid.uuid4())
        self.settings.upload_path.mkdir(parents=True, exist_ok=True)
        path = self.settings.upload_path / f"{document_id}.pdf"
        path.write_bytes(data)
        try:
            self.db.create_document(document_id, name, digest, len(data), pages)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return self.db.get_document(document_id)

    def process(self, document_id: str):
        """Background job. 'ready' is set only after Qdrant confirms every chunk."""
        doc = self.db.get_document(document_id)
        if not doc:
            return
        try:
            pages = pdf_processor.extract_pages(self.settings.upload_path / f"{document_id}.pdf")
            self.db.update_document(document_id, stage="chunking", warning=pdf_processor.scanned_warning(pages))
            chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            self.db.update_document(document_id, stage="embedding")
            vectors = self.embedder.embed([c.text for c in chunks])
            self.db.update_document(document_id, stage="indexing")
            self.store.upsert_chunks(document_id, doc["name"], chunks, vectors, doc["uploaded_at"])
            if self.store.count(document_id) != len(chunks):
                raise ServiceUnavailable("Indexing was incomplete.")
            self.db.update_document(document_id, status="ready", stage=None, error=None, chunk_count=len(chunks))
        except Exception as exc:
            if not isinstance(exc, AppError):
                log.exception("Processing failed for %s", document_id)
            message = exc.message if isinstance(exc, AppError) else "Unexpected error while processing."
            try:
                self.store.delete_document(document_id)  # remove partial points
            except AppError:
                log.warning("Partial points for %s remain; deleting the document removes them.", document_id)
            self.db.update_document(document_id, status="failed", stage=None, error=message)

    def delete(self, document_id: str):
        """Vectors first: if Qdrant is down, nothing else is removed and the user can retry."""
        doc = self.get(document_id)
        if doc["status"] == "processing":
            raise ConflictError("Wait for processing to finish before deleting.")
        insights = self.db.get_insights(document_id)
        if insights and insights["status"] == "generating":
            raise ConflictError("Wait for insight generation to finish before deleting.")
        try:
            self.store.delete_document(document_id)
        except ServiceUnavailable as exc:
            self.db.update_document(document_id, status="delete_failed", error=exc.message)
            raise ServiceUnavailable("Could not delete: the vector database is unreachable. Nothing was removed; try again.") from exc
        try:
            (self.settings.upload_path / f"{document_id}.pdf").unlink(missing_ok=True)
        except OSError as exc:
            self.db.update_document(document_id, status="delete_failed", error="The stored PDF could not be removed.")
            raise AppError("The PDF file could not be removed. Try again.") from exc
        self.db.delete_document(document_id)  # cascades to conversations, messages, insights
