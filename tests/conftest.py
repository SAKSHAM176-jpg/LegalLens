"""Shared fixtures. Tests never download models or call external services."""
import hashlib
import math
import re

import pymupdf
import pytest

from app.config import Settings

PAGES = [
    "RENTAL AGREEMENT\n\nThis agreement is made between Asha Rao (Landlord) and Vikram Shah (Tenant).\n\n"
    "1. RENT\n\nThe monthly rent is Rs. 25,000, payable on or before the 5th day of each month.",
    "7. SECURITY DEPOSIT\n\n7.1 The Tenant shall pay a security deposit of Rs. 75,000.\n"
    "The deposit is refundable within 30 days after vacating, less any damages.",
    "8. TERMINATION\n\n8.2 Either party may terminate this agreement by giving 30 days written notice.\n"
    "A tenant leaving without notice forfeits one month of rent.",
]


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox((50, 50, 545, 790), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class FakeEmbedder:
    """Deterministic bag-of-words vectors: similar wording gives similar vectors."""

    def embed(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)

    @staticmethod
    def _vector(text):
        vector = [0.0] * 384
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        groq_api_key="test-key",
        qdrant_url="",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        upload_dir=str(tmp_path / "uploads"),
        qdrant_local_path=str(tmp_path / "qdrant"),
        similarity_threshold=0.1,
        rerank_enabled=False,
    )


@pytest.fixture
def pdf_bytes():
    return make_pdf(PAGES)
