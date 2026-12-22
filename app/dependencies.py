"""Builds the services once and hands them to routes (swap any of them out in tests)."""
from dataclasses import dataclass

from fastapi import Request

from app.config import Settings
from app.database.db import Database
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.insight_service import InsightService
from app.services.llm_service import LLMService
from app.services.rag_service import RagService
from app.services.reranking_service import Reranker
from app.services.retrieval_service import RetrievalService
from app.services.vector_store import VectorStore


@dataclass
class Services:
    settings: Settings
    db: Database
    store: VectorStore
    llm: LLMService
    documents: DocumentService
    rag: RagService
    insights: InsightService

    def options(self) -> dict:
        """Settings the user can change in the UI, falling back to .env values."""
        base = {"top_k": self.settings.top_k, "rerank_enabled": self.settings.rerank_enabled,
                "query_rewrite_enabled": self.settings.query_rewrite_enabled}
        return base | {k: v for k, v in self.db.get_app_settings().items() if k in base}


def build_services(settings: Settings, embedder=None, llm=None, reranker=None, store=None) -> Services:
    db = Database(settings.database_path)
    store = store or VectorStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value(),
                                 settings.qdrant_path, settings.collection_name, settings.embedding_dim)
    embedder = embedder or EmbeddingService(settings.embedding_model, settings.embedding_dim)
    llm = llm or LLMService(settings)
    reranker = reranker or Reranker(settings.reranker_model)
    retrieval = RetrievalService(settings, store, embedder, reranker, llm)
    return Services(settings, db, store, llm,
                    DocumentService(settings, db, store, embedder),
                    RagService(retrieval, llm),
                    InsightService(db, retrieval, llm))


def get_services(request: Request) -> Services:
    return request.app.state.services
