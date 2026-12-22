"""Query rewriting, hybrid retrieval, reranking, thresholding and context construction."""
import logging
import re

from app.errors import LLMError
from app.services.vector_store import Hit

log = logging.getLogger(__name__)

REFERENCES = re.compile(r"\b(it|its|that|this|those|these|they|them|he|she|there|same|above|instead|also)\b|^(and|what if|what about|so|then)\b", re.I)
# Only requests about the whole document; "summarize the termination clause" is a normal search.
_WHOLE = r"(?:(?:this|the|my|that)\s+)?(?:(?:whole|entire|full)\s+)?(?:(?:rental|lease|employment|service|insurance)\s+)?(?:document|agreement|contract|policy|it|this)"
OVERVIEW = re.compile(
    rf"^\s*(?:(?:please|can you|could you)\s+)?(?:summari[sz]e\s+{_WHOLE}"
    rf"|(?:give me\s+)?(?:a\s+|an\s+)?(?:summary|overview)(?:\s+of\s+{_WHOLE})?"
    rf"|what\s+is\s+{_WHOLE}\s+about)(?:\s+for me)?(?:\s+please)?\s*[.?!]*\s*$", re.I)


def needs_rewrite(question: str, history: list[dict]) -> bool:
    return bool(history) and (len(question.split()) <= 7 or bool(REFERENCES.search(question)))


class RetrievalService:
    def __init__(self, settings, store, embedder, reranker, llm):
        self.settings, self.store = settings, store
        self.embedder, self.reranker, self.llm = embedder, reranker, llm

    def rewrite_query(self, question: str, history: list[dict], enabled: bool = True) -> str:
        """history holds messages of one conversation, which belongs to one document."""
        if not enabled or not needs_rewrite(question, history):
            return question
        try:
            return self.llm.rewrite_query(question, history)
        except LLMError as exc:
            log.warning("Query rewrite failed: %s", exc.message)
            previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            return f"{previous} {question}".strip()

    def retrieve(self, document_id: str, query: str, top_k: int, rerank: bool) -> list[Hit]:
        """Return only passages that pass the relevance gate (possibly none)."""
        hits = self.store.hybrid_search(document_id, query, self.embedder.embed_query(query),
                                        self.settings.candidate_k)
        scores = self.reranker.score(query, [h.text for h in hits]) if rerank else None
        if scores is not None:
            for hit, score in zip(hits, scores):
                hit.rerank_score = score
            hits.sort(key=lambda h: h.rerank_score, reverse=True)
        return [h for h in hits if self._relevant(h)][:top_k]

    def _relevant(self, hit: Hit) -> bool:
        if hit.rerank_score is not None and hit.rerank_score >= self.settings.rerank_threshold:
            return True
        return (hit.dense_score or 0.0) >= self.settings.similarity_threshold

    def overview(self, document_id: str) -> list[Hit]:
        """'Summarize this' matches no particular passage, so sample the whole document evenly."""
        chunks = self.store.all_chunks(document_id)
        if not chunks:
            return []
        budget = max(1, self.settings.max_context_chars // self.settings.chunk_size)
        if len(chunks) <= budget:
            return chunks
        step = (len(chunks) - 1) / max(budget - 1, 1)
        return [chunks[i] for i in sorted({round(n * step) for n in range(budget)})]

    def fit_context(self, hits: list[Hit], max_chars: int | None = None) -> list[Hit]:
        budget, chosen = max_chars or self.settings.max_context_chars, []
        for hit in hits:
            if chosen and len(hit.text) > budget:
                break
            chosen.append(hit)
            budget -= len(hit.text)
        return chosen
