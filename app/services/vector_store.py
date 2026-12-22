"""Every Qdrant operation. All reads require a document_id, which enforces isolation."""
import logging
import uuid
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Lock

from qdrant_client import QdrantClient, models

from app.errors import ServiceUnavailable
from app.services.chunking import Chunk
from app.services.embedding_service import sparse_document, sparse_query

log = logging.getLogger(__name__)
DENSE, SPARSE = "dense", "bm25"
BATCH = 64


@dataclass
class Hit:
    point_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    clause: str | None
    dense_score: float | None = None  # cosine similarity
    fusion_score: float = 0.0  # reciprocal rank fusion
    rerank_score: float | None = None


def _hit(point) -> Hit:
    p = point.payload
    return Hit(str(point.id), p["document_id"], p["document_name"], p["page_number"],
               p["chunk_index"], p["chunk_text"], p.get("clause"))


class VectorStore:
    def __init__(self, url: str = "", api_key: str = "", path=None, collection: str = "legallens_documents", dim: int = 384):
        self.url, self.api_key, self.path = url, api_key, path
        self.collection, self.dim = collection, dim
        self.mode = "server" if url else "local"
        self._client = None
        self._ready = False
        self._init_lock = Lock()
        self._io_lock = Lock() if self.mode == "local" else None  # local mode is not thread safe

    def _guard(self):
        return self._io_lock or nullcontext()

    def _call(self, action: str, fn):
        try:
            client = self._connect()
            with self._guard():
                return fn(client)
        except ServiceUnavailable:
            raise
        except Exception as exc:
            log.warning("Qdrant %s failed: %s", action, exc)
            raise ServiceUnavailable(f"The vector database is unavailable ({action} failed).") from exc

    def _connect(self) -> QdrantClient:
        with self._init_lock:
            if self._client is None:
                if self.url:
                    self._client = QdrantClient(url=self.url, api_key=self.api_key or None, timeout=30)
                elif str(self.path) == ":memory:":
                    self._client = QdrantClient(":memory:")
                else:
                    self._client = QdrantClient(path=str(self.path))
            if not self._ready:
                self._ensure_collection(self._client)
                self._ready = True
        return self._client

    def _ensure_collection(self, client):
        """Create once; never drop or recreate an existing collection."""
        if not client.collection_exists(self.collection):
            client.create_collection(
                self.collection,
                vectors_config={DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        else:
            params = client.get_collection(self.collection).config.params
            dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
            if dense is None or dense.size != self.dim or SPARSE not in (params.sparse_vectors or {}):
                raise ServiceUnavailable(
                    f"Collection '{self.collection}' exists with a different layout. Set a new COLLECTION_NAME."
                )
        # Qdrant Cloud requires an index on fields used in filters. Safe to repeat.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # local mode warns that indexes have no effect
            client.create_payload_index(self.collection, "document_id", models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _filter(document_id: str) -> models.Filter:
        if not document_id:
            raise ValueError("document_id is required")
        return models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))])

    def upsert_chunks(self, document_id: str, document_name: str, chunks: list[Chunk],
                      vectors: list[list[float]], uploaded_at: str = ""):
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk needs exactly one embedding")
        points = []
        for chunk, vector in zip(chunks, vectors):
            indices, values = sparse_document(chunk.text)
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.UUID(document_id), str(chunk.chunk_index))),
                vector={DENSE: vector, SPARSE: models.SparseVector(indices=indices, values=values)},
                payload={
                    "document_id": document_id, "document_name": document_name,
                    "page_number": chunk.page_number, "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.text, "clause": chunk.clause, "uploaded_at": uploaded_at,
                },
            ))
        for start in range(0, len(points), BATCH):
            batch = points[start:start + BATCH]
            self._call("insert", lambda c: c.upsert(self.collection, points=batch, wait=True))

    def hybrid_search(self, document_id: str, query_text: str, query_vector: list[float], limit: int = 20) -> list[Hit]:
        """Dense + BM25 fused with Reciprocal Rank Fusion, plus cosine scores for thresholding."""
        where = self._filter(document_id)
        indices, values = sparse_query(query_text)
        prefetch = [models.Prefetch(query=query_vector, using=DENSE, filter=where, limit=limit)]
        if indices:
            prefetch.append(models.Prefetch(
                query=models.SparseVector(indices=indices, values=values), using=SPARSE, filter=where, limit=limit))
        requests = [
            models.QueryRequest(prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
                                filter=where, limit=limit, with_payload=True),
            models.QueryRequest(query=query_vector, using=DENSE, filter=where, limit=limit * 2, with_payload=False),
        ]
        fused, dense = self._call("search", lambda c: c.query_batch_points(self.collection, requests=requests))
        cosine = {str(p.id): p.score for p in dense.points}
        hits = []
        for point in fused.points:
            hit = _hit(point)
            hit.fusion_score, hit.dense_score = point.score, cosine.get(hit.point_id)
            hits.append(hit)
        return hits

    def all_chunks(self, document_id: str) -> list[Hit]:
        where = self._filter(document_id)

        def scroll(client):
            found, offset = [], None
            while True:
                points, offset = client.scroll(self.collection, scroll_filter=where, limit=256,
                                               offset=offset, with_payload=True, with_vectors=False)
                found.extend(_hit(p) for p in points)
                if offset is None:
                    return sorted(found, key=lambda h: h.chunk_index)

        return self._call("read", scroll)

    def count(self, document_id: str) -> int:
        where = self._filter(document_id)
        return self._call("count", lambda c: c.count(self.collection, count_filter=where, exact=True).count)

    def delete_document(self, document_id: str):
        selector = models.FilterSelector(filter=self._filter(document_id))
        self._call("delete", lambda c: c.delete(self.collection, points_selector=selector, wait=True))

    def ping(self) -> dict:
        info = self._call("status check", lambda c: c.get_collection(self.collection))
        return {"points": info.points_count}

    def close(self):
        if self._client:
            self._client.close()
