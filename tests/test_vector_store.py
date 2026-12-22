import uuid

import pytest

from app.errors import ServiceUnavailable
from app.services.chunking import Chunk
from app.services.embedding_service import sparse_document, sparse_query, tokenize
from app.services.vector_store import VectorStore
from tests.conftest import FakeEmbedder

DOC_A, DOC_B = str(uuid.uuid4()), str(uuid.uuid4())


def add(store, doc_id, texts):
    chunks = [Chunk(i + 1, i, t, f"Clause {i + 1}") for i, t in enumerate(texts)]
    store.upsert_chunks(doc_id, "x.pdf", chunks, FakeEmbedder().embed(texts))


@pytest.fixture
def store():
    s = VectorStore(path=":memory:")
    add(s, DOC_A, ["The notice period is 30 days.", "Monthly rent is Rs 25000.", "Pets are not allowed."])
    add(s, DOC_B, ["The notice period is 90 days.", "Salary is paid monthly."])
    yield s
    s.close()


def search(store, doc_id, query, limit=5):
    return store.hybrid_search(doc_id, query, FakeEmbedder().embed_query(query), limit)


def test_insert_and_similarity_retrieval(store):
    assert store.count(DOC_A) == 3
    top = search(store, DOC_A, "what is the notice period")[0]
    assert top.page_number == 1 and "30 days" in top.text
    assert top.clause == "Clause 1" and 0 < top.dense_score <= 1.0001 and top.fusion_score > 0


def test_results_never_cross_documents(store):
    for doc_id in (DOC_A, DOC_B):
        assert {h.document_id for h in search(store, doc_id, "notice period salary rent", 50)} == {doc_id}


def test_document_id_is_mandatory(store):
    with pytest.raises(ValueError):
        search(store, "", "rent")


def test_reinsert_is_idempotent_and_delete_is_scoped(store):
    add(store, DOC_A, ["The notice period is 30 days."])
    assert store.count(DOC_A) == 3
    store.delete_document(DOC_A)
    assert (store.count(DOC_A), store.count(DOC_B)) == (0, 2)


def test_existing_collection_is_reused_and_checked(tmp_path):
    first = VectorStore(path=tmp_path / "q")
    add(first, DOC_A, ["hello world"])
    first.close()
    again = VectorStore(path=tmp_path / "q")
    assert again.count(DOC_A) == 1
    again.close()
    wrong = VectorStore(path=tmp_path / "q", dim=128)
    with pytest.raises(ServiceUnavailable):
        wrong.ping()


def test_unreachable_server_raises_clean_error():
    with pytest.raises(ServiceUnavailable):
        VectorStore(url="http://127.0.0.1:1").ping()


def test_bm25_vectors():
    assert tokenize("The penalties for Clause 8.2: Rs. 25,000") == ["penalty", "clause", "8.2", "rs", "25000"]
    ids, values = sparse_document("rent rent deposit")
    assert len(ids) == 2 and max(values) > min(values)
    assert set(sparse_query("deposit")[0]) <= set(ids)
