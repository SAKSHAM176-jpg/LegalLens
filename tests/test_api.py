import json

import pytest
from fastapi.testclient import TestClient

from app.errors import RateLimited, ServiceUnavailable
from app.main import create_app
from app.services.llm_service import LLMService
from tests.conftest import FakeEmbedder, make_pdf


class FakeLLM(LLMService):
    """Cites whichever retrieved passage mentions the notice period."""

    def __init__(self, settings):
        super().__init__(settings, client=object())
        self.fail = None
        self.seen = []

    def answer(self, question, hits, history):
        if self.fail:
            raise self.fail
        self.seen.append({h.document_id for h in hits})
        for i, h in enumerate(hits, 1):
            if "written notice" in h.text:
                return {"found": True, "answer": f"You must give 30 days written notice [S{i}].",
                        "citations": [{"source": f"S{i}", "quote": "30 days written notice"}]}
        return {"found": False}

    def rewrite_query(self, question, history):
        return "notice period for termination"

    def extract_insights(self, sections, hits):
        return {"sections": {k: [{"text": "A fact", "source": "S1", "quote": hits[0].text[:20]},
                                 {"text": "Invented", "source": "S99", "quote": "x"}] for k in sections}}


@pytest.fixture
def client(settings):
    llm = FakeLLM(settings)
    with TestClient(create_app(settings, embedder=FakeEmbedder(), llm=llm)) as c:
        c.llm = llm
        yield c


def upload(client, data, name="Rental.pdf"):
    return client.post("/api/documents/upload", files={"file": (name, data, "application/pdf")})


def ready(client, data, name="Rental.pdf"):
    doc = upload(client, data, name)
    assert doc.status_code == 202, doc.text
    return client.get(f"/api/documents/{doc.json()['id']}").json()


def test_upload_processes_to_ready(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    assert doc["status"] == "ready" and doc["page_count"] == 3 and doc["chunk_count"] >= 3
    assert "sha256" not in doc
    assert client.get("/api/documents").json()[0]["id"] == doc["id"]


def test_duplicate_and_bad_uploads(client, pdf_bytes):
    first = ready(client, pdf_bytes)
    again = upload(client, pdf_bytes)
    assert again.status_code == 409 and again.json()["document_id"] == first["id"]
    assert upload(client, b"hello", "a.pdf").status_code == 400
    assert upload(client, pdf_bytes, "a.exe").status_code == 400
    assert client.post("/api/documents/upload").status_code == 422


def test_path_traversal_name_is_harmless(client, settings, pdf_bytes):
    doc = ready(client, pdf_bytes, "../../etc/evil.pdf")
    assert doc["name"] == "evil.pdf"
    assert [p.name for p in settings.upload_path.iterdir()] == [f"{doc['id']}.pdf"]


def test_scanned_pdf_fails_and_can_be_retried(client):
    data = make_pdf([""])
    doc = ready(client, data)
    assert doc["status"] == "failed" and "scanned" in doc["error"]
    assert upload(client, data).status_code == 202


def test_embedding_failure_never_marks_ready(client, pdf_bytes, monkeypatch):
    def broken(_):
        raise ServiceUnavailable("Embedding generation failed.")

    monkeypatch.setattr(client.app.state.services.documents.embedder, "embed", broken)
    doc = ready(client, pdf_bytes)
    assert (doc["status"], doc["error"]) == ("failed", "Embedding generation failed.")
    assert client.post(f"/api/chat/{doc['id']}", json={"question": "hi"}).status_code == 409


def test_chat_history_and_citations(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    first = client.post(f"/api/chat/{doc['id']}", json={"question": "What is the written notice period?"}).json()
    assert first["supported"] and first["citations"][0]["page_number"] == 3
    conv = first["conversation_id"]
    second = client.post(f"/api/chat/{doc['id']}",
                         json={"question": "What if I don't?", "conversation_id": conv}).json()
    assert second["rewritten_query"] == "notice period for termination"
    saved = client.get(f"/api/conversations/{doc['id']}/{conv}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"] * 2
    assert saved["messages"][1]["meta"]["citations"][0]["page_number"] == 3
    assert client.get(f"/api/conversations/{doc['id']}").json()[0]["message_count"] == 4
    assert client.delete(f"/api/conversations/{conv}").status_code == 204
    assert client.delete(f"/api/conversations/{conv}").status_code == 404


def test_conversations_cannot_cross_documents(client, pdf_bytes):
    a = ready(client, pdf_bytes)
    b = ready(client, make_pdf(["Employment contract. Either side gives 90 days written notice."]), "Job.pdf")
    conv = client.post(f"/api/chat/{a['id']}", json={"question": "written notice?"}).json()["conversation_id"]
    wrong = client.post(f"/api/chat/{b['id']}", json={"question": "and?", "conversation_id": conv})
    assert wrong.status_code == 404
    assert client.get(f"/api/conversations/{b['id']}/{conv}").status_code == 404
    client.post(f"/api/chat/{b['id']}", json={"question": "written notice?"})
    assert client.llm.seen == [{a["id"]}, {b["id"]}]


def test_llm_failure_saves_nothing(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    client.llm.fail = RateLimited("Groq's rate limit was reached.", 12)
    response = client.post(f"/api/chat/{doc['id']}", json={"question": "written notice period?"})
    assert response.status_code == 429 and response.headers["retry-after"] == "13"
    assert client.get(f"/api/conversations/{doc['id']}").json() == []


def test_delete_removes_everything(client, settings, pdf_bytes):
    doc = ready(client, pdf_bytes)
    client.post(f"/api/chat/{doc['id']}", json={"question": "written notice?"})
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.app.state.services.store.count(doc["id"]) == 0
    assert list(settings.upload_path.iterdir()) == []
    assert client.get("/api/conversations").json() == []
    assert client.get(f"/api/documents/{doc['id']}").status_code == 404


def test_delete_keeps_record_when_qdrant_is_down(client, settings, pdf_bytes, monkeypatch):
    doc = ready(client, pdf_bytes)
    store = client.app.state.services.store

    def down(_):
        raise ServiceUnavailable("down")

    monkeypatch.setattr(store, "delete_document", down)
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 503
    assert client.get(f"/api/documents/{doc['id']}").json()["status"] == "delete_failed"
    assert len(list(settings.upload_path.iterdir())) == 1
    monkeypatch.undo()
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204


def test_insights(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    url = f"/api/documents/{doc['id']}/insights"
    assert client.get(url).json()["status"] == "not_generated"
    assert client.post(url).status_code == 202
    body = client.get(url).json()
    assert body["status"] == "ready" and len(body["sections"]) == 9
    for section in body["sections"].values():
        assert [i["text"] for i in section["items"]] == ["A fact"]
        assert section["items"][0]["source"]["page_number"] >= 1


def test_insights_wait_out_rate_limits(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    service = client.app.state.services.insights
    real, waits, calls = client.llm.extract_insights, [], []

    def flaky(sections, hits):
        calls.append(1)
        if len(calls) == 1:
            raise RateLimited("slow", 5)
        return real(sections, hits)

    client.llm.extract_insights, service.sleep = flaky, waits.append
    client.post(f"/api/documents/{doc['id']}/insights")
    assert waits == [6] and client.get(f"/api/documents/{doc['id']}/insights").json()["status"] == "ready"


def test_page_render_and_highlights(client, pdf_bytes):
    doc = ready(client, pdf_bytes)
    base = f"/api/documents/{doc['id']}"
    assert client.get(f"{base}/pages/3.png").headers["content-type"] == "image/png"
    assert client.get(f"{base}/pages/9.png").status_code == 404
    source = client.post(f"/api/chat/{doc['id']}", json={"question": "written notice?"}).json()["citations"][0]
    assert client.get(f"{base}/highlights?page={source['page_number']}&chunk={source['chunk_index']}").json()["rects"]
    assert client.get(f"{base}/file").headers["content-type"] == "application/pdf"


def test_errors_and_security(client, settings):
    assert client.get("/api/documents/nope").status_code == 404
    assert client.get("/api/documents/nope/file").status_code == 404
    assert client.post("/api/chat/nope", json={"question": ""}).status_code == 422
    assert client.delete("/api/conversations", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    assert client.put("/api/settings", json={"top_k": 99, "rerank_enabled": True,
                                             "query_rewrite_enabled": True}).status_code == 422


def test_status_hides_secrets(client, settings):
    body = client.get("/api/status").json()
    assert body["qdrant"]["ok"] and body["groq"]["configured"]
    assert "test-key" not in json.dumps(body)
