"""Verify the real Qdrant, Groq and model setup.   python scripts/check_connections.py

Downloads the two models on first run, writes three temporary points to Qdrant and removes them,
and makes one small Groq request. Stop the app first if you use on-disk local mode.
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.dependencies import build_services  # noqa: E402
from app.services.chunking import Chunk  # noqa: E402

TEXTS = ["Either party may terminate this agreement by giving 30 days written notice.",
         "The monthly rent is payable on the 5th day of each month.",
         "The tenant shall not keep pets in the premises."]


def main() -> int:
    services = build_services(get_settings())
    retrieval, store = services.rag.retrieval, services.store
    doc_id, failed, state = str(uuid.uuid4()), False, {}

    def step(name, fn):
        nonlocal failed
        try:
            print(f"OK    {name}: {fn() or ''}")
        except Exception as exc:
            failed = True
            print(f"FAIL  {name}: {getattr(exc, 'message', exc)}")

    def embeddings():
        state["vectors"] = retrieval.embedder.embed(TEXTS)
        return f"{len(state['vectors'][0])} dimensions"

    def qdrant():
        if "vectors" not in state:
            store.ping()
            return f"{store.mode} mode reachable (insert skipped: no embedding model)"
        store.upsert_chunks(doc_id, "check.pdf", [Chunk(1, i, t) for i, t in enumerate(TEXTS)], state["vectors"])
        assert store.count(doc_id) == 3
        return f"{store.mode} mode, insert and count worked"

    def reranker():
        scores = retrieval.reranker.score("What is the notice period?", TEXTS)
        assert scores is not None, "reranker could not be loaded"
        return "scores " + ", ".join(f"{s:.3f}" for s in scores)

    def search():
        for question in ("What is the notice period?", "What is the capital of France?"):
            hits = retrieval.retrieve(doc_id, question, 3, rerank=True)
            print(f"      '{question}' -> {len(hits)} passage(s) passed the threshold")
            for h in hits:
                print(f"        cosine={h.dense_score} rerank={h.rerank_score} {h.text[:50]}")
        return "compare the two lists to judge your thresholds"

    def groq():
        services.llm.ping()
        hits = retrieval.retrieve(doc_id, "What is the notice period?", 3, rerank=False)
        reply = services.llm.answer("What is the notice period?", hits, [])
        return f"{services.settings.groq_model} replied: {reply.get('answer', '')[:100]}"

    step("Embedding model", embeddings)
    step("Qdrant", qdrant)
    step("Reranker", reranker)
    step("Hybrid search", search)
    step("Groq", groq)
    step("Cleanup", lambda: store.delete_document(doc_id))
    store.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
