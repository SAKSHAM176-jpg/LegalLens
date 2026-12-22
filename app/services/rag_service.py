"""The question-answering pipeline, end to end."""
from app.errors import ValidationError
from app.services import citations as cite
from app.services.retrieval_service import OVERVIEW

DISCLAIMER = ("LegalLens helps you understand documents. It is not legal advice; "
              "consult a qualified professional before acting.")
NOT_FOUND = "The document does not contain sufficient information to answer this question."
UNVERIFIED = ("I found related passages but could not produce an answer that is backed by them. "
              "Please read the passages below or rephrase your question.")


class RagService:
    def __init__(self, retrieval, llm):
        self.retrieval, self.llm = retrieval, llm

    def ask(self, document_id: str, question: str, history: list[dict], options: dict) -> dict:
        question = question.strip()
        if not question:
            raise ValidationError("Please type a question.")
        query = self.retrieval.rewrite_query(question, history, options["query_rewrite_enabled"])
        if OVERVIEW.search(query):
            hits, mode = self.retrieval.overview(document_id), "overview"
        else:
            hits = self.retrieval.retrieve(document_id, query, options["top_k"], options["rerank_enabled"])
            mode = "hybrid"
        hits = self.retrieval.fit_context(hits)

        result = {"answer": NOT_FOUND, "interpretation": "", "citations": [], "supported": False,
                  "status": "not_found", "unverified_figures": [], "related_passages": [],
                  "rewritten_query": query if query != question else None,
                  "retrieval_mode": mode, "disclaimer": DISCLAIMER}
        if not hits:
            return result  # nothing relevant: do not call the model at all

        asked = question if query == question else f"{question}\n(In context this means: {query})"
        data = self.llm.answer(asked, hits, history)
        if data.get("found") is not True:
            return result
        answer, used = cite.clean_markers(str(data.get("answer") or ""), hits)
        interpretation, used_more = cite.clean_markers(str(data.get("interpretation") or ""), hits)
        used += [n for n in used_more if n not in used]
        sources = cite.build_citations(data, hits, used)
        if not answer or not sources:
            result.update(answer=UNVERIFIED, status="unverified",
                          related_passages=[cite.make_citation(i, h) for i, h in enumerate(hits[:3], 1)])
            return result
        result.update(answer=answer, interpretation=interpretation, citations=sources, supported=True,
                      status="answered",
                      unverified_figures=cite.unsupported_figures(f"{answer}\n{interpretation}", sources, f"{question} {query}"),
                      partial_coverage=mode == "overview" and len(hits) < len(self.retrieval.store.all_chunks(document_id)))
        return result
