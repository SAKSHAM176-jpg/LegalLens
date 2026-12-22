"""Document overview built with the RAG pipeline, a few sections per Groq request."""
import logging
import time

from app.errors import AppError, RateLimited
from app.services import citations as cite

log = logging.getLogger(__name__)

# key: (title, what to extract, retrieval query; None means sample the whole document)
SECTIONS = {
    "summary": ("Document summary", "what this document is and its main points", None),
    "parties": ("Parties involved", "who the parties are and their roles", "parties to this agreement, between, names and roles"),
    "dates": ("Important dates", "dates, durations, deadlines and notice periods", "effective date, term, expiry, renewal, deadline, within days"),
    "payments": ("Payment obligations", "who pays what, how much and when", "payment, rent, salary, fee, premium, due date, amount"),
    "termination": ("Termination conditions", "how and when the agreement can end", "termination, notice period, cancel, resign, vacate"),
    "security_deposit": ("Security deposit", "deposit amount, refund and deductions", "security deposit, refund, deduction"),
    "penalties": ("Penalties", "late fees, forfeiture and penalties", "penalty, late fee, interest, forfeit, fine"),
    "liabilities": ("Liabilities", "who is liable or responsible for losses and damage", "liability, indemnity, damages, responsible for loss"),
    "clauses": ("Important clauses", "other obligations or restrictions a signer should notice", "shall not, must, obligations, restrictions, confidentiality, dispute"),
}
BATCHES = [("summary", "parties"), ("dates", "payments"), ("termination", "security_deposit"),
           ("penalties", "liabilities"), ("clauses",)]
MAX_WAIT_SECONDS = 90


class InsightService:
    def __init__(self, db, retrieval, llm, sleep=time.sleep):
        self.db, self.retrieval, self.llm, self.sleep = db, retrieval, llm, sleep

    def _gather(self, document_id, keys, rerank):
        """Merge the best passages for each section, taking turns so none is crowded out."""
        lists = []
        for key in keys:
            query = SECTIONS[key][2]
            hits = (self.retrieval.overview(document_id) if query is None
                    else self.retrieval.retrieve(document_id, query, 6, rerank))
            lists.append(hits)
        merged, seen = [], set()
        for rank in range(max((len(l) for l in lists), default=0)):
            for hits in lists:
                if rank < len(hits) and hits[rank].point_id not in seen:
                    seen.add(hits[rank].point_id)
                    merged.append(hits[rank])
        return self.retrieval.fit_context(merged)

    def _extract(self, keys, hits):
        for attempt in range(4):
            try:
                return self.llm.extract_insights({k: SECTIONS[k][1] for k in keys}, hits)
            except RateLimited as exc:
                if attempt == 3 or (exc.retry_after or 30) > MAX_WAIT_SECONDS:
                    raise
                self.sleep((exc.retry_after or 30) + 1)

    def generate(self, document_id: str, rerank: bool):
        """Background job. Finished sections are kept, so a retry resumes where it stopped."""
        existing = self.db.get_insights(document_id)
        data = existing["data"] if existing else {}
        try:
            for keys in BATCHES:
                if all(k in data for k in keys):
                    continue
                hits = self._gather(document_id, keys, rerank)
                sections = self._extract(keys, hits).get("sections", {}) if hits else {}
                for key in keys:
                    items = []
                    for item in (sections.get(key) if isinstance(sections, dict) else None) or []:
                        number = cite.source_index(item.get("source"), hits) if isinstance(item, dict) else None
                        if number and str(item.get("text") or "").strip():
                            source = cite.make_citation(number, hits[number - 1], str(item.get("quote") or ""))
                            text, _ = cite.clean_markers(str(item["text"]), hits)
                            items.append({"text": text, "source": source, "verified": source["quote"] is not None})
                    data[key] = {"title": SECTIONS[key][0], "items": items}
                self.db.save_insights(document_id, "generating", data)
            self.db.save_insights(document_id, "ready", data)
        except AppError as exc:
            self.db.save_insights(document_id, "failed", data, exc.message)
        except Exception:
            log.exception("Insight generation failed")
            self.db.save_insights(document_id, "failed", data, "Unexpected error while generating insights.")
