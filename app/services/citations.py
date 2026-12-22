"""Turn model output into citations that are checked against what Qdrant actually returned.

The model may only name a source label. Document, page and clause come from the stored chunk.
"""
import re

from app.services.vector_store import Hit

LABEL = re.compile(r"\[?\bS(\d+)\b\]?")
MARKER_GROUP = re.compile(r"[\[【]\s*S\d+(?:\s*[,;]\s*S\d+)*\s*[\]】]")
SUSPICIOUS = re.compile(
    r"(ignore|disregard|forget) (all |any )?(previous|prior|above|earlier) (instructions|rules|prompts)"
    r"|you are (now )?(an? )?(ai|assistant|chatbot|language model)|system prompt|do not (tell|inform) the user", re.I)


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", re.sub(r"[‐‑–—]", "-", text)).strip()


def quote_in(quote: str, text: str) -> bool:
    quote = normalise(quote).strip('."\' ')
    return len(quote) >= 6 and quote in normalise(text)


def source_index(label, hits: list[Hit]) -> int | None:
    match = LABEL.fullmatch(str(label).strip())
    number = int(match[1]) if match else 0
    return number if 1 <= number <= len(hits) else None


def make_citation(number: int, hit: Hit, quote: str | None = None) -> dict:
    return {
        "label": f"S{number}", "document_id": hit.document_id, "document_name": hit.document_name,
        "page_number": hit.page_number, "clause": hit.clause, "chunk_index": hit.chunk_index,
        "point_id": hit.point_id, "text": hit.text,
        "quote": quote if quote and quote_in(quote, hit.text) else None,
        "suspicious": bool(SUSPICIOUS.search(hit.text)),
    }


def clean_markers(text: str, hits: list[Hit]) -> tuple[str, list[int]]:
    """Normalise [S1, S2] style markers and remove ones that point at nothing."""
    used: list[int] = []

    def replace(match):
        numbers = [int(n) for n in re.findall(r"S(\d+)", match[0]) if 1 <= int(n) <= len(hits)]
        used.extend(n for n in numbers if n not in used)
        return "".join(f"[S{n}]" for n in numbers)

    return re.sub(r" +([.,;])", r"\1", MARKER_GROUP.sub(replace, text)).strip(), used


def build_citations(data: dict, hits: list[Hit], used: list[int]) -> list[dict]:
    quotes: dict[int, str] = {}
    for item in data.get("citations") or []:
        if isinstance(item, dict) and (number := source_index(item.get("source"), hits)):
            quotes.setdefault(number, str(item.get("quote") or ""))
    numbers = used + [n for n in quotes if n not in used]
    return [make_citation(n, hits[n - 1], quotes.get(n)) for n in numbers]


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)*", text)}


def unsupported_figures(answer: str, citations: list[dict], question: str) -> list[str]:
    """Figures in the answer that appear in no cited passage: worth a manual check."""
    allowed = _numbers(question)
    for c in citations:
        allowed |= _numbers(c["text"]) | _numbers(c["clause"] or "")
    body = re.sub(r"\[S\d+\]|(?m:^\s*\d+[.)]\s)", "", answer)
    return sorted(_numbers(body) - allowed)
