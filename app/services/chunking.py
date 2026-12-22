"""Clause-aware chunking.

Rules that keep citations honest:
  * a chunk never crosses a page boundary, so its page number is exact;
  * clause labels are copied from headings in the text, never guessed by a model.
"""
import re
from dataclasses import dataclass

from app.services.pdf_processor import Page

# "8.2 Notice", "8. TERMINATION", "Clause 8.2", "Section 4", "Article IV"
HEADING = re.compile(
    r"^(?:(?P<word>clause|section|article|schedule|annexure)\s+(?P<wnum>\d+(?:\.\d+)*|[IVXLC]+|[A-Z])\b"
    r"|(?P<num>\d{1,3}(?:\.\d{1,3}){1,3})\.?(?=\s+\S)"
    r"|(?P<top>\d{1,3})[.)](?=\s+[A-Z]))",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    page_number: int
    chunk_index: int
    text: str
    clause: str | None = None


def heading_label(line: str) -> str | None:
    match = HEADING.match(line.strip())
    if not match:
        return None
    if match["word"]:
        return f"{match['word'].title()} {match['wnum']}"
    return f"Clause {match['num'] or match['top']}"


def split_sections(text: str, current: str | None) -> list[tuple[str | None, str]]:
    """Group lines under the clause heading that introduces them."""
    sections: list[tuple[str | None, list[str]]] = [(current, [])]
    for line in text.split("\n"):
        label = heading_label(line)
        if label:
            sections.append((label, [line]))
        else:
            sections[-1][1].append(line)
    return [(label, "\n".join(lines).strip()) for label, lines in sections if "".join(lines).strip()]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Overlapping windows that prefer to end at a paragraph, sentence, then word."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for separator in ("\n\n", ". ", ";", "\n", " "):
                cut = window.rfind(separator)
                if cut > size // 2:
                    end = start + cut + len(separator)
                    break
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)  # do not begin in the middle of a word
        if space != -1:
            start = space + 1
    return [p for p in pieces if p]


def chunk_pages(pages: list[Page], size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    clause = None  # carried over pages: a clause often continues onto the next page
    for page in pages:
        for label, body in split_sections(page.text, clause):
            clause = label
            for piece in split_text(body, size, overlap):
                chunks.append(Chunk(page.number, len(chunks), piece, label))
    return chunks
