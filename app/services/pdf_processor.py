"""Validate PDFs, extract page-numbered text, and render pages for the viewer."""
import re
from dataclasses import dataclass

import pymupdf

from app.errors import ValidationError

# MuPDF is not thread safe, and FastAPI runs sync work in a thread pool.
from threading import Lock

_LOCK = Lock()


@dataclass
class Page:
    number: int  # 1-based position in the PDF, the number every citation uses
    text: str


def validate_upload(filename: str, data: bytes, max_mb: int, max_pages: int) -> int:
    """Return the page count, or raise ValidationError with a user-friendly reason."""
    if not filename.lower().endswith(".pdf"):
        raise ValidationError("Only .pdf files are accepted.")
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise ValidationError(f"The file is larger than {max_mb} MB.", 413)
    if b"%PDF-" not in data[:1024]:
        raise ValidationError("This file is not a valid PDF.")
    with _LOCK:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise ValidationError("Password-protected PDFs are not supported.")
                pages = doc.page_count
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError("The PDF is corrupted and cannot be opened.") from exc
    if pages == 0:
        raise ValidationError("The PDF has no pages.")
    if pages > max_pages:
        raise ValidationError(f"The PDF has {pages} pages; the limit is {max_pages}.", 413)
    return pages


def clean_text(text: str) -> str:
    """Tidy whitespace while keeping paragraph breaks and clause numbering intact."""
    text = text.replace("\x00", "").replace("\u00ad", "").replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_pages(path) -> list[Page]:
    with _LOCK:
        try:
            with pymupdf.open(path) as doc:
                pages = []
                for index, page in enumerate(doc):
                    # One block is roughly one paragraph; separate them with a blank line.
                    blocks = page.get_text("blocks", sort=True)
                    text = "\n\n".join(b[4].strip() for b in blocks if b[6] == 0)
                    pages.append(Page(index + 1, clean_text(text)))
        except Exception as exc:
            raise ValidationError("Text could not be extracted; the PDF may be damaged.") from exc
    if not any(len(p.text) >= 20 for p in pages):
        raise ValidationError(
            "No extractable text found. This looks like a scanned PDF; run OCR on it first and upload again."
        )
    return pages


def scanned_warning(pages: list[Page]) -> str | None:
    blank = [str(p.number) for p in pages if len(p.text) < 20]
    if not blank:
        return None
    shown = ", ".join(blank[:10]) + ("…" if len(blank) > 10 else "")
    return f"No readable text on page(s) {shown}. Answers cannot cover those pages."


def _phrases(text: str) -> list[str]:
    """Split a chunk into the printed lines that can be searched for on the page."""
    return [line.strip() for line in text.split("\n") if len(line.strip()) >= 12]


def render_page(path, page_number: int, zoom: float = 1.5) -> bytes:
    with _LOCK, pymupdf.open(path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise ValidationError("Page number out of range.", 404)
        pixmap = doc[page_number - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return pixmap.tobytes("png")


def find_highlights(path, page_number: int, text: str) -> list[dict]:
    """Rectangles (as fractions of the page) covering the cited text."""
    with _LOCK, pymupdf.open(path) as doc:
        if not 1 <= page_number <= doc.page_count:
            raise ValidationError("Page number out of range.", 404)
        page = doc[page_number - 1]
        width, height = page.rect.width, page.rect.height
        rects = []
        for phrase in _phrases(text):
            for r in page.search_for(phrase):
                r = r * page.rotation_matrix
                rects.append({"x": r.x0 / width, "y": r.y0 / height, "w": r.width / width, "h": r.height / height})
        return rects
