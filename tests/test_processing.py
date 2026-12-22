import pytest

from app.errors import ValidationError
from app.services import pdf_processor as pdf
from app.services.chunking import chunk_pages, heading_label, split_text
from tests.conftest import PAGES, make_pdf


def test_extraction_preserves_page_numbers(tmp_path, pdf_bytes):
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes)
    pages = pdf.extract_pages(path)
    assert [p.number for p in pages] == [1, 2, 3]
    assert "Rs. 25,000" in pages[0].text
    assert "security deposit" in pages[1].text


@pytest.mark.parametrize("name,data", [
    ("a.txt", b"%PDF-1.7"),
    ("a.pdf", b""),
    ("a.pdf", b"not a pdf at all"),
    ("a.pdf", b"%PDF-1.7\n garbage"),
])
def test_invalid_uploads_rejected(name, data):
    with pytest.raises(ValidationError):
        pdf.validate_upload(name, data, 5, 10)


def test_size_and_page_limits(pdf_bytes):
    with pytest.raises(ValidationError) as too_big:
        pdf.validate_upload("a.pdf", pdf_bytes + b"0" * 1024 * 1024, 1, 10)
    assert too_big.value.status_code == 413
    with pytest.raises(ValidationError):
        pdf.validate_upload("a.pdf", pdf_bytes, 5, 2)


def test_scanned_pdf_is_reported(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_pdf(["", ""]))
    with pytest.raises(ValidationError, match="scanned"):
        pdf.extract_pages(path)


def test_partly_scanned_pdf_warns(tmp_path):
    path = tmp_path / "mixed.pdf"
    path.write_bytes(make_pdf([PAGES[0], ""]))
    assert "2" in pdf.scanned_warning(pdf.extract_pages(path))


def test_clause_headings():
    assert heading_label("8.2 Either party may terminate") == "Clause 8.2"
    assert heading_label("7. SECURITY DEPOSIT") == "Clause 7"
    assert heading_label("Section 4 Payment") == "Section 4"
    assert heading_label("30 days written notice") is None
    assert heading_label("2.5 per cent") == "Clause 2.5"  # known limitation of pattern matching


def test_split_text_overlaps_and_respects_size():
    text = " ".join(f"word{i}" for i in range(600))
    pieces = split_text(text, 300, 60)
    assert all(len(p) <= 300 for p in pieces)
    assert pieces[0].split()[-1] in pieces[1]
    assert pieces[-1].endswith("word599")


def test_chunks_keep_page_index_and_clause(tmp_path, pdf_bytes):
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes)
    chunks = chunk_pages(pdf.extract_pages(path), 900, 150)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    notice = next(c for c in chunks if "30 days written notice" in c.text)
    assert (notice.page_number, notice.clause) == (3, "Clause 8.2")


def test_highlights_found_on_cited_page(tmp_path, pdf_bytes):
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes)
    rects = pdf.find_highlights(path, 3, "8.2 Either party may terminate this agreement by giving 30 days written notice.")
    assert rects and all(0 <= r["x"] <= 1 and 0 <= r["y"] <= 1 for r in rects)
    assert pdf.render_page(path, 1).startswith(b"\x89PNG")
