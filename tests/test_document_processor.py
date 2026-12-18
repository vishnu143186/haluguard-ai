import pymupdf
import pytest

from src.config import SAMPLE_PDF_DIR
from src.document_processor import chunk_page, process_pdf
from src.text_utils import extract_numbers, has_negation, split_sentences


def _pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_page_numbers_and_metadata():
    data = _pdf(["Alpha fact one is here. Alpha fact two is here.", "Beta fact is on page two."])
    doc = process_pdf(data, "t.pdf")
    assert doc.num_pages == 2
    assert {c.page for c in doc.chunks} == {1, 2}
    assert all(c.doc_id == doc.doc_id and c.filename == "t.pdf" for c in doc.chunks)
    assert any("page two" in c.text and c.page == 2 for c in doc.chunks)


def test_chunks_respect_size_and_keep_sentences_whole():
    text = " ".join(f"Sentence number {i} contains a fact about item {i}." for i in range(40))
    chunks = chunk_page(text, chunk_size=200, overlap_sentences=1)
    assert len(chunks) > 5
    assert all(len(c) <= 260 for c in chunks)
    assert all(c.endswith(".") for c in chunks)
    # overlap: last sentence of chunk k starts chunk k+1
    assert split_sentences(chunks[0])[-1] == split_sentences(chunks[1])[0]


def test_same_bytes_same_id_and_invalid_pdf_rejected():
    data = (SAMPLE_PDF_DIR / "solar_system_fact_sheet.pdf").read_bytes()
    assert process_pdf(data, "a.pdf").doc_id == process_pdf(data, "renamed.pdf").doc_id
    with pytest.raises(ValueError):
        process_pdf(b"not a pdf", "bad.pdf")


def test_text_utils():
    assert split_sentences("Dr. Rao teaches. It opens at 9 a.m. daily. Fees are 2.5 lakh.") == [
        "Dr. Rao teaches.", "It opens at 9 a.m. daily.", "Fees are 2.5 lakh."]
    assert extract_numbers("a 2-year warranty, 1,200 students and two moons") == {"2", "1200"}
    assert has_negation("Phones are not permitted") and not has_negation("Phones are permitted")


def test_duplicate_upload_is_skipped(system):
    data = (SAMPLE_PDF_DIR / "solar_system_fact_sheet.pdf").read_bytes()
    before = len(system.store)
    assert system.ingest_pdf(data, "copy_with_other_name.pdf")["status"] == "duplicate"
    assert len(system.store) == before
