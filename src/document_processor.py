"""Module 1 — Document processing.

PDF -> page text (PyMuPDF) -> sentence-aware chunks with page-level metadata.
Documents are identified by the SHA-256 of their bytes so the same PDF is never
processed twice, even if it is uploaded under a different file name.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from .text_utils import normalize_whitespace, split_sentences


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int            # 1-based page number in the original PDF
    text: str
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProcessedDocument:
    doc_id: str
    filename: str
    sha256: str
    num_pages: int
    title: str
    chunks: list[Chunk]


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pages(data: bytes) -> tuple[list[str], str]:
    """Return (list of page texts, document title). Processes one page at a time."""
    pages: list[str] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        title = (doc.metadata or {}).get("title") or ""
        for page in doc:
            # Read block by block so headings / table cells without a full stop do
            # not get glued onto the following sentence.
            parts = []
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:          # skip image blocks
                    continue
                text = normalize_whitespace(block[4])
                if not text:
                    continue
                if text[-1] not in ".!?:;":
                    text += "."
                parts.append(text)
            pages.append(" ".join(parts))
    return pages, title


def chunk_page(text: str, chunk_size: int, overlap_sentences: int) -> list[str]:
    """Greedy sentence packing: never cuts a sentence in half; carries `overlap`
    sentences into the next chunk so facts on a boundary stay retrievable."""
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sent in sentences:
        if current and length + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            length = sum(len(s) + 1 for s in current)
        current.append(sent)
        length += len(sent) + 1
    if current:
        last = " ".join(current)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


def process_pdf(data: bytes, filename: str, chunk_size: int = 600,
                overlap_sentences: int = 1) -> ProcessedDocument:
    if not data[:5].startswith(b"%PDF"):
        raise ValueError(f"{filename} is not a valid PDF file")
    sha = file_sha256(data)
    doc_id = sha[:12]
    pages, title = extract_pages(data)
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        if not page_text:
            continue
        for i, text in enumerate(chunk_page(page_text, chunk_size, overlap_sentences)):
            chunks.append(Chunk(
                chunk_id=f"{doc_id}-p{page_no}-c{i}",
                doc_id=doc_id, filename=filename, page=page_no,
                text=text, char_count=len(text),
            ))
    if not chunks:
        raise ValueError(f"No extractable text found in {filename} (scanned PDF? OCR is not supported)")
    return ProcessedDocument(doc_id=doc_id, filename=filename, sha256=sha,
                             num_pages=len(pages), title=title or Path(filename).stem,
                             chunks=chunks)
