"""HaluGuardSystem — one object that wires all modules together.

The Streamlit app keeps a single instance (st.cache_resource), so each model is
loaded once per process. Scripts and tests create their own instance.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import psutil

from .answer_generator import AnswerGenerator
from .config import DOCUMENTS_DIR, SAMPLE_PDF_DIR, VECTOR_STORE_DIR, Settings
from .confidence_engine import ConfidenceEngine
from .cross_encoders import NLIModel, Reranker
from .document_processor import file_sha256, process_pdf
from .embedding_engine import EmbeddingEngine
from .evidence_verifier import EvidenceVerifier
from .hallucination_detector import HallucinationDetector
from .llm_provider import BaseProvider, get_provider
from .pipelines import RAGPipelines
from .retrieval_engine import RetrievalEngine
from .vector_store import VectorStore


def memory_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20


class HaluGuardSystem:
    def __init__(self, store_dir: Path = VECTOR_STORE_DIR, provider: BaseProvider | None = None):
        self.embedder = EmbeddingEngine()
        self.store = VectorStore(store_dir, self.embedder.dim)
        self.reranker = Reranker()
        self.nli = NLIModel()
        self.provider = provider or get_provider()
        self.retriever = RetrievalEngine(self.store, self.embedder, self.reranker)
        self.generator = AnswerGenerator(self.provider, self.reranker)
        self.verifier = EvidenceVerifier(self.retriever, self.embedder, self.nli)
        self.detector = HallucinationDetector(self.verifier, self.provider)
        self.confidence = ConfidenceEngine()
        self.pipelines = RAGPipelines(self.retriever, self.generator, self.detector, self.confidence, self.nli)

    def set_provider(self, provider: BaseProvider) -> None:
        self.provider = provider
        self.generator.provider = provider
        self.detector.provider = provider

    # ---------------------------------------------------------- documents
    def ingest_pdf(self, data: bytes, filename: str, s: Settings | None = None) -> dict:
        """Returns {"status": "added"|"duplicate"|"error", ...}."""
        s = s or Settings()
        sha = file_sha256(data)
        if self.store.has_document(sha):
            return {"status": "duplicate", "filename": filename}
        try:
            doc = process_pdf(data, filename, s.chunk_size, s.chunk_overlap)
        except Exception as e:  # corrupt PDF, no text layer, ...
            return {"status": "error", "filename": filename, "error": str(e)}
        vectors = self.embedder.encode([c.text for c in doc.chunks])  # batched
        target = DOCUMENTS_DIR / filename
        if target.exists() and file_sha256(target.read_bytes()) != sha:
            target = DOCUMENTS_DIR / f"{doc.doc_id}_{filename}"
        target.write_bytes(data)                     # keep the original for re-chunking
        self.store.add_document(doc, vectors)
        self.store.documents[doc.doc_id]["path"] = target.name
        self.store.save()
        del vectors
        gc.collect()
        return {"status": "added", "filename": filename, "doc_id": doc.doc_id,
                "pages": doc.num_pages, "chunks": len(doc.chunks)}

    def delete_document(self, doc_id: str) -> None:
        meta = self.store.documents.get(doc_id, {})
        self.store.delete_document(doc_id)
        path = DOCUMENTS_DIR / meta.get("path", "")
        if meta.get("path") and path.exists():
            path.unlink()

    def load_sample_documents(self, s: Settings | None = None) -> list[dict]:
        return [self.ingest_pdf(p.read_bytes(), p.name, s) for p in sorted(SAMPLE_PDF_DIR.glob("*.pdf"))]

    def rebuild(self, s: Settings) -> None:
        """Re-chunk every stored PDF with new chunk settings (used after changing chunk size)."""
        files = {d["filename"]: DOCUMENTS_DIR / d.get("path", d["filename"]) for d in self.store.documents.values()}
        self.store.clear()
        for name, path in files.items():
            if path.exists():
                self.ingest_pdf(path.read_bytes(), name, s)
