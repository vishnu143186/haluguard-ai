"""FAISS vector store with JSON metadata, persisted to data/vector_store/.

* IndexFlatIP (exact search) — for a student-sized corpus (< 100k chunks) exact
  search is fast and uses ~1.5 KB per chunk, so no approximate index is needed.
* Embeddings are also kept in a .npy file so a document can be deleted by
  rebuilding the index without re-embedding everything.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

from .config import VECTOR_STORE_DIR
from .document_processor import ProcessedDocument


class VectorStore:
    def __init__(self, directory: Path = VECTOR_STORE_DIR, dim: int = 384):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.RLock()
        self.chunks: list[dict] = []
        self.documents: dict[str, dict] = {}
        self.embeddings = np.zeros((0, dim), dtype="float32")
        self.index = faiss.IndexFlatIP(dim)
        self.load()

    # ---------- persistence ----------
    @property
    def _paths(self):
        return (self.dir / "index.faiss", self.dir / "chunks.json",
                self.dir / "documents.json", self.dir / "embeddings.npy")

    def load(self) -> None:
        idx_p, chunks_p, docs_p, emb_p = self._paths
        if chunks_p.exists() and emb_p.exists() and docs_p.exists():
            self.chunks = json.loads(chunks_p.read_text())
            self.documents = json.loads(docs_p.read_text())
            self.embeddings = np.load(emb_p).astype("float32")
            if idx_p.exists():
                self.index = faiss.read_index(str(idx_p))
            else:
                self._rebuild_index()
            if self.index.ntotal != len(self.chunks):
                self._rebuild_index()

    def save(self) -> None:
        idx_p, chunks_p, docs_p, emb_p = self._paths
        faiss.write_index(self.index, str(idx_p))
        chunks_p.write_text(json.dumps(self.chunks, ensure_ascii=False))
        docs_p.write_text(json.dumps(self.documents, ensure_ascii=False, indent=2))
        np.save(emb_p, self.embeddings)

    def _rebuild_index(self) -> None:
        self.index = faiss.IndexFlatIP(self.dim)
        if len(self.embeddings):
            self.index.add(self.embeddings)

    # ---------- documents ----------
    def has_document(self, sha256: str) -> bool:
        return any(d["sha256"] == sha256 for d in self.documents.values())

    def add_document(self, doc: ProcessedDocument, vectors: np.ndarray) -> None:
        with self._lock:
            if self.has_document(doc.sha256):
                raise ValueError(f"Duplicate document: {doc.filename} is already indexed")
            assert len(vectors) == len(doc.chunks)
            self.chunks.extend(c.to_dict() for c in doc.chunks)
            self.embeddings = np.vstack([self.embeddings, vectors.astype("float32")])
            self.index.add(vectors.astype("float32"))
            self.documents[doc.doc_id] = {
                "doc_id": doc.doc_id, "filename": doc.filename, "title": doc.title,
                "sha256": doc.sha256, "num_pages": doc.num_pages,
                "num_chunks": len(doc.chunks),
                "added_at": datetime.now().isoformat(timespec="seconds"),
            }
            self.save()

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
            self.chunks = [self.chunks[i] for i in keep]
            self.embeddings = self.embeddings[keep] if keep else np.zeros((0, self.dim), dtype="float32")
            self.documents.pop(doc_id, None)
            self._rebuild_index()
            self.save()

    def clear(self) -> None:
        with self._lock:
            self.chunks, self.documents = [], {}
            self.embeddings = np.zeros((0, self.dim), dtype="float32")
            self._rebuild_index()
            self.save()

    # ---------- search ----------
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return [(chunk_position, cosine_score)] for the k nearest chunks."""
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.atleast_2d(query_vec).astype("float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self.chunks)
