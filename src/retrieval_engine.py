"""Module 2 (retrieval) — hybrid dense + BM25 retrieval.

Ranking uses   score = alpha * dense_cosine + (1 - alpha) * bm25_normalised.
BM25 helps with exact tokens that small embedding models blur (numbers, product
names such as "X1", abbreviations such as "CGPA").

The *dense cosine* of each passage is reported separately as its
`relevance` — it is what the confidence engine uses as the evidence-relevance
signal, because it is on a fixed, interpretable scale (BM25 is corpus-relative).
Relevance measures topical similarity only; it is NOT evidence of truth.

Final ordering uses a cross-encoder re-ranker (`answerability`), which reads
query and passage together and is far better at telling "about the same topic"
apart from "actually answers the question".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .embedding_engine import EmbeddingEngine
from .cross_encoders import Reranker
from .text_utils import split_sentences, tokenize
from .vector_store import VectorStore


@dataclass
class Passage:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    relevance: float          # dense cosine(query, passage) — topical similarity only
    score: float              # hybrid (dense + BM25) ranking score
    answerability: float = 0.0  # cross-encoder: does the passage answer the query? [0,1]
    source_label: str = ""    # e.g. "S1" — assigned by the generator

    def citation(self) -> str:
        return f"{self.filename}, p. {self.page}"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class RetrievalEngine:
    def __init__(self, store: VectorStore, embedder: EmbeddingEngine,
                 reranker: Reranker | None = None):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self._bm25: BM25Okapi | None = None
        self._bm25_size = -1

    def _bm25_index(self) -> BM25Okapi | None:
        if self._bm25_size != len(self.store.chunks):
            corpus = [tokenize(c["text"]) for c in self.store.chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None
            self._bm25_size = len(self.store.chunks)
        return self._bm25

    def retrieve(self, query: str, top_k: int = 5, alpha: float = 0.7,
                 exclude_ids: set[str] | None = None) -> list[Passage]:
        if len(self.store) == 0 or not query.strip():
            return []
        qvec = self.embedder.encode_one(query)
        n_cand = max(top_k * 4, 20) + (len(exclude_ids) if exclude_ids else 0)

        # 1) dense candidates from the FAISS index
        candidates = {i for i, _ in self.store.search(qvec, n_cand)}
        # 2) lexical candidates from BM25
        bm25 = self._bm25_index()
        bm = np.zeros(len(self.store.chunks))
        if bm25 is not None:
            raw = np.asarray(bm25.get_scores(tokenize(query)), dtype=float)
            if raw.max() > 0:
                bm = raw / raw.max()
                candidates |= {int(i) for i in np.argsort(-raw)[:n_cand] if raw[i] > 0}

        scored = []
        for i in candidates:
            dense = float(self.store.embeddings[i] @ qvec)
            scored.append((alpha * dense + (1 - alpha) * bm[i], dense, i))
        scored.sort(reverse=True)

        # 3) cross-encoder re-ranking of the best `rerank_pool` hybrid candidates
        pool: list[Passage] = []
        for hybrid, dense, i in scored:
            c = self.store.chunks[i]
            if exclude_ids and c["chunk_id"] in exclude_ids:
                continue
            pool.append(Passage(chunk_id=c["chunk_id"], doc_id=c["doc_id"], filename=c["filename"],
                                page=c["page"], text=c["text"], relevance=dense, score=hybrid))
            if len(pool) >= max(top_k * 2, 10):
                break
        if self.reranker is not None and pool:
            # Score each passage by its best sentence window: a long chunk that
            # contains one answering sentence should still rank high.
            for p in pool:
                p.answerability = self.best_sentence_score(query, p.text)[0]
            pool.sort(key=lambda p: (p.answerability, p.score), reverse=True)
        return pool[:top_k]

    def best_sentence_score(self, query: str, text: str) -> tuple[float, str]:
        """Highest re-ranker score over the sentences (and adjacent pairs) of a passage."""
        sents = split_sentences(text)
        windows = sents + [f"{a} {b}" for a, b in zip(sents, sents[1:])]
        if not windows or self.reranker is None:
            return 0.0, text
        scores = self.reranker.score(query, windows)
        j = int(np.argmax(scores))
        return float(scores[j]), windows[j]
