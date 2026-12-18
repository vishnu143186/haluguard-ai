"""Embedding engine: all-MiniLM-L6-v2 (22M params, 384-d) on CPU.

Vectors are L2-normalised so inner product == cosine similarity.
The model is loaded lazily, once per process.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .config import EMBEDDING_MODEL

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

_lock = threading.Lock()
_model = None


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _model


class EmbeddingEngine:
    dim = 384

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        vecs = _get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype("float32")

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Cosine between normalised vectors: a (d,) or (n,d) vs b (m,d)."""
        return np.atleast_2d(a) @ np.atleast_2d(b).T
