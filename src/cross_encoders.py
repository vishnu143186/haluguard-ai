"""Lazy-loaded CPU cross-encoders.

* Re-ranker  (cross-encoder/ms-marco-MiniLM-L-6-v2, 22M params):
  scores how well a passage ANSWERS a question. Used for evidence relevance /
  answerability. It still says nothing about whether the passage is TRUE.
* NLI model  (cross-encoder/nli-deberta-v3-xsmall, ~70M params):
  classifies (premise, hypothesis) as entailment / contradiction / neutral.
  Used for claim verification.
"""
from __future__ import annotations

import threading

import numpy as np

from .config import NLI_MODEL
import os

RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

_lock = threading.Lock()
_models: dict[str, object] = {}


def _load(name: str):
    with _lock:
        if name not in _models:
            from sentence_transformers import CrossEncoder
            _models[name] = CrossEncoder(name, device="cpu")
    return _models[name]


def loaded_models() -> list[str]:
    return list(_models)


class Reranker:
    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """Probability-like answerability score in [0, 1] for each text."""
        if not texts:
            return np.zeros(0)
        logits = np.asarray(_load(RERANK_MODEL).predict([(query, t) for t in texts],
                                                        show_progress_bar=False), dtype=float)
        return 1.0 / (1.0 + np.exp(-logits))


class NLIModel:
    """Returns probabilities with columns ordered [entailment, contradiction, neutral]."""

    def __init__(self):
        self._order = None

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros((0, 3))
        model = _load(NLI_MODEL)
        if self._order is None:
            labels = {v.lower(): k for k, v in model.model.config.id2label.items()}
            self._order = [labels["entailment"], labels["contradiction"], labels["neutral"]]
        probs = np.asarray(model.predict(pairs, apply_softmax=True, batch_size=16,
                                         show_progress_bar=False), dtype=float)
        return probs[:, self._order]
