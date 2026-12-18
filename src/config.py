"""Central configuration for HaluGuard AI.

Every threshold used by the retrieval, verification and confidence stages lives
here so it can be documented, tuned on the *development* question set only, and
overridden from the UI or from environment variables.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
TEST_DATASET_DIR = DATA_DIR / "test_dataset"
SAMPLE_PDF_DIR = DATA_DIR / "sample_pdfs"
RESULTS_DIR = ROOT_DIR / "results"

for _d in (DOCUMENTS_DIR, VECTOR_STORE_DIR, TEST_DATASET_DIR, SAMPLE_PDF_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Lightweight CPU models (downloaded once from the Hugging Face Hub, then cached).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall")


@dataclass
class Settings:
    # ---- Module 1: document processing ----
    chunk_size: int = 600          # max characters per chunk
    chunk_overlap: int = 1         # sentences carried over to the next chunk

    # ---- Module 2: retrieval ----
    top_k: int = 5
    hybrid_alpha: float = 0.7      # weight of dense score vs. BM25 in ranking

    # ---- Module 3: verification ----
    evidence_relevance_threshold: float = 0.35   # stage 1: claim–passage cosine to be checked at all
    max_evidence_per_claim: int = 4
    support_threshold: float = 0.60              # stage 2: NLI entailment prob for SUPPORTED
    contradiction_threshold: float = 0.60        # stage 2: NLI contradiction prob for CONTRADICTED
    use_heuristic_checks: bool = True            # numeric / negation mismatch guards

    # ---- Module 4: uncertainty & abstention ----
    abstain_relevance_threshold: float = 0.40    # max query–passage cosine below this => weak evidence
    answer_support_threshold: float = 0.50       # fraction of claims supported to answer fully
    max_retrieval_rounds: int = 2                # 1 initial + 1 "retrieve again"
    consistency_samples: int = 3                 # only used when an LLM is configured

    # ---- Generation ----
    extractive_sentences: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


DEFAULT_SETTINGS = Settings()
