"""Module 3 — hallucination detection: answer → claims → verified verdicts → report."""
from __future__ import annotations

from dataclasses import dataclass, field

from .claim_extractor import Claim, extract_claims, extract_claims_llm
from .config import Settings
from .evidence_verifier import CONTRADICTED, INSUFFICIENT, SUPPORTED, ClaimVerdict, EvidenceVerifier
from .llm_provider import BaseProvider
from .retrieval_engine import Passage


@dataclass
class DetectionReport:
    claims: list[ClaimVerdict] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.claims)

    def count(self, label: str) -> int:
        return sum(c.label == label for c in self.claims)

    @property
    def supported(self) -> int:
        return self.count(SUPPORTED)

    @property
    def contradicted(self) -> int:
        return self.count(CONTRADICTED)

    @property
    def insufficient(self) -> int:
        return self.count(INSUFFICIENT)

    @property
    def conflicts(self) -> int:
        return sum(c.conflict for c in self.claims)

    @property
    def hallucination_rate(self) -> float:
        """Share of claims NOT supported by the documents (contradicted + insufficient)."""
        return (self.n - self.supported) / self.n if self.n else 0.0

    @property
    def verdict(self) -> str:
        if not self.n:
            return "NO_CLAIMS"
        if self.contradicted:
            return "HALLUCINATION_DETECTED"
        if self.insufficient:
            return "PARTIALLY_UNSUPPORTED"
        if self.conflicts:
            return "SUPPORTED_WITH_CONFLICTS"
        return "FULLY_SUPPORTED"

    def summary(self) -> dict:
        return {"claims": self.n, "supported": self.supported, "contradicted": self.contradicted,
                "insufficient": self.insufficient, "conflicts": self.conflicts,
                "hallucination_rate": round(self.hallucination_rate, 3), "verdict": self.verdict}


class HallucinationDetector:
    def __init__(self, verifier: EvidenceVerifier, provider: BaseProvider):
        self.verifier = verifier
        self.provider = provider

    def decompose(self, answer: str, use_llm: bool = False) -> list[Claim]:
        if use_llm and self.provider.available:
            return extract_claims_llm(answer, self.provider)
        return extract_claims(answer)

    def detect(self, answer: str, passages: list[Passage], settings: Settings,
               use_llm_decomposition: bool = False) -> DetectionReport:
        claims = self.decompose(answer, use_llm_decomposition)
        verdicts = [self.verifier.verify_claim(c.text, passages, settings, c.claim_id, c.cited_labels)
                    for c in claims]
        return DetectionReport(claims=verdicts)
