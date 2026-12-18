"""Module 4 — uncertainty signals and the ANSWER / RETRIEVE_AGAIN / ABSTAIN gate.

Signals (all in [0, 1]):
  evidence_relevance   best cross-encoder answerability of any retrieved passage
                       ("do the documents address this question at all?")
  claim_support        fraction of answer claims verified as SUPPORTED
  contradiction_rate   fraction of claims CONTRADICTED
  semantic_consistency OPTIONAL, LLM mode only: 1 − normalised semantic entropy
                       over N sampled answers clustered by bidirectional NLI
                       entailment (a black-box approximation of Farquhar et al.
                       2024). This is NOT a Semantic Entropy Probe: SEPs need
                       hidden-state access and a trained probe, which a cloud
                       API does not expose.

Decision policy (a calibration/abstention layer, cf. survey §"Calibration and
abstention"): thresholds come from `Settings` and are user-tunable in the UI.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from .config import Settings
from .cross_encoders import NLIModel
from .hallucination_detector import DetectionReport
from .text_utils import strip_citations

ANSWER = "ANSWER"
RETRIEVE_AGAIN = "RETRIEVE_AGAIN"
ABSTAIN = "ABSTAIN"


@dataclass
class ConfidenceReport:
    evidence_relevance: float
    claim_support: float
    contradiction_rate: float
    semantic_consistency: float | None
    confidence: float
    level: str
    decision: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def semantic_consistency(answers: list[str], nli: NLIModel, threshold: float = 0.5) -> tuple[float, int]:
    """Cluster answers by bidirectional entailment; return (1 − normalised entropy, #clusters)."""
    answers = [strip_citations(a) for a in answers if a and a.strip()]
    if len(answers) < 2:
        return 1.0, 1
    clusters: list[list[str]] = []
    for a in answers:
        placed = False
        for cl in clusters:
            rep = cl[0]
            p = nli.predict([(rep, a), (a, rep)])
            if p[0, 0] >= threshold and p[1, 0] >= threshold:
                cl.append(a)
                placed = True
                break
        if not placed:
            clusters.append([a])
    n = len(answers)
    probs = [len(c) / n for c in clusters]
    entropy = -sum(p * math.log(p) for p in probs)
    return 1.0 - entropy / math.log(n), len(clusters)


class ConfidenceEngine:
    def assess(self, evidence_relevance: float, report: DetectionReport, s: Settings,
               round_no: int, consistency: float | None = None) -> ConfidenceReport:
        n = report.n
        support = report.supported / n if n else 0.0
        contra = report.contradicted / n if n else 0.0
        # Weighted GEOMETRIC mean: every signal must be high for high confidence.
        # (A weighted sum would let strong claim support mask near-zero relevance,
        #  e.g. a true-but-off-topic answer.)
        eps = 1e-3
        if consistency is None:
            conf = (max(evidence_relevance, eps) ** 0.4) * (max(support, eps) ** 0.6)
        else:
            conf = ((max(evidence_relevance, eps) ** 0.35) * (max(support, eps) ** 0.45)
                    * (max(consistency, eps) ** 0.20))
        conf = max(0.0, min(1.0, conf * (1.0 - 0.5 * contra)))
        level = "HIGH" if conf >= 0.75 else "MEDIUM" if conf >= 0.5 else "LOW"

        reasons: list[str] = []
        can_retry = round_no < s.max_retrieval_rounds
        if evidence_relevance < s.abstain_relevance_threshold:
            reasons.append(f"Weak evidence: best passage answerability {evidence_relevance:.2f} "
                           f"< {s.abstain_relevance_threshold:.2f}.")
            decision = RETRIEVE_AGAIN if can_retry else ABSTAIN
        elif report.supported == 0:
            reasons.append("No claim in the draft answer is supported by the documents.")
            decision = RETRIEVE_AGAIN if can_retry else ABSTAIN
        else:
            decision = ANSWER
            if support < s.answer_support_threshold:
                reasons.append(f"Only {report.supported}/{n} claims supported — unsupported claims removed.")
            if report.contradicted:
                reasons.append(f"{report.contradicted} contradicted claim(s) removed.")
            if report.conflicts:
                reasons.append("Documents disagree on at least one fact — conflict disclosed.")
        if consistency is not None and consistency < 0.5:
            reasons.append(f"Low semantic consistency across samples ({consistency:.2f}).")
        return ConfidenceReport(evidence_relevance, support, contra, consistency, conf, level, decision, reasons)
