"""Module 3 (steps 2–3) — two-stage evidence verification.

For every claim:

STAGE 1 — Evidence relevance (selection only, never a verdict)
    Candidate passages = passages retrieved for the question ∪ passages
    re-retrieved using the claim itself as the query (claim-level re-retrieval,
    as in the FEVEROUS/KGAT-style decompose → retrieve → verify template).
    Passages are split into sentence windows; windows whose cosine similarity
    with the claim is ≥ `evidence_relevance_threshold` are kept (top N).

STAGE 2 — Claim verification
    An NLI cross-encoder reads each (evidence window, claim) pair and returns
    P(entailment), P(contradiction), P(neutral). Two lightweight guards catch
    errors small NLI models are known to make:
      * numeric mismatch — the closest evidence sentence talks about the same
        thing but with different numbers ("1-year" vs "2-year" warranty)
      * negation mismatch — same statement with flipped polarity

VERDICT
    SUPPORTED     max entailment ≥ support_threshold and the entailing evidence
                  has no numeric conflict with the claim
    CONTRADICTED  otherwise, max contradiction ≥ contradiction_threshold, or a
                  heuristic guard fired on highly overlapping evidence
    INSUFFICIENT  everything else (including "no relevant evidence")
    A SUPPORTED claim is additionally flagged `conflict=True` when a passage
    from a DIFFERENT document contradicts it (inter-document disagreement).

LIMITATIONS (stated honestly): the NLI model is small (≈70M parameters) and
was trained on general-domain NLI data. It can miss paraphrases, multi-hop
reasoning, implicit units, and long-range context. Thresholds were set on a
separate development question set, not on the test set. Cosine similarity is
used only to choose evidence; it is never treated as proof.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .config import Settings
from .cross_encoders import NLIModel
from .embedding_engine import EmbeddingEngine
from .retrieval_engine import Passage, RetrievalEngine
from .text_utils import content_tokens, extract_numbers, has_negation, split_sentences

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
LABELS = [SUPPORTED, CONTRADICTED, INSUFFICIENT]


@dataclass
class EvidenceItem:
    text: str
    filename: str
    page: int
    doc_id: str
    chunk_id: str
    source_label: str
    relevance: float        # stage 1: cosine(claim, window)
    entailment: float       # stage 2
    contradiction: float
    neutral: float
    numeric_conflict: bool = False
    negation_conflict: bool = False

    def citation(self) -> str:
        return f"{self.filename}, p. {self.page}"


@dataclass
class ClaimVerdict:
    claim_id: str
    claim: str
    label: str
    support_score: float          # max entailment over relevant evidence
    contradiction_score: float    # max contradiction (or 1.0 if a guard fired)
    best_evidence: EvidenceItem | None
    evidence: list[EvidenceItem] = field(default_factory=list)
    conflict: bool = False
    conflicting_evidence: EvidenceItem | None = None
    heuristic_flags: list[str] = field(default_factory=list)
    reason: str = ""
    cited_labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _overlap(claim: str, text: str) -> float:
    c = content_tokens(claim)
    if not c:
        return 0.0
    t = content_tokens(text)
    # light stemming by 5-char prefix so "required"/"requirement" match
    cp = {w[:5] for w in c}
    tp = {w[:5] for w in t}
    return len(cp & tp) / len(cp)


def numeric_conflict(claim: str, evidence: str, min_overlap: float = 0.6) -> bool:
    cn, en = extract_numbers(claim), extract_numbers(evidence)
    if not cn or not en or cn & en:
        return False
    return _overlap(claim, evidence) >= min_overlap


def negation_conflict(claim: str, evidence: str, min_overlap: float = 0.7) -> bool:
    if has_negation(claim) == has_negation(evidence):
        return False
    return _overlap(claim, evidence) >= min_overlap


class EvidenceVerifier:
    def __init__(self, retriever: RetrievalEngine, embedder: EmbeddingEngine, nli: NLIModel):
        self.retriever = retriever
        self.embedder = embedder
        self.nli = nli

    def _candidate_windows(self, claim: str, passages: list[Passage], s: Settings):
        pool: dict[str, Passage] = {p.chunk_id: p for p in passages}
        for p in self.retriever.retrieve(claim, top_k=4, alpha=s.hybrid_alpha):   # claim-level re-retrieval
            pool.setdefault(p.chunk_id, p)
        windows: list[tuple[str, Passage, bool]] = []      # (text, passage, is_single_sentence)
        seen = set()
        for p in pool.values():
            sents = split_sentences(p.text)
            for w, single in [(x, True) for x in sents] + [(f"{a} {b}", False) for a, b in zip(sents, sents[1:])]:
                if w.lower() not in seen and len(w.split()) >= 3:
                    seen.add(w.lower())
                    windows.append((w, p, single))
        return windows

    def verify_claim(self, claim: str, passages: list[Passage], s: Settings,
                     claim_id: str = "C1", cited_labels: list[str] | None = None) -> ClaimVerdict:
        windows = self._candidate_windows(claim, passages, s)
        if not windows:
            return ClaimVerdict(claim_id, claim, INSUFFICIENT, 0.0, 0.0, None,
                                reason="No documents available to check this claim.",
                                cited_labels=cited_labels or [])

        # ---- Stage 1: relevance (selection) ----
        cvec = self.embedder.encode_one(claim)
        wvecs = self.embedder.encode([w for w, _, _ in windows])
        rel = (wvecs @ cvec).astype(float)
        order = np.argsort(-rel)
        keep = [int(i) for i in order if rel[i] >= s.evidence_relevance_threshold]
        keep = keep[: max(s.max_evidence_per_claim * 2, 6)]
        if not keep:
            return ClaimVerdict(claim_id, claim, INSUFFICIENT, 0.0, 0.0, None,
                                reason=f"No passage is relevant enough (best similarity {rel[order[0]]:.2f} < "
                                       f"{s.evidence_relevance_threshold:.2f}).",
                                cited_labels=cited_labels or [])

        # ---- Stage 2: NLI verification ----
        probs = self.nli.predict([(windows[i][0], claim) for i in keep])
        guards = s.use_heuristic_checks
        items: list[EvidenceItem] = []
        for j, i in enumerate(keep):
            w, p, single = windows[i]
            # Heuristic guards run on single sentences only: a 2-sentence window can
            # merge unrelated facts and produce false "same topic, different number" hits.
            items.append(EvidenceItem(
                text=w, filename=p.filename, page=p.page, doc_id=p.doc_id, chunk_id=p.chunk_id,
                source_label=p.source_label, relevance=float(rel[i]),
                entailment=float(probs[j, 0]), contradiction=float(probs[j, 1]), neutral=float(probs[j, 2]),
                numeric_conflict=guards and single and numeric_conflict(claim, w),
                negation_conflict=guards and single and negation_conflict(claim, w),
            ))

        support_items = [e for e in items if e.entailment >= s.support_threshold and not e.numeric_conflict]
        contra_items = [e for e in items if e.contradiction >= s.contradiction_threshold
                        or e.numeric_conflict or e.negation_conflict]
        best_entail = max(items, key=lambda e: e.entailment)
        flags = sorted({f for e in items for f, on in
                        (("numeric_mismatch", e.numeric_conflict), ("negation_mismatch", e.negation_conflict)) if on})

        def contra_strength(e: EvidenceItem) -> float:
            return max(e.contradiction, 0.9 if (e.numeric_conflict or e.negation_conflict) else 0.0)

        top_items = sorted(items, key=lambda e: -max(e.entailment, contra_strength(e)))[: s.max_evidence_per_claim]

        if support_items:
            best = max(support_items, key=lambda e: e.entailment)
            other_doc_contra = [e for e in contra_items if e.doc_id != best.doc_id]
            conflict_ev = max(other_doc_contra, key=contra_strength) if other_doc_contra else None
            reason = f"Entailed by {best.citation()} (P(entail)={best.entailment:.2f})."
            if conflict_ev:
                reason += f" However, {conflict_ev.citation()} disagrees."
            return ClaimVerdict(claim_id, claim, SUPPORTED, best.entailment,
                                max((contra_strength(e) for e in contra_items), default=0.0), best, top_items,
                                conflict=conflict_ev is not None, conflicting_evidence=conflict_ev,
                                heuristic_flags=flags, reason=reason, cited_labels=cited_labels or [])
        if contra_items:
            best = max(contra_items, key=contra_strength)
            why = []
            if best.contradiction >= s.contradiction_threshold:
                why.append(f"NLI P(contradiction)={best.contradiction:.2f}")
            if best.numeric_conflict:
                why.append("numbers differ from the evidence")
            if best.negation_conflict:
                why.append("negation differs from the evidence")
            return ClaimVerdict(claim_id, claim, CONTRADICTED, best_entail.entailment, contra_strength(best), best,
                                top_items, heuristic_flags=flags,
                                reason=f"Conflicts with {best.citation()}: " + ", ".join(why) + ".",
                                cited_labels=cited_labels or [])
        return ClaimVerdict(claim_id, claim, INSUFFICIENT, best_entail.entailment,
                            max(e.contradiction for e in items), best_entail, top_items, heuristic_flags=flags,
                            reason=f"Relevant passages found, but none establishes the claim "
                                   f"(best P(entail)={best_entail.entailment:.2f}).",
                            cited_labels=cited_labels or [])
