"""Module 5 — Baseline RAG vs. Proposed Mitigated RAG.

A. Baseline:   retrieve → generate → answer (whatever the generator produced)
B. Mitigated:  retrieve → generate → decompose → verify → confidence gate
               → (retrieve again once if needed) → final answer that keeps only
               SUPPORTED claims, each with a VERIFIED citation, discloses
               inter-document conflicts, or abstains.

Fairness: both pipelines share the same retriever, re-ranker and generator, and
the mitigated pipeline starts from the baseline's exact draft, so measured
differences are caused by the verification + gating layer only.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .answer_generator import AnswerGenerator, GeneratedAnswer
from .confidence_engine import ABSTAIN, ANSWER, RETRIEVE_AGAIN, ConfidenceEngine, ConfidenceReport, semantic_consistency
from .config import Settings
from .cross_encoders import NLIModel
from .evidence_verifier import SUPPORTED, ClaimVerdict
from .hallucination_detector import DetectionReport, HallucinationDetector
from .retrieval_engine import Passage, RetrievalEngine


@dataclass
class BaselineResult:
    question: str
    answer: str
    passages: list[Passage]
    generated: GeneratedAnswer
    latency_s: float
    abstained: bool

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer, "abstained": self.abstained,
                "mode": self.generated.mode, "latency_s": round(self.latency_s, 3),
                "cited": self.generated.cited_labels,
                "invalid_citations_removed": self.generated.invalid_citations_removed,
                "passages": [p.to_dict() for p in self.passages]}


@dataclass
class MitigatedResult:
    question: str
    final_answer: str
    status: str                       # VERIFIED | PARTIALLY_VERIFIED | CONFLICTING_EVIDENCE | ABSTAINED
    decision: str                     # ANSWER | ABSTAIN
    draft: GeneratedAnswer
    passages: list[Passage]
    report: DetectionReport
    confidence: ConfidenceReport
    rounds: int
    latency_s: float
    kept_claims: list[ClaimVerdict] = field(default_factory=list)
    removed_claims: list[ClaimVerdict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.decision == ABSTAIN

    def to_dict(self) -> dict:
        return {"question": self.question, "final_answer": self.final_answer, "status": self.status,
                "decision": self.decision, "draft": self.draft.text, "mode": self.draft.mode,
                "rounds": self.rounds, "latency_s": round(self.latency_s, 3),
                "summary": self.report.summary(), "confidence": self.confidence.to_dict(),
                "claims": [c.to_dict() for c in self.report.claims], "citations": self.citations,
                "trace": self.trace}


ABSTAIN_MESSAGE = ("I cannot answer this reliably from the uploaded documents. "
                   "The retrieved evidence does not support an answer.")


class RAGPipelines:
    def __init__(self, retriever: RetrievalEngine, generator: AnswerGenerator,
                 detector: HallucinationDetector, confidence: ConfidenceEngine, nli: NLIModel):
        self.retriever = retriever
        self.generator = generator
        self.detector = detector
        self.confidence = confidence
        self.nli = nli

    # ------------------------------------------------------------- baseline
    def run_baseline(self, question: str, s: Settings, use_llm: bool = True) -> BaselineResult:
        t = time.perf_counter()
        passages = self.retriever.retrieve(question, s.top_k, s.hybrid_alpha)
        gen = self.generator.generate(question, passages, use_llm, s.extractive_sentences)
        answer = gen.text if gen.text else "The documents do not contain this information."
        return BaselineResult(question, answer, passages, gen, time.perf_counter() - t, abstained=not gen.text)

    # ------------------------------------------------------------ mitigated
    def run_mitigated(self, question: str, s: Settings, use_llm: bool = True,
                      draft: BaselineResult | None = None, consistency_check: bool = False,
                      llm_decomposition: bool = False) -> MitigatedResult:
        t = time.perf_counter()
        trace: list[str] = []
        if draft is not None:
            passages, gen = list(draft.passages), draft.generated
            trace.append("Round 1: reused baseline retrieval + draft (fair comparison).")
        else:
            passages = self.retriever.retrieve(question, s.top_k, s.hybrid_alpha)
            gen = self.generator.generate(question, passages, use_llm, s.extractive_sentences)
            trace.append(f"Round 1: retrieved {len(passages)} passages, generated draft ({gen.mode}).")

        round_no = 1
        while True:
            relevance = max((p.answerability for p in passages), default=0.0)
            report = (self.detector.detect(gen.text, passages, s, llm_decomposition)
                      if gen.text else DetectionReport())
            trace.append(f"Round {round_no}: {report.n} claims → {report.supported} supported, "
                         f"{report.contradicted} contradicted, {report.insufficient} insufficient; "
                         f"evidence relevance {relevance:.2f}.")
            consistency = None
            if consistency_check and gen.mode == "llm" and self.generator.provider.available:
                samples = [gen.text]
                for _ in range(max(0, s.consistency_samples - 1)):
                    extra = self.generator.generate(question, passages, True, sample=True)
                    if extra.mode == "llm":
                        samples.append(extra.text or "INSUFFICIENT_CONTEXT")
                consistency, k = semantic_consistency(samples, self.nli)
                trace.append(f"Semantic consistency over {len(samples)} samples: {consistency:.2f} ({k} meaning clusters).")
            conf = self.confidence.assess(relevance, report, s, round_no, consistency)
            trace.append(f"Gate decision: {conf.decision} (confidence {conf.confidence:.2f}).")
            if conf.decision != RETRIEVE_AGAIN:
                break
            # ---- retrieve again: wider search, new passages only, then regenerate ----
            round_no += 1
            seen = {p.chunk_id for p in passages}
            extra = self.retriever.retrieve(question, s.top_k * 2, alpha=0.5, exclude_ids=seen)
            if not extra:
                trace.append("Retrieve again: no new passages available.")
                conf.decision = ABSTAIN
                break
            passages = sorted(passages + extra, key=lambda p: -p.answerability)[: s.top_k * 2]
            gen = self.generator.generate(question, passages, use_llm, s.extractive_sentences)
            trace.append(f"Round {round_no}: retrieved {len(extra)} new passages (wider k, more lexical weight); "
                         f"regenerated draft.")

        result = MitigatedResult(question, "", "", conf.decision, gen, passages, report, conf, round_no,
                                 0.0, trace=trace)
        self._compose(result)
        result.latency_s = time.perf_counter() - t
        return result

    # --------------------------------------------------- final answer composition
    def _compose(self, r: MitigatedResult) -> None:
        if r.decision == ABSTAIN:
            r.status = "ABSTAINED"
            r.final_answer = ABSTAIN_MESSAGE
            r.removed_claims = list(r.report.claims)
            return
        kept = [c for c in r.report.claims if c.label == SUPPORTED]
        r.kept_claims, r.removed_claims = kept, [c for c in r.report.claims if c.label != SUPPORTED]
        # Verified citations: cite the passage that ENTAILS the claim, not merely the one the generator named.
        label_of: dict[tuple, str] = {}
        sentences = []
        for c in kept:
            ev = c.best_evidence
            key = (ev.filename, ev.page)
            if key not in label_of:
                label_of[key] = f"{len(label_of) + 1}"
                r.citations.append({"ref": label_of[key], "filename": ev.filename, "page": ev.page,
                                    "evidence": ev.text, "entailment": round(ev.entailment, 3)})
            text = c.claim.rstrip(".")
            sentences.append(f"{text} [{label_of[key]}].")
        answer = " ".join(sentences)
        conflicts = [c for c in kept if c.conflict and c.conflicting_evidence]
        if conflicts:
            pairs, notes = set(), []
            for c in conflicts:
                a, b = c.best_evidence, c.conflicting_evidence
                key = frozenset({(a.filename, a.page), (b.filename, b.page)})
                if key in pairs:
                    continue
                pairs.add(key)
                notes.append(f"⚠ The documents disagree: {a.citation()} says \"{a.text}\" "
                             f"while {b.citation()} says \"{b.text}\" Check which source is current.")
            answer += "\n\n" + "\n".join(notes)
            r.status = "CONFLICTING_EVIDENCE"
        elif r.removed_claims:
            r.status = "PARTIALLY_VERIFIED"
        else:
            r.status = "VERIFIED"
        if r.removed_claims:
            answer += f"\n\n({len(r.removed_claims)} unverified claim(s) from the draft were removed.)"
        r.final_answer = answer
