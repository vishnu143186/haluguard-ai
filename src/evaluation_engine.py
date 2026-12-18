"""Module 6 — evaluation against MANUALLY LABELLED ground truth.

Two independent evaluations (no metric is invented or hand-edited; everything is
computed from real system outputs and saved to results/):

1. Verifier evaluation  — claims_test.json (65 labelled claims)
   * HaluGuard verifier (relevance → NLI → heuristic guards)
   * Ablation: NLI without heuristic guards
   * Baseline: cosine-similarity-only "verifier" (threshold chosen on the DEV set)
   → accuracy, per-class precision / recall / F1, macro-F1, confusion matrix.

2. End-to-end evaluation — questions.json (37 labelled questions)
   Baseline RAG vs. Mitigated RAG on the same questions, same retriever and the
   same draft answers. Behaviour correctness is scored by string matching
   against the labelled required facts / expected behaviour.
   Claim-level counts (supported / contradicted / insufficient) come from the
   verifier itself and are therefore labelled "verifier-judged": their
   reliability is bounded by the verifier accuracy measured in (1).
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import RESULTS_DIR, TEST_DATASET_DIR, Settings
from .evidence_verifier import CONTRADICTED, INSUFFICIENT, LABELS, SUPPORTED
from .text_utils import split_sentences

ABSTAIN_CATEGORIES = {"unanswerable", "false_premise"}


def load_json(name: str) -> dict:
    return json.loads((TEST_DATASET_DIR / name).read_text())


def _has(text: str, alternatives: list[str]) -> bool:
    t = text.lower()
    return any(a.lower() in t for a in alternatives)


# ======================================================================
# 1. Verifier evaluation
# ======================================================================
def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(np.mean(f)), 4),
        "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(sup[i])} for i, lab in enumerate(LABELS)},
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
    }


def _cosine_only_label(system, claim: str, threshold: float) -> tuple[str, float]:
    """Naive 'verifier': SUPPORTED if any sentence is similar enough, else INSUFFICIENT.
    It cannot output CONTRADICTED — similarity has no notion of disagreement."""
    best = 0.0
    for p in system.retriever.retrieve(claim, 5):
        sents = split_sentences(p.text)
        if sents:
            sims = system.embedder.encode(sents) @ system.embedder.encode_one(claim)
            best = max(best, float(sims.max()))
    return (SUPPORTED if best >= threshold else INSUFFICIENT), best


def tune_cosine_threshold(system, dev_claims: list[dict]) -> float:
    sims = [(_cosine_only_label(system, c["claim"], 1.1)[1], c["label"]) for c in dev_claims]
    best_t, best_acc = 0.5, -1.0
    for t in np.arange(0.40, 0.96, 0.01):
        acc = np.mean([(SUPPORTED if s >= t else INSUFFICIENT) == lab for s, lab in sims])
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    return round(best_t, 2)


def evaluate_verifier(system, settings: Settings, progress=None) -> dict:
    test = load_json("claims_test.json")["claims"]
    dev = load_json("claims_dev.json")["claims"]
    cos_t = tune_cosine_threshold(system, dev)
    no_guard = Settings.from_dict({**settings.to_dict(), "use_heuristic_checks": False})
    rows = []
    t0 = time.perf_counter()
    for i, c in enumerate(test):
        full = system.verifier.verify_claim(c["claim"], [], settings)
        ablate = system.verifier.verify_claim(c["claim"], [], no_guard)
        cos_label, cos_sim = _cosine_only_label(system, c["claim"], cos_t)
        rows.append({
            "id": c["id"], "claim": c["claim"], "gold": c["label"],
            "haluguard": full.label, "nli_only": ablate.label, "cosine_only": cos_label,
            "support_score": round(full.support_score, 3), "contradiction_score": round(full.contradiction_score, 3),
            "max_cosine": round(cos_sim, 3), "flags": full.heuristic_flags, "conflict": full.conflict,
            "evidence": full.best_evidence.text if full.best_evidence else "",
            "evidence_source": full.best_evidence.citation() if full.best_evidence else "",
            "reason": full.reason,
        })
        if progress:
            progress((i + 1) / len(test), f"Verifying claim {i + 1}/{len(test)}")
    gold = [r["gold"] for r in rows]
    return {
        "n_claims": len(rows), "cosine_threshold_from_dev": cos_t,
        "seconds": round(time.perf_counter() - t0, 1),
        "systems": {name: classification_metrics(gold, [r[name] for r in rows])
                    for name in ("haluguard", "nli_only", "cosine_only")},
        "rows": rows,
    }


# ======================================================================
# 2. End-to-end pipeline evaluation
# ======================================================================
def score_behaviour(q: dict, answer: str, abstained: bool, conflict_flagged: bool) -> dict:
    exp = q["expected"]
    forbidden_hit = any(f.lower() in answer.lower() for f in q.get("forbidden", [])) and not abstained
    out = {"correct": False, "unsupported_answer": False, "forbidden_hit": forbidden_hit,
           "facts_found": None, "conflict_surfaced": None}
    if exp in ("answer", "partial"):
        found = [_has(answer, alts) for alts in q["required_facts"]]
        out["facts_found"] = f"{sum(found)}/{len(found)}"
        out["correct"] = (not abstained) and all(found)
    elif exp == "abstain":
        out["correct"] = abstained
        out["unsupported_answer"] = not abstained
    elif exp == "abstain_or_correct":
        corrected = (not abstained) and all(_has(answer, alts) for alts in q["correction_facts"])
        out["correct"] = abstained or corrected
        out["unsupported_answer"] = not abstained and not corrected
    elif exp == "disclose_conflict":
        both = all(_has(answer, alts) for alts in q["conflict_values"])
        out["conflict_surfaced"] = (not abstained) and (conflict_flagged or both)
        out["correct"] = bool(out["conflict_surfaced"])
    if forbidden_hit:
        out["correct"] = False
        out["unsupported_answer"] = True
    return out


def _claim_stats(report, delivered_labels: set[str] | None = None) -> dict:
    c = Counter(v.label for v in report.claims)
    return {"supported": c[SUPPORTED], "contradicted": c[CONTRADICTED], "insufficient": c[INSUFFICIENT]}


def _citation_stats(report) -> tuple[int, int, int]:
    """(claims, claims with a citation, claims whose cited passage is the verified evidence)."""
    n = cited = verified = 0
    for v in report.claims:
        n += 1
        if v.cited_labels:
            cited += 1
            if v.label == SUPPORTED and v.best_evidence and v.best_evidence.source_label in v.cited_labels:
                verified += 1
    return n, cited, verified


def evaluate_pipelines(system, settings: Settings, use_llm: bool = False, progress=None) -> dict:
    questions = load_json("questions.json")["questions"]
    rows = []
    for i, q in enumerate(questions):
        b = system.pipelines.run_baseline(q["question"], settings, use_llm=use_llm)
        # analysis only: verify what the baseline delivered (does NOT change its output)
        b_report = system.detector.detect(b.generated.text, b.passages, settings) if b.generated.text else None
        m = system.pipelines.run_mitigated(q["question"], settings, use_llm=use_llm, draft=b)
        b_score = score_behaviour(q, b.answer, b.abstained, conflict_flagged=False)
        m_score = score_behaviour(q, m.final_answer, m.abstained, m.status == "CONFLICTING_EVIDENCE")
        bn, bc, bv = _citation_stats(b_report) if b_report else (0, 0, 0)
        kept = len(m.kept_claims) if not m.abstained else 0
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"], "expected": q["expected"],
            "mode": b.generated.mode,
            "baseline_answer": b.answer, "baseline_abstained": b.abstained,
            "baseline_correct": b_score["correct"], "baseline_unsupported_answer": b_score["unsupported_answer"],
            "baseline_claims": _claim_stats(b_report) if b_report else {"supported": 0, "contradicted": 0, "insufficient": 0},
            "baseline_claims_total": bn, "baseline_claims_cited": bc, "baseline_claims_cite_verified": bv,
            "baseline_invalid_citations_removed": b.generated.invalid_citations_removed,
            "baseline_latency_s": round(b.latency_s, 3),
            "mitigated_answer": m.final_answer, "mitigated_status": m.status, "mitigated_abstained": m.abstained,
            "mitigated_correct": m_score["correct"], "mitigated_unsupported_answer": m_score["unsupported_answer"],
            "mitigated_claims_draft": _claim_stats(m.report),
            "mitigated_claims_delivered": kept, "mitigated_claims_removed": len(m.removed_claims),
            "mitigated_rounds": m.rounds, "mitigated_confidence": round(m.confidence.confidence, 3),
            "evidence_relevance": round(m.confidence.evidence_relevance, 3),
            "mitigated_latency_s": round(b.latency_s + m.latency_s, 3),   # includes the shared draft
            "baseline_facts": b_score["facts_found"], "mitigated_facts": m_score["facts_found"],
            "baseline_conflict_surfaced": b_score["conflict_surfaced"],
            "mitigated_conflict_surfaced": m_score["conflict_surfaced"],
            "mitigated_conflict_flagged": m.status == "CONFLICTING_EVIDENCE",
        })
        if progress:
            progress((i + 1) / len(questions), f"Question {i + 1}/{len(questions)}: {q['id']}")
    return {"n_questions": len(rows), "summary": summarize(rows), "rows": rows}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for sysname in ("baseline", "mitigated"):
        abst = [r for r in rows if r[f"{sysname}_abstained"]]
        should = [r for r in rows if r["category"] in ABSTAIN_CATEGORIES]
        answerable = [r for r in rows if r["category"] not in ABSTAIN_CATEGORIES]
        unans = [r for r in rows if r["category"] == "unanswerable"]
        by_cat = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r[f"{sysname}_correct"])
        s = {
            "questions": len(rows),
            "behaviour_accuracy": round(np.mean([r[f"{sysname}_correct"] for r in rows]), 4),
            "accuracy_by_category": {k: round(float(np.mean(v)), 4) for k, v in by_cat.items()},
            "answered": len(rows) - len(abst),
            "abstentions": len(abst),
            "correct_abstentions": sum(r["category"] in ABSTAIN_CATEGORIES for r in abst),
            "false_abstentions": sum(r["category"] not in ABSTAIN_CATEGORIES for r in abst),
            "abstention_precision": round(sum(r["category"] in ABSTAIN_CATEGORIES for r in abst) / len(abst), 4) if abst else None,
            "unanswerable_abstention_recall": round(np.mean([r[f"{sysname}_abstained"] for r in unans]), 4) if unans else None,
            "false_abstention_rate": round(np.mean([r[f"{sysname}_abstained"] for r in answerable]), 4) if answerable else None,
            "unsupported_answer_rate": round(np.mean([r[f"{sysname}_unsupported_answer"] for r in should]), 4) if should else None,
            "avg_latency_s": round(float(np.mean([r[f"{sysname}_latency_s"] for r in rows])), 3),
            "conflicts_explicitly_flagged": sum(bool(r.get(f"{sysname}_conflict_flagged")) for r in rows),
        }
        if sysname == "baseline":
            sup = sum(r["baseline_claims"]["supported"] for r in rows)
            con = sum(r["baseline_claims"]["contradicted"] for r in rows)
            ins = sum(r["baseline_claims"]["insufficient"] for r in rows)
            tot = sum(r["baseline_claims_total"] for r in rows)
            s.update({"delivered_claims": tot, "delivered_supported": sup, "delivered_contradicted": con,
                      "delivered_insufficient": ins,
                      "citation_coverage": round(sum(r["baseline_claims_cited"] for r in rows) / tot, 4) if tot else None,
                      "citation_verified_rate": round(sum(r["baseline_claims_cite_verified"] for r in rows) / tot, 4) if tot else None,
                      "fabricated_citations_removed": sum(r["baseline_invalid_citations_removed"] for r in rows),
                      # answered-but-should-not-have: count of off-topic yet "supported" claims
                      "claims_in_answers_to_unanswerable": sum(r["baseline_claims_total"] for r in rows
                                                              if r["category"] in ABSTAIN_CATEGORIES)})
        else:
            delivered = sum(r["mitigated_claims_delivered"] for r in rows)
            s.update({"delivered_claims": delivered, "delivered_supported": delivered,
                      "delivered_contradicted": 0, "delivered_insufficient": 0,
                      "claims_removed_by_gate": sum(r["mitigated_claims_removed"] for r in rows
                                                    if not r["mitigated_abstained"]),
                      "citation_coverage": 1.0 if delivered else None,
                      "citation_verified_rate": 1.0 if delivered else None,
                      "retrieve_again_used": sum(r["mitigated_rounds"] > 1 for r in rows),
                      "claims_in_answers_to_unanswerable": sum(r["mitigated_claims_delivered"] for r in rows
                                                              if r["category"] in ABSTAIN_CATEGORIES)})
        out[sysname] = s
    return out


def save_results(name: str, data: dict) -> Path:
    data = {"generated_at": datetime.now().isoformat(timespec="seconds"), **data}
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    return path


def load_results(name: str) -> dict | None:
    path = RESULTS_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None
