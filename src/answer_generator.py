"""Module 2 (generation) — grounded answer generation with citations.

Two modes:
* LLM mode       — a cloud LLM answers ONLY from numbered passages [S1..Sn] and
                   must cite them. Citations that point to a non-existent source
                   are removed and counted (we never display fabricated citations).
* Extractive mode (no API key / API failure) — selects the sentences of the
                   retrieved passages that the cross-encoder judges most likely
                   to answer the question, each cited to its passage.

Both modes are used identically by the baseline and the mitigated pipeline;
only what happens AFTER generation differs.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .cross_encoders import Reranker
from .llm_provider import BaseProvider, LLMError
from .retrieval_engine import Passage
from .text_utils import split_sentences

NOT_FOUND = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = (
    "You are a question-answering assistant that must answer ONLY from the numbered "
    "source passages supplied by the user. Rules:\n"
    "1. Use only facts stated in the passages. Do not use outside knowledge.\n"
    "2. After every sentence, cite the supporting passage(s) like [S1] or [S1][S3].\n"
    "3. If the passages do not contain the answer, reply with exactly: " + NOT_FOUND + "\n"
    "4. If passages disagree, report both values with their citations.\n"
    "5. Answer in at most 4 short sentences."
)

_CIT = re.compile(r"\[(S\d+)\]")


@dataclass
class GeneratedAnswer:
    text: str
    mode: str                         # "llm" | "extractive"
    passages: list[Passage]
    cited_labels: list[str] = field(default_factory=list)
    invalid_citations_removed: int = 0
    declined: bool = False            # generator itself said the context is insufficient
    fallback_reason: str = ""         # why LLM mode was not used
    model: str = ""
    latency_s: float = 0.0


def label_passages(passages: list[Passage]) -> list[Passage]:
    for i, p in enumerate(passages, start=1):
        p.source_label = f"S{i}"
    return passages


def build_prompt(question: str, passages: list[Passage]) -> str:
    blocks = [f"[{p.source_label}] (source: {p.filename}, page {p.page})\n{p.text}" for p in passages]
    return "SOURCE PASSAGES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}\n\nANSWER:"


def sanitize_citations(text: str, valid: set[str]) -> tuple[str, list[str], int]:
    """Remove citations to sources that do not exist; return (text, cited, removed)."""
    removed = 0
    cited: list[str] = []

    def repl(m):
        nonlocal removed
        if m.group(1) in valid:
            if m.group(1) not in cited:
                cited.append(m.group(1))
            return m.group(0)
        removed += 1
        return ""

    return _CIT.sub(repl, text).strip(), cited, removed


class AnswerGenerator:
    def __init__(self, provider: BaseProvider, reranker: Reranker):
        self.provider = provider
        self.reranker = reranker

    # ------------------------------------------------------------------ LLM
    def generate_llm(self, question: str, passages: list[Passage], sample: bool = False) -> GeneratedAnswer:
        t = time.perf_counter()
        resp = self.provider.generate(SYSTEM_PROMPT, build_prompt(question, passages), max_tokens=600,
                                      sample=sample)
        text = resp.text.strip()
        if NOT_FOUND in text:
            return GeneratedAnswer(text="", mode="llm", passages=passages, declined=True,
                                   model=resp.model, latency_s=time.perf_counter() - t)
        valid = {p.source_label for p in passages}
        text, cited, removed = sanitize_citations(text, valid)
        return GeneratedAnswer(text=text, mode="llm", passages=passages, cited_labels=cited,
                               invalid_citations_removed=removed, model=resp.model,
                               latency_s=time.perf_counter() - t)

    # ----------------------------------------------------------- extractive
    def generate_extractive(self, question: str, passages: list[Passage],
                            n_sentences: int = 2) -> GeneratedAnswer:
        """Pick the best-answering sentences. Like a typical extractive QA system
        it ALWAYS returns its best guess — it has no notion of 'not answerable'."""
        t = time.perf_counter()
        cands: list[tuple[str, Passage]] = []
        seen = set()
        for p in passages:
            for s in split_sentences(p.text):
                key = s.lower()
                if key in seen or len(s.split()) < 4 or s.endswith(":"):
                    continue
                seen.add(key)
                cands.append((s, p))
        if not cands:
            return GeneratedAnswer(text="", mode="extractive", passages=passages, declined=True,
                                   latency_s=time.perf_counter() - t)
        scores = self.reranker.score(question, [c[0] for c in cands])
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        chosen = [order[0]]
        for i in order[1:]:
            if len(chosen) >= n_sentences:
                break
            # keep a further sentence only if it is comparably relevant (redundancy control)
            if scores[i] >= 0.5 * scores[order[0]]:
                chosen.append(i)
        parts, cited = [], []
        for i in chosen:
            s, p = cands[i]
            parts.append(f"{s.rstrip()} [{p.source_label}]")
            if p.source_label not in cited:
                cited.append(p.source_label)
        return GeneratedAnswer(text=" ".join(parts), mode="extractive", passages=passages,
                               cited_labels=cited, latency_s=time.perf_counter() - t)

    # --------------------------------------------------------------- facade
    def generate(self, question: str, passages: list[Passage], use_llm: bool = True,
                 n_sentences: int = 2, sample: bool = False) -> GeneratedAnswer:
        label_passages(passages)
        if not passages:
            return GeneratedAnswer(text="", mode="none", passages=[], declined=True,
                                   fallback_reason="No documents indexed")
        if use_llm and self.provider.available:
            try:
                return self.generate_llm(question, passages, sample=sample)
            except LLMError as e:
                ans = self.generate_extractive(question, passages, n_sentences)
                ans.fallback_reason = f"LLM unavailable ({e}); used extractive fallback"
                return ans
        ans = self.generate_extractive(question, passages, n_sentences)
        if use_llm and not self.provider.available:
            ans.fallback_reason = "No LLM provider configured (offline extractive mode)"
        return ans
