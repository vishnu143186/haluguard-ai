"""Module 3 (step 1) — claim decomposition.

Splits an answer into short, independently checkable factual claims, in the
spirit of FActScore's atomic facts. The default is rule-based (sentences, then
clause splits on ';' and contrastive conjunctions). When an LLM is configured,
`llm_decompose=True` asks the LLM for atomic claims instead.

Limitation: rule-based splitting cannot resolve pronouns ("It has 8 stages")
or split every conjunction; such claims are verified as written.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm_provider import BaseProvider, LLMError
from .text_utils import split_sentences, strip_citations

_CIT = re.compile(r"\[(S\d+)\]")
_CLAUSE_SPLIT = re.compile(r";\s+|,\s+(?:but|while|whereas|however)\s+", re.I)
_LEADING_HEDGE = re.compile(
    r"^(?:according to (?:the )?(?:provided |retrieved )?(?:documents?|passages?|sources?|context)[^,]*,\s*|"
    r"based on (?:the )?(?:provided |retrieved )?(?:documents?|passages?|sources?|context)[^,]*,\s*|"
    r"the (?:documents?|passages?|sources?) (?:state|says?|indicates?) that\s+)", re.I)
_NON_CLAIM = re.compile(r"^(?:I (?:do not|don't|cannot|can't)|Sorry|Note:|Please)", re.I)


@dataclass
class Claim:
    claim_id: str
    text: str
    sentence: str
    cited_labels: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    text = strip_citations(text)
    text = _LEADING_HEDGE.sub("", text).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."
    return text


def extract_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    # A citation marker followed by a capital letter always ends a sentence in
    # generated answers (fixes merges after abbreviations such as "p.m. [S2] The").
    # Move citations that follow the full stop ("fact. [S1]") in front of it ("fact [S1].")
    # so the sentence splitter keeps each citation with its own sentence.
    answer = re.sub(r"([.!?])\s*((?:\[S\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", answer)
    lines = re.sub(r"(\[S\d+\])\s+(?=[A-Z])", "\\1\n", answer).split("\n")
    sentences = [s for line in lines for s in split_sentences(line)]
    for sentence in sentences:
        cited = _CIT.findall(sentence)
        if sentence.rstrip().endswith("?"):
            continue
        for part in _CLAUSE_SPLIT.split(sentence):
            text = _clean(part)
            if len(text.split()) < 4 or _NON_CLAIM.match(text) or "INSUFFICIENT_CONTEXT" in text:
                continue
            claims.append(Claim(claim_id=f"C{len(claims) + 1}", text=text,
                                sentence=strip_citations(sentence), cited_labels=cited))
    return claims


LLM_DECOMPOSE_PROMPT = (
    "Split the following answer into a JSON list of short, self-contained atomic factual "
    "claims. Replace pronouns with the entity they refer to. Do not add facts. "
    "Return ONLY the JSON list of strings.\n\nANSWER:\n{answer}"
)


def extract_claims_llm(answer: str, provider: BaseProvider) -> list[Claim]:
    """LLM-based decomposition; falls back to the rule-based splitter on any error."""
    try:
        resp = provider.generate("You decompose text into atomic factual claims.",
                                 LLM_DECOMPOSE_PROMPT.format(answer=strip_citations(answer)), max_tokens=500)
        m = re.search(r"\[.*\]", resp.text, re.S)
        items = json.loads(m.group(0)) if m else []
        texts = [_clean(str(x)) for x in items if isinstance(x, str) and len(str(x).split()) >= 3]
        if not texts:
            raise ValueError("no claims")
    except (LLMError, ValueError, json.JSONDecodeError):
        return extract_claims(answer)
    cited = _CIT.findall(answer)
    return [Claim(claim_id=f"C{i + 1}", text=t, sentence=t, cited_labels=cited) for i, t in enumerate(texts)]
