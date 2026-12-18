"""Small, dependency-free text helpers (sentence splitting, numbers, negation).

We avoid NLTK/spaCy to keep the install light and avoid runtime model downloads.
"""
from __future__ import annotations

import re

_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "dr", "mr", "mrs", "ms", "prof", "no", "fig",
    "approx", "dept", "inc", "ltd", "st", "jan", "feb", "mar", "apr", "jun",
    "jul", "aug", "sep", "sept", "oct", "nov", "dec", "rs", "u.s", "a.m", "p.m",
}

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_CITATION = re.compile(r"\s*\[(?:S|s)?\d+(?:\s*,\s*(?:S|s)?\d+)*\]")
_WS = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return _WS.sub(" ", text.replace("\u00ad", "")).strip()


def strip_citations(text: str) -> str:
    """Remove citation markers like [S1] or [S1, S3] from generated text."""
    return normalize_whitespace(_CITATION.sub("", text))


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter that respects common abbreviations and decimals."""
    text = normalize_whitespace(text)
    if not text:
        return []
    parts = _SENT_BOUNDARY.split(text)
    sentences: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf} {part}".strip() if buf else part
        last_word = candidate.rstrip(".!?\"')]").split(" ")[-1].lower().rstrip(".")
        if last_word in _ABBREVIATIONS and not candidate.endswith(("!", "?")):
            buf = candidate
            continue
        sentences.append(candidate)
        buf = ""
    if buf:
        sentences.append(buf)
    # Also split on bullet-like line breaks that PDFs often flatten into " - " / " • "
    out: list[str] = []
    for s in sentences:
        out.extend(p.strip() for p in re.split(r"\s+[•▪]\s+", s) if p.strip())
    return out


_NUM = re.compile(r"(?<![A-Za-z])(\d+(?:[.,]\d+)*)(?:\s*(%|percent))?")
_WORD_NUMBERS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20",
    "thirty": "30", "fifty": "50", "hundred": "100",
}


def extract_numbers(text: str) -> set[str]:
    """Return normalised numbers mentioned in text ("two" -> "2", "1,500" -> "1500")."""
    nums = {m.group(1).replace(",", "") for m in _NUM.finditer(text)}
    for w in re.findall(r"[a-zA-Z]+", text.lower()):
        if w in _WORD_NUMBERS:
            nums.add(_WORD_NUMBERS[w])
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in nums}


_NEGATIONS = {"not", "no", "never", "cannot", "can't", "won't", "isn't", "aren't",
              "doesn't", "don't", "didn't", "wasn't", "weren't", "neither", "nor",
              "without", "prohibited", "forbidden"}


def has_negation(text: str) -> bool:
    words = set(re.findall(r"[a-z']+", text.lower()))
    return bool(words & _NEGATIONS)


_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was",
    "were", "be", "by", "with", "at", "as", "it", "its", "this", "that", "these",
    "those", "from", "has", "have", "had", "will", "can", "must", "should", "may",
    "per", "each", "all", "any", "than", "their", "they", "which", "who", "what",
    "when", "where", "how", "does", "do", "did", "i", "you", "we",
}


def content_tokens(text: str) -> set[str]:
    """Lower-cased content words without stop words or pure numbers."""
    toks = re.findall(r"[a-z][a-z\-']+", text.lower())
    return {t for t in toks if t not in _STOP and t not in _NEGATIONS and len(t) > 2}


def tokenize(text: str) -> list[str]:
    """Tokeniser used for BM25 (keeps numbers)."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
