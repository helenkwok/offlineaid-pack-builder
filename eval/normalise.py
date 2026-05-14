"""Whitespace + n-gram normalisation for the verbatim 4-gram groundedness check."""
from __future__ import annotations

import re
import unicodedata

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(normalise(text))]


def ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    ws = words(text)
    if len(ws) < n:
        return set()
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def has_verbatim_ngram(response: str, source_text: str, n: int = 4) -> bool:
    """Groundedness check: ≥1 verbatim n-gram (default 4) intersection."""
    return len(ngrams(response, n) & ngrams(source_text, n)) >= 1


def normalise_arabic(text: str) -> str:
    """Normalise Arabic for harness-side groundedness comparisons.

    This handles orthographic variants only: Unicode compatibility forms,
    alef variants, alef maqsura, taa marbouta, and tashkeel.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[آأإ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    return re.sub(r"[\u064b-\u0652\u0670]", "", text)


def stem_arabic(word: str) -> str:
    """Light Arabic stemmer for the eval gate, not runtime retrieval."""
    if word.startswith("ال") and len(word) > 4:
        word = word[2:]
    for suffix in ("ات", "ون", "ين", "هم", "ها", "ه"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            word = word[: -len(suffix)]
            break
    return word


def normalise_and_stem_arabic(text: str) -> str:
    """Apply Arabic normalisation and light stemming to word tokens."""
    return " ".join(stem_arabic(word) for word in words(normalise_arabic(text)))
