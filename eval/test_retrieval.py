"""Mac-side FTS correctness against scam-resilience-au.db.

Asserts:
  1. Each fixed prompt returns ≥1 hit when sanitised through the eval sanitiser shape.
  2. For zh / ar prompts, at least one hit row's `source` column ends with `.{lang}`
     (matches layer-name suffix convention — verified in scam-resilience-au.db schema).

Schema notes (verified 2026-05-03):
  - FTS table is `fts_chunks` (NOT `chunks_fts` — plan had this wrong)
  - `source` column carries the layer name (e.g. `little-book-scams-2024-english.md.zh`)
  - Translated layers suffixed `.zh` / `.ar`; English has no suffix
"""
from __future__ import annotations

import re

import pytest  # noqa: F401  (imported for parametrize fixture context)


# Strip FTS5 metacharacters AND all ASCII punctuation. FTS5 chokes on terms
# like `scammer?*` (the trailing `?` from "scammer?" survives word-split).
# Replace with whitespace so adjacent words separate cleanly.
_META_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _segment_graphemes(s: str) -> list[str]:
    """Approximate Intl.Segmenter('und', {granularity: 'grapheme'}).

    CJK and Arabic in our prompts are BMP single-codepoint graphemes — codepoint
    split is correct for this prompt set. If the prompt set ever gains combining
    marks or emoji, switch to the `regex` package's `\\X` (out of stdlib scope —
    add as opt-in dep then).
    """
    return [c for c in s if not c.isspace()]


def sanitise(q: str) -> str:
    """Mirror of `pack.ts:sanitiseFtsQuery` (D-FTS-3) for Mac-side parity testing.

    Strategy: strip FTS5 metacharacters → tokenize on whitespace → ASCII tokens
    get prefix-search asterisk; non-ASCII tokens are split into per-grapheme
    prefix terms (so CJK/AR queries become OR-of-prefix instead of one giant
    word that the FTS5 unicode61 tokenizer can't split).
    """
    stripped = _META_RE.sub(" ", q).strip()
    if not stripped:
        return ""
    terms: list[str] = []
    for tok in stripped.split():
        if tok.isascii():
            terms.append(f"{tok}*")
        else:
            for g in _segment_graphemes(tok):
                terms.append(f"{g}*")
    seen: set[str] = set()
    unique = [t for t in terms if not (t in seen or seen.add(t))]
    if not unique:
        return ""
    return unique[0] if len(unique) == 1 else f"({' OR '.join(unique)})"


def test_prompt_returns_fts_hit(prompt, db_conn):
    sanitised = sanitise(prompt["text"])
    assert sanitised, f"Sanitiser produced empty string for prompt {prompt['id']}"
    cur = db_conn.execute(
        "SELECT source, snippet(fts_chunks, 0, '<b>', '</b>', '...', 16) AS snip "
        "FROM fts_chunks WHERE fts_chunks MATCH ? LIMIT 5",
        (sanitised,),
    )
    rows = cur.fetchall()
    assert len(rows) >= 1, (
        f"retrieval FAIL — prompt {prompt['id']} ({prompt['lang']}) returned 0 hits "
        f"with sanitised={sanitised!r}"
    )

    if prompt["lang"] in {"zh", "ar"}:
        expected_suffix = f".{prompt['lang']}"
        sources = [r["source"] for r in rows]
        assert any(s.endswith(expected_suffix) for s in sources), (
            f"language FAIL — prompt {prompt['id']} ({prompt['lang']}) hit sources "
            f"{sources!r} contain none ending in {expected_suffix!r}"
        )
