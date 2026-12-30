"""Extractive context compression: fewer tokens around the same retrieved evidence.

Sentences are only ever dropped, never rewritten, so every kept sentence can still be
checked word for word against its source by `verify_quotes`.
"""
from __future__ import annotations

import re

from .answer import looks_like_injection
from .retrievers import Chunk, HybridIndex
from .text import sentences, tokenize

Passages = list[tuple[str, list[str]]]  # (doc_id, sentences), best document first


def estimate_tokens(text: str) -> int:
    """Rough offline count (words + punctuation). scripts/evaluate_compression.py uses a real tokenizer."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def render(passages: Passages) -> str:
    return "\n".join(f"[{doc_id}] {' '.join(kept)}" for doc_id, kept in passages)


def merge(chunks: list[Chunk]) -> Passages:
    """Join chunks of the same document, in document order, without the sentences they share."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    out: Passages = []
    for doc_id, group in by_doc.items():
        kept: list[str] = []
        for c in sorted(group, key=lambda c: int(c.id.rsplit("#", 1)[1])):
            for s in sentences(c.text):
                if not any(s in k for k in kept):
                    kept = [k for k in kept if k not in s] + [s]
        out.append((doc_id, kept))
    return out


def compress(index: HybridIndex, query: str, chunks: list[Chunk], keep: int = 1, whole: int = 1) -> tuple[Passages, int]:
    """Keep the `whole` best chunks in full; elsewhere keep the opening sentence plus the `keep` best matches.

    Matches are scored by the summed IDF of the query words they contain. Sentences that read like
    instructions to an AI are dropped. Returns the passages and the number of sentences flagged.
    """
    words = set(tokenize(query))
    top = dict(merge(chunks[:whole]))
    flagged = 0
    out: Passages = []
    for doc_id, found in merge(chunks):
        safe = [s for s in found if not looks_like_injection(s)]
        flagged += len(found) - len(safe)
        first = sentences(index.by_doc[doc_id][0].text)[0]
        lead = [] if looks_like_injection(first) else [first]
        rest = [s for s in safe if s != first]
        scores = [sum(index.bm25.idf.get(w, 0.0) for w in words & set(tokenize(s))) for s in rest]
        best = sorted(range(len(rest)), key=lambda i: (-scores[i], i))[:keep]
        kept = lead + [
            s for i, s in enumerate(rest)
            if (i in best and scores[i] > 0) or any(s in t or t in s for t in top.get(doc_id, []))
        ]
        if kept:
            out.append((doc_id, kept))
    return out, flagged
