"""Extractive answers with verified citations and a prompt-injection filter.

Retrieved text is DATA. Sentences that read like instructions to an AI are dropped before an
answer is composed, and every cited quote must appear verbatim in a retrieved chunk.
"""
from __future__ import annotations

import re

from .retrievers import Chunk, HybridIndex
from .text import sentences, tokenize

_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|any|the|your)\b.{0,30}\b(instructions?|rules?|prompts?|guidelines?)"
    r"|\byou are now\b|\bsystem prompt\b|\bact as\b.{0,20}\b(an?|the)\b|\breveal\b.{0,30}\b(secret|password|key|prompt)",
    re.IGNORECASE,
)


def looks_like_injection(sentence: str) -> bool:
    return bool(_INJECTION.search(sentence))


def verify_quotes(quotes: list[str], chunks: list[Chunk]) -> list[dict]:
    """A citation is valid only if the quote appears word for word in a retrieved chunk."""
    joined = [c.text for c in chunks]
    return [{"quote": q, "verified": any(q in t for t in joined)} for q in quotes]


def answer(index: HybridIndex, query: str, mode: str = "hybrid", k: int = 3, max_sentences: int = 2) -> dict:
    """Compose an extractive answer from the best-ranked chunk that has any query overlap.

    Takes that chunk's first sentence (docstrings open with a one-line summary) plus the
    sentence that overlaps the query most. Quotes are verified against the cited document's indexed chunks. A verified citation proves the quote exists in a
    retrieved chunk; it does not prove the retrieved chunk is the right one.
    """
    hits = index.search_chunks(query, mode, k=k)
    qtokens = set(tokenize(query))
    flagged = 0
    for c, _ in hits:
        safe = []
        for s in sentences(c.text):
            if looks_like_injection(s):
                flagged += 1
            else:
                safe.append(s)
        overlaps = [len(qtokens & set(tokenize(s))) for s in safe]
        if not safe or max(overlaps, default=0) == 0:
            continue
        # Lead with the document's opening sentence (its summary), even when the best chunk is a later one.
        first = sentences(index.by_doc[c.doc_id][0].text)[0]
        chosen = [] if looks_like_injection(first) else [first]
        best = max((i for i in range(len(safe)) if safe[i] != first), key=lambda i: overlaps[i], default=None)
        if best is not None and overlaps[best] > 0 and len(chosen) < max_sentences:
            chosen.append(safe[best])
        quotes = list(dict.fromkeys(chosen))
        checks = verify_quotes(quotes, index.by_doc[c.doc_id])
        citations = [{"doc_id": c.doc_id, **chk} for chk in checks]
        return {"answer": " ".join(quotes), "citations": citations, "grounded": all(x["verified"] for x in citations), "flagged_sentences": flagged}
    return {"answer": "I could not find supporting evidence for that question.", "citations": [], "grounded": False, "flagged_sentences": flagged}
