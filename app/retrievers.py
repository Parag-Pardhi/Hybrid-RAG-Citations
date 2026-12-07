"""BM25, dense (LSA) retrieval and reciprocal rank fusion, plus the chunked index.

Every retriever returns document ids ranked best-first. Dense retrieval here uses LSA
(TF-IDF + truncated SVD): genuinely dense vectors that capture co-occurrence, and fully
offline. A transformer embedder can replace `DenseIndex` behind the same interface.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import chunk, tokenize


@dataclass(frozen=True)
class Chunk:
    id: str          # unique chunk id: "<doc_id>#<n>"
    doc_id: str
    title: str
    text: str        # original text, used for citations
    indexed: str     # text actually indexed: contextual prefix + text


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(texts))
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(texts)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for w in set(tokenize(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(w, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


class DenseIndex:
    def __init__(self, texts: list[str], dims: int = 128):
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        tfidf = self.vec.fit_transform(texts)
        dims = max(2, min(dims, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=0)
        self.matrix = self._norm(self.svd.fit_transform(tfidf))

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)

    def scores(self, query: str) -> np.ndarray:
        q = self._norm(self.svd.transform(self.vec.transform([query])))
        return (self.matrix @ q.T).ravel()


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: only rank positions matter, so score scales never need comparing."""
    s: dict[str, float] = {}
    for ranking in rankings:
        for i, d in enumerate(ranking):
            s[d] = s.get(d, 0.0) + 1.0 / (k + i + 1)
    return sorted(s, key=lambda d: (-s[d], d))


def load_corpus(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class HybridIndex:
    MODES = ("bm25", "dense", "hybrid")

    def __init__(self, corpus: list[dict], chunk_size: int = 3, overlap: int = 1):
        self.chunks: list[Chunk] = []
        for doc in corpus:
            for n, piece in enumerate(chunk(doc["text"], chunk_size, overlap)):
                # Contextual prefix: the passage title is indexed with every chunk (a static stand-in
                # for an LLM-written context sentence).
                self.chunks.append(Chunk(f"{doc['id']}#{n}", doc["id"], doc["title"], piece, f"{doc['title']}. {piece}"))
        texts = [c.indexed for c in self.chunks]
        self.by_doc: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            self.by_doc.setdefault(c.doc_id, []).append(c)
        self.bm25 = BM25(texts)
        self.dense = DenseIndex(texts)

    def _rank_chunks(self, scores: np.ndarray) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if scores[i] > 0]

    def search_chunks(self, query: str, mode: str = "hybrid", k: int = 5, pool: int = 50) -> list[tuple[Chunk, float]]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        bs = self.bm25.scores(query) if mode in ("bm25", "hybrid") else None
        ds = self.dense.scores(query) if mode in ("dense", "hybrid") else None
        if mode == "bm25":
            ranked = [(i, float(bs[i])) for i in self._rank_chunks(bs)[:pool]]
        elif mode == "dense":
            ranked = [(i, float(ds[i])) for i in self._rank_chunks(ds)[:pool]]
        else:
            b = self._rank_chunks(bs)[:pool]
            d = self._rank_chunks(ds)[:pool]
            sc: dict[int, float] = {}
            for ranking in (b, d):
                for pos, i in enumerate(ranking):
                    sc[i] = sc.get(i, 0.0) + 1.0 / (60 + pos + 1)
            ranked = sorted(sc.items(), key=lambda x: (-x[1], x[0]))
        return [(self.chunks[i], s) for i, s in ranked[:k]]

    def search_docs(self, query: str, mode: str = "hybrid", k: int = 5) -> list[str]:
        """Document-level ranking (best chunk per document), used for evaluation."""
        seen, out = set(), []
        for c, _ in self.search_chunks(query, mode, k=200):
            if c.doc_id not in seen:
                seen.add(c.doc_id)
                out.append(c.doc_id)
            if len(out) == k:
                break
        return out
