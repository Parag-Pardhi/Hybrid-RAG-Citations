import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answer import answer
from .compress import compress, estimate_tokens, render
from .retrievers import HybridIndex, load_corpus

CORPUS = Path(os.getenv("CORPUS_PATH", Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"))
app = FastAPI(title="Hybrid RAG with verified citations", version="0.1.0")
index = HybridIndex(load_corpus(CORPUS))


class Query(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    mode: str = "hybrid"
    k: int = Field(default=5, ge=1, le=20)


class ContextQuery(Query):
    keep: int = Field(default=1, ge=0, le=10, description="Matching sentences kept per document, besides its opening one")
    whole: int = Field(default=1, ge=0, le=20, description="Best-ranked chunks kept in full")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(index.chunks)}


@app.post("/search")
def search(q: Query):
    try:
        hits = index.search_chunks(q.query, q.mode, q.k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return [{"doc_id": c.doc_id, "chunk_id": c.id, "score": round(s, 5), "text": c.text} for c, s in hits]


@app.post("/ask")
def ask(q: Query):
    try:
        return answer(index, q.query, q.mode, k=min(q.k, 5))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/context")
def context(q: ContextQuery):
    """Retrieved passages, compressed for use in a prompt. Token counts are estimates."""
    try:
        chunks = [c for c, _ in index.search_chunks(q.query, q.mode, q.k)]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    passages, flagged = compress(index, q.query, chunks, q.keep, q.whole)
    text = render(passages)
    return {
        "context": text,
        "sources": [doc_id for doc_id, _ in passages],
        "estimated_tokens_before": estimate_tokens(render([(c.doc_id, [c.text]) for c in chunks])),
        "estimated_tokens_after": estimate_tokens(text),
        "flagged_sentences": flagged,
    }
