import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answer import answer
from .retrievers import HybridIndex, load_corpus

CORPUS = Path(os.getenv("CORPUS_PATH", Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"))
app = FastAPI(title="Hybrid RAG with verified citations", version="0.1.0")
index = HybridIndex(load_corpus(CORPUS))


class Query(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    mode: str = "hybrid"
    k: int = Field(default=5, ge=1, le=20)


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
