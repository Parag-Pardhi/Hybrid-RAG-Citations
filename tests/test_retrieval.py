from pathlib import Path

from app.retrievers import BM25, HybridIndex, load_corpus, rrf
from app.text import chunk, tokenize

DOCS = [
    {"id": "d1", "title": "Errors", "text": "Error code TS-999 means the export job timed out. Retry with a smaller batch."},
    {"id": "d2", "title": "Accounts", "text": "Reset your password and recover a locked account from the settings page."},
    {"id": "d3", "title": "Refunds", "text": "Returns are accepted within 30 days of purchase and refunded to the original payment method."},
]


def test_tokenize_splits_dotted_names():
    assert tokenize("shutil.copytree and the Cache") == ["shutil", "copytree", "cache"]


def test_bm25_finds_exact_identifier():
    bm = BM25([d["text"] for d in DOCS])
    assert int(bm.scores("TS-999").argmax()) == 0


def test_rrf_uses_ranks_not_scores():
    assert rrf([["a", "b"], ["b", "a"]]) == ["a", "b"]  # tie broken by id
    assert rrf([["a", "b", "c"], ["c", "b", "a"]])[0] in ("a", "c")
    assert rrf([["x"], ["x"]]) == ["x"]


def test_chunk_overlap_carries_sentence():
    text = "One a. Two b. Three c. Four d. Five e."
    cs = chunk(text, size=3, overlap=1)
    assert cs[0].split(". ")[-1].startswith("Three") and cs[1].startswith("Three")
    assert all(len(c.split(". ")) <= 3 for c in cs)


def test_index_modes_and_contextual_prefix():
    ix = HybridIndex(DOCS)
    assert ix.chunks[0].indexed.startswith("Errors.")          # title prefix is indexed
    assert ix.chunks[0].text == DOCS[0]["text"]                # original text kept for citations
    for mode in HybridIndex.MODES:
        assert ix.search_docs("TS-999 export timed out", mode, k=1) == ["d1"]


def test_invalid_mode_rejected():
    import pytest
    with pytest.raises(ValueError):
        HybridIndex(DOCS).search_chunks("x", "nope")


def test_real_corpus_loads():
    corpus = load_corpus(Path("data/corpus.jsonl"))
    assert len(corpus) > 250 and len({d["id"] for d in corpus}) == len(corpus)
