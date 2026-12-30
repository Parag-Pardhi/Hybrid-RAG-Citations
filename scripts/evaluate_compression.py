"""Measure context compression on eval/evidence.jsonl and write docs/compression_results.md.

Tokens are counted with tiktoken's cl100k_base. "Answer kept" means every labelled answer sentence
is still in the context, word for word. No LLM is called, so this does not measure answer quality.
Run:  pip install -r requirements-dev.txt && python scripts/evaluate_compression.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.compress import compress, merge, render  # noqa: E402
from app.retrievers import HybridIndex, load_corpus  # noqa: E402

K = 5
SETS = ("original", "detail", "held-out")
DEFAULT = "Top 1 whole, opening + best 1 of the rest (default)"
METHODS = {
    "No compression": lambda ix, q, ch: [(c.doc_id, [c.text]) for c in ch],
    "Retrieve 2 chunks instead of 5": lambda ix, q, ch: [(c.doc_id, [c.text]) for c in ch[:2]],
    "Remove repeated sentences": lambda ix, q, ch: merge(ch),
    "Opening sentence only": lambda ix, q, ch: compress(ix, q, ch, keep=0, whole=0)[0],
    "Opening + best 2": lambda ix, q, ch: compress(ix, q, ch, keep=2, whole=0)[0],
    DEFAULT: lambda ix, q, ch: compress(ix, q, ch)[0],
    "Top 3 whole, opening of the rest": lambda ix, q, ch: compress(ix, q, ch, keep=0, whole=3)[0],
}


def evaluate(count):
    """Per method and question set: total tokens, and the ids of questions whose answer is in the context."""
    index = HybridIndex(load_corpus(ROOT / "data" / "corpus.jsonl"))
    questions = [json.loads(line) for line in (ROOT / "eval" / "evidence.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {m: {s: {"tokens": [], "kept": set()} for s in SETS} for m in METHODS}
    for q in questions:
        chunks = [c for c, _ in index.search_chunks(q["question"], "hybrid", K)]
        for name, method in METHODS.items():
            passages = method(index, q["question"], chunks)
            row = out[name][q["set"]]
            row["tokens"].append(count(render(passages)))
            text = " ".join(" ".join(kept) for doc_id, kept in passages if doc_id == q["doc"])
            if all(e in text for e in q["evidence"]):
                row["kept"].add(q["id"])
    return questions, out


def table(questions, out):
    n = {s: sum(q["set"] == s for q in questions) for s in SETS}
    raw = out["No compression"]
    lines = [f"Context compression with hybrid retrieval, k={K}. Tokens: tiktoken cl100k_base.", ""]
    lines += ["| Method | Median tokens | Tokens saved | " + " | ".join(f"Answer kept, {s} ({n[s]})" for s in SETS) + " |", "|---" * (3 + len(SETS)) + "|"]
    for name, row in out.items():
        tokens = [t for s in SETS for t in row[s]["tokens"]]
        saved = 1 - sum(tokens) / sum(t for s in SETS for t in raw[s]["tokens"])
        lines.append(f"| {name} | {statistics.median(tokens):.0f} | {saved:.0%} | " + " | ".join(str(len(row[s]["kept"])) for s in SETS) + " |")
    fresh = 1 - sum(out[DEFAULT]["held-out"]["tokens"]) / sum(raw["held-out"]["tokens"])
    lines += ["", f"Held-out questions only, default setting: {fresh:.0%} of tokens saved."]
    lost = sorted(set().union(*(raw[s]["kept"] - out[DEFAULT][s]["kept"] for s in SETS)))
    lines += ["", "Answers retrieved but lost by the default setting: " + (", ".join(f"{q['id']} ({q['question']})" for q in questions if q["id"] in lost) or "none") + "."]
    return "\n".join(lines)


def main():
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    md = table(*evaluate(lambda text: len(encoding.encode(text))))
    print(md)
    (ROOT / "docs" / "compression_results.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
