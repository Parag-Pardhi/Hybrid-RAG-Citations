"""Evaluate bm25 / dense / hybrid retrieval on eval/questions.jsonl and write docs/eval_results.md.

Metrics (document level, best chunk per document):
  recall@5 = fraction of gold documents found in the top 5
  MRR      = mean reciprocal rank of the first gold document
Run:  python scripts/evaluate.py [--check]   (--check fails if hybrid recall@5 drops below eval/baseline.json)
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retrievers import HybridIndex, load_corpus  # noqa: E402

K = 5
MODES = ("bm25", "dense", "hybrid")


def evaluate():
    index = HybridIndex(load_corpus(ROOT / "data" / "corpus.jsonl"))
    questions = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()]
    rows = {m: defaultdict(list) for m in MODES}
    lat = {m: [] for m in MODES}
    misses = defaultdict(list)
    for q in questions:
        gold = set(q["gold"])
        for m in MODES:
            t0 = time.perf_counter()
            ranked = index.search_docs(q["question"], m, k=50)
            lat[m].append((time.perf_counter() - t0) * 1000)
            top = ranked[:K]
            recall = len(gold & set(top)) / len(gold)
            rr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in gold), 0.0)
            for key in ("all", q["type"]):
                rows[m][key + "_recall"].append(recall)
                rows[m][key + "_mrr"].append(rr)
            if recall == 0:
                misses[m].append(q["question"])
    return questions, rows, lat, misses


def table(questions, rows, lat):
    counts = defaultdict(int)
    for q in questions:
        counts[q["type"]] += 1
    lines = [f"Retrieval quality on {len(questions)} questions (document level, k={K}).", ""]
    lines += ["| Question type (n) | BM25 recall@5 | Dense recall@5 | Hybrid recall@5 |", "|---|---|---|---|"]
    for key, label in (("exact", "Exact identifier"), ("paraphrase", "Paraphrase"), ("mixed", "Mixed"), ("all", "All")):
        n = len(questions) if key == "all" else counts[key]
        cells = " | ".join(f"{statistics.mean(rows[m][key + '_recall']):.2f}" for m in MODES)
        lines.append(f"| {label} ({n}) | {cells} |")
    lines += ["", "| Metric | BM25 | Dense (LSA) | Hybrid (RRF) |", "|---|---|---|---|"]
    lines.append("| MRR (all) | " + " | ".join(f"{statistics.mean(rows[m]['all_mrr']):.3f}" for m in MODES) + " |")
    lines.append("| Median latency per query (ms) | " + " | ".join(f"{statistics.median(lat[m]):.1f}" for m in MODES) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    questions, rows, lat, misses = evaluate()
    md = table(questions, rows, lat)
    print(md)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "eval_results.md").write_text(md + "\n", encoding="utf-8")
    json.dump({m: {"misses": misses[m]} for m in MODES}, open(ROOT / "docs" / "eval_misses.json", "w"), indent=2)
    hybrid = statistics.mean(rows["hybrid"]["all_recall"])
    if args.check:
        base = json.loads((ROOT / "eval" / "baseline.json").read_text())["hybrid_recall_at_5"]
        if hybrid + 1e-9 < base:
            print(f"\nREGRESSION: hybrid recall@5 {hybrid:.3f} < baseline {base:.3f}")
            sys.exit(1)
        print(f"\nOK: hybrid recall@5 {hybrid:.3f} >= baseline {base:.3f}")


if __name__ == "__main__":
    main()
