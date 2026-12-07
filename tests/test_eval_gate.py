"""Regression gate: hybrid recall@5 must not fall below the recorded baseline."""
import json
import statistics
from pathlib import Path

from scripts.evaluate import evaluate


def test_hybrid_recall_not_below_baseline():
    _, rows, _, _ = evaluate()
    base = json.loads(Path("eval/baseline.json").read_text())["hybrid_recall_at_5"]
    assert statistics.mean(rows["hybrid"]["all_recall"]) >= base


def test_hybrid_at_least_matches_best_single_retriever_recall():
    _, rows, _, _ = evaluate()
    m = {k: statistics.mean(rows[k]["all_recall"]) for k in rows}
    assert m["hybrid"] >= max(m["bm25"], m["dense"])
