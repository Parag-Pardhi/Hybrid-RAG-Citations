Retrieval quality on 43 questions (document level, k=5).

| Question type (n) | BM25 recall@5 | Dense recall@5 | Hybrid recall@5 |
|---|---|---|---|
| Exact identifier (18) | 1.00 | 0.89 | 1.00 |
| Paraphrase (18) | 0.72 | 0.78 | 0.78 |
| Mixed (7) | 1.00 | 1.00 | 1.00 |
| All (43) | 0.88 | 0.86 | 0.91 |

| Metric | BM25 | Dense (LSA) | Hybrid (RRF) |
|---|---|---|---|
| MRR (all) | 0.820 | 0.678 | 0.703 |
| Median latency per query (ms) | 0.4 | 1.0 | 1.4 |
