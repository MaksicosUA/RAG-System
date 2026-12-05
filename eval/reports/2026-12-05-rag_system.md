# Eval · rag_system · 2026-12-05

- dataset: `eval/datasets/rag_system.jsonl`, 47 queries
- index version: 5
- pipeline_ver: `3:60ad2f63`
- embed model: `Qwen/Qwen3-Embedding-0.6B`
- rerank model: `BAAI/bge-reranker-v2-m3`
- latency: 3 warm-up queries per mode, then every query without the cache; cached: every query again after a run that fills the cache

## Results

| mode | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | p95 cached ms |
|---|---|---|---|---|---|---|
| bm25 | 0.691 | 0.650 | 0.594 | 10.4 | 11.8 | 0.9 |
| dense | 0.775 | 0.701 | 0.654 | 42.1 | 44.8 | 1.0 |
| hybrid | 0.853 | 0.722 | 0.698 | 40.9 | 44.7 | 0.8 |
| hybrid+rerank | 0.869 | 0.780 | 0.748 | 482.9 | 518.6 | 0.7 |

## By tag

### code (20 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.746 | 0.552 | 0.565 |
| dense | 0.771 | 0.671 | 0.635 |
| hybrid | 0.838 | 0.602 | 0.621 |
| hybrid+rerank | 0.812 | 0.692 | 0.675 |

### cross-lingual (6 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.667 | 0.528 | 0.495 |
| dense | 0.750 | 0.533 | 0.524 |
| hybrid | 0.917 | 0.450 | 0.532 |
| hybrid+rerank | 0.917 | 0.556 | 0.589 |

### docs (8 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.479 | 0.542 | 0.472 |
| dense | 0.896 | 0.698 | 0.685 |
| hybrid | 1.000 | 0.792 | 0.812 |
| hybrid+rerank | 1.000 | 0.938 | 0.928 |

### exact-identifier (12 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.958 | 0.758 | 0.794 |
| dense | 0.847 | 0.819 | 0.776 |
| hybrid | 1.000 | 0.767 | 0.804 |
| hybrid+rerank | 0.958 | 0.903 | 0.901 |

### fixtures (6 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.694 | 1.000 | 0.759 |
| dense | 0.764 | 0.917 | 0.772 |
| hybrid | 0.764 | 1.000 | 0.798 |
| hybrid+rerank | 0.889 | 1.000 | 0.867 |

### memory (8 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.812 | 0.742 | 0.682 |
| dense | 0.750 | 0.713 | 0.665 |
| hybrid | 0.875 | 0.733 | 0.710 |
| hybrid+rerank | 0.875 | 0.729 | 0.695 |

### paraphrase (10 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.542 | 0.394 | 0.376 |
| dense | 0.725 | 0.559 | 0.539 |
| hybrid | 0.675 | 0.483 | 0.477 |
| hybrid+rerank | 0.675 | 0.500 | 0.470 |

### pdf (5 queries)

| mode | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| bm25 | 0.613 | 0.650 | 0.565 |
| dense | 0.653 | 0.550 | 0.526 |
| hybrid | 0.753 | 0.740 | 0.682 |
| hybrid+rerank | 0.853 | 0.700 | 0.694 |

## First relevant rank

Rank of the first hit that answers the query, in the top 10; — when none does.

| id | tags | bm25 | dense | hybrid | hybrid+rerank |
|---|---|---|---|---|---|
| q01 | code, exact-identifier | 10 | 1 | 2 | 1 |
| q02 | code, exact-identifier | 1 | 3 | 2 | 1 |
| q03 | code, exact-identifier | 2 | 1 | 1 | 1 |
| q04 | code, exact-identifier | 1 | 1 | 1 | 1 |
| q05 | code, exact-identifier | 1 | 2 | 1 | 1 |
| q06 | code, exact-identifier | 2 | 1 | 2 | 1 |
| q07 | code, exact-identifier | 1 | 1 | 1 | 1 |
| q08 | code, exact-identifier | 2 | 1 | 2 | 2 |
| q09 | code, exact-identifier | 2 | — | 5 | 3 |
| q10 | code, exact-identifier | 1 | 1 | 1 | 1 |
| q11 | code, paraphrase | 2 | 1 | 1 | 1 |
| q12 | code, paraphrase | — | 3 | — | — |
| q13 | code, paraphrase | 2 | 2 | 2 | 3 |
| q14 | code, paraphrase | 2 | 2 | 2 | 2 |
| q15 | code, paraphrase | 2 | 1 | 2 | 1 |
| q16 | code, paraphrase | 3 | 2 | 4 | 3 |
| q17 | code, paraphrase | 9 | 1 | 1 | 1 |
| q18 | code, paraphrase | 2 | 9 | 3 | 4 |
| q19 | code, paraphrase | 2 | 2 | 2 | 3 |
| q20 | code, paraphrase | 2 | 7 | 4 | 4 |
| q21 | docs | 1 | 1 | 1 | 1 |
| q22 | docs, cross-lingual | — | 2 | 3 | 2 |
| q23 | docs, cross-lingual | 3 | 1 | 2 | 1 |
| q24 | docs | 1 | 4 | 1 | 1 |
| q25 | docs | — | 1 | 2 | 1 |
| q26 | docs | 1 | 2 | 1 | 1 |
| q27 | docs | — | 3 | 1 | 1 |
| q28 | docs | 1 | 1 | 1 | 1 |
| q29 | memory | 1 | 1 | 1 | 1 |
| q30 | memory, cross-lingual | 2 | — | 5 | 6 |
| q31 | memory, cross-lingual | 1 | 5 | 3 | 3 |
| q32 | memory | 10 | 1 | 1 | 1 |
| q33 | memory, cross-lingual | 1 | 1 | 1 | 1 |
| q34 | memory | 1 | 1 | 1 | 1 |
| q35 | memory, cross-lingual | 3 | 2 | 3 | 3 |
| q36 | memory | 1 | 1 | 1 | 1 |
| q37 | pdf | — | 2 | 2 | 4 |
| q38 | pdf | 1 | 1 | 1 | 1 |
| q39 | pdf | 4 | 4 | 5 | 4 |
| q40 | pdf | 1 | 1 | 1 | 1 |
| q41 | pdf | 1 | — | 1 | 1 |
| q42 | fixtures | 1 | 1 | 1 | 1 |
| q43 | fixtures | 1 | 1 | 1 | 1 |
| q44 | fixtures, exact-identifier | 1 | 1 | 1 | 1 |
| q45 | fixtures, exact-identifier | 1 | 1 | 1 | 1 |
| q46 | fixtures | 1 | 1 | 1 | 1 |
| q47 | fixtures | 1 | 2 | 1 | 1 |
