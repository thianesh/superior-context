---
type: concept
title: "Benchmark Pipeline"
tags: [benchmark, pipeline, retrieval, medical]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Benchmark Pipeline

The 4-step evaluation loop that measures, identifies failures, applies targeted optimizations, and re-measures. Runs against all 4 collections using the 50-query [[mediqa-dataset]].

## Dataset Facts

- **Queries:** 50 queries in `dataset/queries.json` — format: `[{id, text}, ...]`
- **Ground truth:** `dataset/qrels.json` — format: `{query_id: [doc_id, ...]}` — multiple relevant docs per query
- **Rephrased queries:** `dataset/rephrased_queries.json` — format: `{query_id: [rephrase1, rephrase2, rephrase3]}`
- **Corpus:** 2953 docs in `dataset/corpus.json` — format: `{doc_id: {text, title, metadata}}`

## Metrics

Computed per collection, per query, then averaged:

| Metric | Definition |
|---|---|
| **Recall@1** | Fraction of queries where a ground-truth doc appears in rank 1 |
| **Recall@3** | Fraction of queries where a ground-truth doc appears in ranks 1-3 |
| **MRR** | Mean Reciprocal Rank — mean of 1/rank of first ground-truth doc |
| **NDCG@3** | Normalized Discounted Cumulative Gain at cutoff 3 |

Because `qrels.json` has multiple relevant docs per query, Recall@k is 1 if **any** ground-truth doc appears in the top-k results.

## Step 1: Baseline Benchmark

Run each of 50 queries against all 4 collections using [[weaviate]] `near_vector` (cosine) search, top-10 candidates. Compute all 4 metrics per collection.

Expected result at this step: all 4 collections have identical scores (since all vectors are identical post-Phase 1).

## Step 2: Failure Identification

For each query, check if any ground-truth doc appears in Top-3. Queries where none do are "failing" and will receive targeted upgrades.

`plain_embedding` never receives upgrades regardless — it is the permanent control.

## Step 3: Targeted Upgrades

For each failing query:
- **Strategy A** (`anthropic_context`): re-embed with [[contextual-retrieval]].
- **Strategy B** (`centroid_pulling`): apply [[iterative-centroid-pulling]] using rephrased query centroid.
- **Strategy C** (`combined_context_centroid`): both A and B.

Updates happen at the Weaviate vector level — the stored text property is also updated (for Strategy A, to the enriched text; for Strategy B, the original text remains but the vector changes).

## Step 4: Re-Benchmark

Re-run all 50 queries against all 4 collections. Compute same 4 metrics. Produce comparison output:

- Before vs after table per collection.
- Side-by-side bar chart: 4 collections × 4 metrics × 2 time points.

Results filed in `wiki/synthesis/benchmark-results.md` after each run.

## Open Questions

- What fraction of 50 queries will be "failing" at baseline? [[open-question]]
- Will Strategy C always outperform A and B individually, or can combining them hurt? [[open-question]]
- What α_max prevents over-pulling without leaving docs unreachably far from Top-3? [[open-question]]

## References

- [[adr-001]]
- [[mediqa-dataset]]
- [[four-collection-architecture]]
- [[iterative-centroid-pulling]]
- [[contextual-retrieval]]
