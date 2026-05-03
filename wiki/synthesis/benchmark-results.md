---
type: synthesis
title: "Benchmark Results — Run 1 (2026-05-02)"
tags: [benchmark, results, centroid-pulling, contextual-retrieval]
created: 2026-05-02
updated: 2026-05-02
---

# Benchmark Results — Run 1

First complete benchmark cycle: baseline → targeted upgrades → re-benchmark.

## Dataset

- 50 queries, 2953 corpus docs, 50 qrels entries (multiple relevant docs per query)
- 26 failing queries (no ground-truth in top-3 at baseline) — 52% failure rate
- 748 unique ground-truth docs across failing queries (avg ~29 per failing query; range 1–253)

## Baseline (all collections identical)

All 5 collections start from identical plain-text vectors:

| Metric | Score |
|---|---|
| Recall@1 | 0.300 |
| Recall@3 | 0.480 |
| MRR | 0.404 |
| NDCG@3 | 0.292 |

## Post-Upgrade Results

| Collection | R@1 | R@3 | MRR | NDCG@3 |
|---|---|---|---|---|
| Plain_embedding (control) | 0.300 | 0.480 | 0.404 | 0.292 |
| Anthropic_context | 0.280 | 0.440 | 0.381 | 0.275 |
| Centroid_pulling (α=0.01) | 0.300 | **0.540** | 0.423 | **0.313** |
| Combined_001 (α=0.01) | 0.280 | 0.480 | 0.387 | 0.284 |
| Combined_005 (α=0.05) | 0.300 | 0.520 | **0.440** | 0.305 |

## Delta vs Baseline

| Collection | ΔR@1 | ΔR@3 | ΔMRR | ΔNDCG@3 |
|---|---|---|---|---|
| Anthropic_context | -0.020 | -0.040 | -0.023 | -0.017 |
| Centroid_pulling | **+0.000** | **+0.060** | +0.019 | **+0.021** |
| Combined_001 | -0.020 | +0.000 | -0.017 | -0.008 |
| Combined_005 | +0.000 | +0.040 | **+0.036** | +0.013 |

## Key Findings

### 1. Centroid pulling alone is the strongest strategy on R@3 and NDCG@3
Pure centroid pull (α=0.01) on plain vectors achieves the largest R@3 gain (+6%). No text changes — purely a vector-space operation.

### 2. Contextual retrieval alone hurts
`Anthropic_context` degrades on all metrics. Root cause: context summary prepended to doc text shifts embedding vectors away from plain query vectors. Queries embed as raw text; enriched docs embed into a "meta-description" region of the embedding space.

### 3. Combined_005 recovers — centroid pull corrects context drift
`Combined_005` (α=0.05) is positive on R@3 (+4%) and best on MRR (+3.6%). The larger α pull partially compensates for context-induced drift. Lesson: if context is applied, a larger pull step is needed to re-align toward query space.

### 4. Combined_001 is neutral — pull too weak to compensate context drift
α=0.01 pull is insufficient to overcome the embedding shift caused by context prepend. R@3 unchanged, MRR slightly negative.

### 5. Embedding space mismatch is the core tension
Contextual retrieval was designed for BM25 (keyword search), not dense vector retrieval. The context prefix helps lexical matching but hurts cosine similarity. For dense retrieval, centroid pulling operates natively in the correct space.

## Implementation Notes

- **Format bug found and fixed:** Initial runs used `[Context: summary]: doc_text` format. Anthropic's method uses plain text prepend: `summary\n\ndoc_text`. First run results were worse; fixed results shown above.
- **One iteration only:** ADR specified iterative pulling until top-3; implemented as single-step pull (one application of shift formula). Multi-step iteration remains an open experiment.
- **Alpha discussion:** Unit-normalized 1024-dim vectors have component RMS ≈ 0.031 (range ~[-0.1, 0.1]). α=0.01 shifts vector 1% toward centroid per step; α=0.05 shifts 5%. Both are conservative.
- **Context generation:** 748 summaries generated via Gemini CLI (gemini-2.5-pro), batched 5 docs per subprocess call, 4 parallel workers, ~10 min total.

## Open Questions

- Would Qwen3 instruction-prefix asymmetric embedding fix the context-hurts problem?
- Would multi-step iteration (vs one-shot) meaningfully improve centroid pulling?
- Does α=0.05 combined outperform α=0.01 combined because of alpha or because of the pull baseline?

## Run 2 — PubMedBERT-109M (2026-05-02)

### Baseline
R@1=0.260, R@3=0.420, MRR=0.345, NDCG@3=0.269 — lower than Qwen3 across all metrics.

### Post-Tune Deltas
| Strategy | ΔR@3 | ΔMRR |
|---|---|---|
| Anthropic context | +0.000 | -0.000 |
| Centroid (α=0.01) | +0.000 | +0.003 |
| Combined (α=0.01) | +0.000 | +0.002 |
| Combined (α=0.05) | **+0.020** | **+0.012** |

### Cross-Model Comparison

| Strategy | Qwen3 ΔR@3 | Qwen3 ΔMRR | PubMedBERT ΔR@3 | PubMedBERT ΔMRR |
|---|---|---|---|---|
| Anthropic context | -0.040 | -0.023 | +0.000 | -0.000 |
| Centroid α=0.01 | **+0.060** | +0.019 | +0.000 | +0.003 |
| Combined α=0.01 | +0.000 | -0.017 | +0.000 | +0.002 |
| Combined α=0.05 | +0.040 | **+0.036** | +0.020 | +0.012 |

### Key Cross-Model Findings

1. **Combined_005 positive on both** — only strategy with consistent gains across both architectures.
2. **Centroid pull model-dependent** — +6% R@3 for Qwen3, +0% for PubMedBERT. Root cause: PubMedBERT doc-centroid cosine sim = 0.05–0.19 vs Qwen3 0.26–0.66. MLM embeddings not optimized for cosine similarity space.
3. **Context effects flip** — hurts Qwen3 (general model, context shifts away from query space), neutral for PubMedBERT (domain model, medical summaries embed more naturally).
4. **Qwen3 stronger overall** — 14% higher R@3 at baseline (0.480 vs 0.420). Retrieval-trained models outperform MLM models for dense retrieval without fine-tuning.
5. **Effectiveness scales with embedding space quality** — centroid pull works best when doc and query vectors are already in a well-structured cosine similarity space.

## References

- [[benchmark-pipeline]]
- [[four-collection-architecture]]
- [[contextual-retrieval]]
- [[iterative-centroid-pulling]]
