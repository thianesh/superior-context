---
type: entity
title: "PubMedBERT-109M"
tags: [embedding, model, biomedical, bert]
created: 2026-05-02
updated: 2026-05-02
---

# PubMedBERT-109M

Domain-specific biomedical BERT embedding model used as the second embedding model in the benchmark replication experiment.

## Specs

| Property | Value |
|---|---|
| HuggingFace ID | `cmiralop/BiomedNLP-PubMedBERT-Base-Uncased-Abstract-Fulltext-109M` |
| Architecture | BERT Base |
| Parameters | 109M |
| Vector dimension | 768 |
| Training data | PubMed abstracts + full texts (biomedical domain) |
| Served via | [[lm-studio]] at `http://127.0.0.1:1234` |
| LM Studio model name | TBC — confirm after model loads in LM Studio |

## Why This Model

Contrasts with [[qwen3-embedding]] on two axes:
1. **Domain:** PubMedBERT is biomedical-specific; Qwen3 is general-purpose
2. **Size/dim:** 109M / 768-dim vs 600M / 1024-dim

If centroid pulling improvements hold across both models, the result is model-architecture-agnostic.

## Collections

5 collections prefixed `PubmedBERT_*`:

| Collection | Strategy | α |
|---|---|---|
| `PubmedBERT_plain` | Baseline, control | — |
| `PubmedBERT_anthropic` | Context only | — |
| `PubmedBERT_centroid` | Pull only | 0.01 |
| `PubmedBERT_combined_001` | Context + pull | 0.01 |
| `PubmedBERT_combined_005` | Context + pull | 0.05 |

## Benchmark Results (Run 1, 2026-05-02)

**Baseline:** R@1=0.260, R@3=0.420, MRR=0.345, NDCG@3=0.269 (lower than Qwen3 R@3=0.480)

**Post-tune deltas:**
| Strategy | ΔR@1 | ΔR@3 | ΔMRR | ΔNDCG@3 |
|---|---|---|---|---|
| Anthropic context | +0.020 | +0.000 | -0.000 | +0.002 |
| Centroid (α=0.01) | +0.000 | +0.000 | +0.003 | +0.000 |
| Combined (α=0.01) | +0.020 | +0.000 | +0.002 | +0.002 |
| Combined (α=0.05) | +0.020 | **+0.020** | **+0.012** | **+0.012** |

**Key finding: centroid pull nearly ineffective.** Doc-centroid cosine similarity is 0.05–0.19 (vs 0.26–0.66 for Qwen3). At α=0.01, each step shifts similarity by only +0.001 to +0.010 — insufficient to change rankings. PubMedBERT is an MLM (masked language model), not trained for retrieval — CLS token embeddings don't form tight cosine similarity clusters.

**Context does not hurt** (unlike Qwen3) — domain model embeds medical summaries more naturally.

**Combined_005 wins** on both models — consistent signal across architectures.

## Status

Complete (2026-05-02).

## References

- [[entities/qwen3-embedding]] — first model for comparison
- [[concepts/four-collection-architecture]]
- [[synthesis/benchmark-results]] — Run 1 (Qwen3 results to compare against)
