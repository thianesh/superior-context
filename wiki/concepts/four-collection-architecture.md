---
type: concept
title: "Five-Collection Architecture"
tags: [strategy, retrieval, benchmark, pipeline]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Five-Collection Architecture

The system maintains **5** [[weaviate]] collections (expanded from 4 in original ADR to add `Combined_005` for alpha comparison). All start with identical plain-text vectors (Phase 1 baseline). Each collection is the target of a distinct optimization strategy.

## Collections

| Collection | Strategy | α | Vectors Modified? |
|---|---|---|---|
| `Plain_embedding` | Baseline dense retrieval | — | **Never** — pure control |
| `Anthropic_context` | [[contextual-retrieval]] only | — | Per failing doc |
| `Centroid_pulling` | [[iterative-centroid-pulling]] only | 0.01 | Per failing doc |
| `Combined_context_centroid` | Context + pull | 0.01 | Per failing doc |
| `Combined_005` | Context + pull | 0.05 | Per failing doc |

`Combined_005` was added to compare alpha sensitivity: same strategy as `Combined_context_centroid` but larger α step.

## Metadata Tracking (per object)

All 5 collections include tracking properties set at object level:

| Property | Type | Meaning |
|---|---|---|
| `context_count` | INT | Times contextualization applied (0 = untouched) |
| `pull_count` | INT | Times centroid pull applied (0 = untouched) |
| `alpha_last` | NUMBER | Alpha used in most recent pull (0.0 if never pulled) |

Guards in `tune.py`: skip if `context_count > 0` (for context step) or `pull_count > 0` (for pull step). Counts not booleans — supports future multi-iteration tracking.

## Phase 1: Uniform Baseline

All 2953 documents embedded as plain text using [[qwen3-embedding]] via [[lm-studio]]. Same vector written to all 5 collections. No LLM calls during Phase 1.

`Combined_005` seeded by copying vectors from `Plain_embedding` (not re-embedded).

Result: all 5 collections identical → any performance difference after Phase 2 is attributable purely to the applied strategy.

## Phase 2: Surgical Upgrades

Applied per-document, per-failing-query after baseline benchmark:

1. Run [[benchmark-pipeline]] → identify queries with no ground-truth in Top-3 (26/50 in Run 1).
2. Pre-generate context summaries for all 748 unique ground-truth docs → `results/contexts.json`.
3. For each failing query's ground-truth docs, apply per collection:
   - `Anthropic_context`: contextualize (plain prepend format) → re-embed.
   - `Centroid_pulling`: embed 3 rephrases → centroid → pull α=0.01 → re-normalize.
   - `Combined_context_centroid`: contextualize → re-embed → pull α=0.01 → re-normalize.
   - `Combined_005`: contextualize → re-embed → pull α=0.05 → re-normalize.
   - `Plain_embedding`: **untouched**.

## Slot Allocation (Runtime)

When serving results to users, Top-3 slots:
- **Slot 1:** Result from `Combined_005` (best MRR in Run 1).
- **Slots 2-3:** Highest-scoring results from `Plain_embedding` (generic baseline).

## Benchmark Results Summary (Run 1)

| Collection | ΔR@3 | ΔMRR |
|---|---|---|
| Anthropic_context | −0.040 | −0.023 |
| Centroid_pulling | **+0.060** | +0.019 |
| Combined_001 | +0.000 | −0.017 |
| Combined_005 | +0.040 | **+0.036** |

See [[synthesis/benchmark-results]] for full metrics.

## References

- [[adr-001]] — primary decision source
- [[contextual-retrieval]]
- [[iterative-centroid-pulling]]
- [[benchmark-pipeline]]
- [[synthesis/benchmark-results]]
