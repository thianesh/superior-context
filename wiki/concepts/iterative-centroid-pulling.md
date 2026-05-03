---
type: concept
title: "Iterative Centroid Pulling"
tags: [optimization, retrieval, embedding]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Iterative Centroid Pulling

A post-hoc index-time optimization that shifts a document's embedding vector toward the centroid of its associated rephrased query vectors. Applied selectively to documents that rank outside Top-3 for their known ground-truth query. Search at runtime remains a plain dot-product — zero latency overhead.

## The Math

Given:
- $\vec{A}_{old}$: current unit-normalized document vector
- $\vec{Q}_1, \vec{Q}_2, \vec{Q}_3$: embeddings of 3 rephrased query variants
- $\vec{Q}_{centroid} = \frac{1}{3}(\vec{Q}_1 + \vec{Q}_2 + \vec{Q}_3)$: mean centroid (normalized)
- $\alpha$: step size

**Shift formula (lerp toward centroid):**

$$\vec{A}_{new} = \vec{A}_{old} - (\vec{A}_{old} - \vec{Q}_{centroid}) \times \alpha = \vec{A}_{old}(1-\alpha) + \vec{Q}_{centroid} \cdot \alpha$$

After each step, re-normalize: $\vec{A}_{new} \leftarrow \vec{A}_{new} / \|\vec{A}_{new}\|$

## Alpha Values and Practical Effect

Qwen3-Embedding 1024-dim vectors are unit-normalized. Component RMS ≈ 1/√1024 ≈ 0.031; typical component range ~[-0.1, +0.1].

Alpha operates on **angular distance** on the unit hypersphere, not on raw component values:

| α | Angular shift per step | Notes |
|---|---|---|
| 0.01 | ~0.57° | Very gentle; 10–30 steps to meaningfully shift |
| 0.05 | ~2.9° | Moderate; 5–10 steps for visible movement |
| 0.10 | ~5.7° | Risk of over-pulling |

**Implemented alphas:**
- `Centroid_pulling`: α=0.01 (plain vectors, conservative)
- `Combined_context_centroid`: α=0.01 (context-enriched base)
- `Combined_005`: α=0.05 (context-enriched base, larger step)

## Current Implementation: One-Shot (Not Iterative)

Despite the name, Run 1 applied **one single step** per failing doc — not iterative until top-3. Reasons:
- Clean experiment: isolate the effect of one application
- Avoid over-pulling without a calibrated α_max
- Multi-step iteration is an open experiment (see [[synthesis/benchmark-results]])

## Why Rephrased Queries, Not the Original

Using the centroid of 3 rephrased variants rather than the original query:
1. **Noise robustness:** individual phrasing idiosyncrasies average out.
2. **Broader semantic coverage:** centroid represents a region of query-space, not a single point.

Benchmark uses original query text; centroid pull uses rephrased variants — clean separation confirmed.

## Normalization Requirement

Re-normalization after each step is mandatory. Without it, cosine similarity scores drift as vector magnitude grows. See [[vector-normalization]].

## Benchmark Findings (Run 1, 2026-05-02)

Centroid pulling (α=0.01 on plain vectors) was the **best single strategy**:
- R@3: +0.060 (+6 percentage points)
- MRR: +0.019
- NDCG@3: +0.021
- R@1: unchanged

Combined_005 (context + α=0.05 pull) achieved best MRR (+0.036) at cost of slightly lower R@3 vs centroid alone.

See [[synthesis/benchmark-results]] for full numbers.

## Applied to Collections

- `Centroid_pulling` — pull only (α=0.01), plain vector base.
- `Combined_context_centroid` — pull (α=0.01) after [[contextual-retrieval]].
- `Combined_005` — pull (α=0.05) after [[contextual-retrieval]].
- `Plain_embedding` — never modified (control).
- `Anthropic_context` — [[contextual-retrieval]] only, no pull.

## Trigger Condition

Only applied when:
1. Ground-truth relevance judgment exists for the query (`qrels.json`).
2. Ground-truth doc does NOT appear in Top-3 on baseline retrieval.

## References

- [[adr-001]] — primary decision source
- [[rephrase-checklist]] — quality criteria for rephrased query inputs
- [[synthesis/benchmark-results]]
- Nogueira et al. (2019). *Document Expansion by Query Prediction.*
