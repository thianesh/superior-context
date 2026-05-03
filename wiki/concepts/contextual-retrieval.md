---
type: concept
title: "Contextual Retrieval"
tags: [optimization, retrieval, embedding, medical]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Contextual Retrieval

An index-time strategy that enriches document chunks with a short LLM-generated summary of surrounding context before embedding. Transforms semantically ambiguous chunks into self-contained, discriminative vectors. Based on the Anthropic (2024) method.

## The Problem It Solves

A chunk like `"The dosage is 5mg"` embeds near every other dosage-related chunk regardless of which drug or condition it refers to. The embedding has lost the document-level context that disambiguates it.

## Correct Format — Plain Text Prepend

Anthropic's method prepends context as **plain text** directly before the chunk — no brackets, no tags, no separators:

```
This chunk discusses the treatment protocol for pediatric hypertension with Drug X,
specifically the recommended dosage guidelines for children under 12.

The dosage is 5mg.
```

**❌ Wrong (bracket format):**
```
[Context: Treatment of Pediatric Hypertension with Drug X]: The dosage is 5mg.
```

The bracket format introduces unnatural tokens that shift the embedding vector away from plain query vectors. Plain text prepend keeps the vector in the same semantic region as query embeddings.

## Implementation in This System

Applied selectively — only to documents that fail baseline ranking (NOT as a bulk preprocessing step):

1. Identify failing ground-truth document for a query.
2. Locate adjacent documents in corpus (prev doc + current doc + next doc by doc_id order).
3. Feed `[prev chunk text] + [current doc text] + [next chunk text]` to LLM (Gemini CLI).
4. LLM generates 1-2 sentence contextual summary.
5. Re-embed as `"{summary}\n\n{doc_text}"`.
6. Update vector in relevant collection.

Summaries pre-generated in batch (`generate_contexts.py`) → cached in `results/contexts.json`. `tune.py` reads from cache — no LLM calls at tune time.

**Why surrounding chunks:** The corpus is a flat document set (no explicit chunk hierarchy). Neighboring doc_ids serve as a proxy for "adjacent context" in the original source material.

## Applied to Collections

- `Anthropic_context` — contextual re-embedding only.
- `Combined_context_centroid` — contextual re-embedding + [[iterative-centroid-pulling]] (α=0.01).
- `Combined_005` — contextual re-embedding + [[iterative-centroid-pulling]] (α=0.05).

## Benchmark Findings (Run 1, 2026-05-02)

Context enrichment alone **hurt** performance (R@3 −4%, MRR −2.3%). Root cause: queries are embedded as plain text; enriched docs shift into a "meta-description" region of the embedding space → cosine similarity decreases.

Context + centroid pull (Combined_005, α=0.05) recovered and went positive (R@3 +4%, MRR +3.6%). The pull step re-aligns the context-shifted vector toward query space.

**Key insight:** Contextual retrieval was designed for BM25 (lexical search), not dense vector retrieval. For dense retrieval, centroid pulling is more native — it operates directly in the cosine similarity space.

See [[synthesis/benchmark-results]] for full numbers.

## Departure from Anthropic's Original Method

Anthropic's original method applies contextualization to **all** documents during ingestion. This system applies it **only to failing documents after ranking evaluation** — surgical rather than bulk.

| | Bulk (Anthropic original) | Surgical (this system) |
|---|---|---|
| LLM calls | All docs (2953) | Failing docs only (748) |
| Cost | High upfront | Low, on-demand |
| Coverage | All queries | Failing queries only |
| Baseline purity | Contaminated | Clean (pure baseline preserved) |

## References

- [[adr-001]] — primary decision source
- Anthropic (2024). *Contextual Retrieval.*
- [[four-collection-architecture]]
- [[synthesis/benchmark-results]]
