---
type: concept
title: "Query-Passage Asymmetry"
tags: [retrieval, medical, embedding]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Query-Passage Asymmetry

The core retrieval challenge in medical domain RAG: queries and documents occupy different semantic registers in embedding space. Dense retrieval assumes queries and passages are similar enough in form that their embeddings will be close — this assumption breaks in specialized domains.

## The Medical Case

- **Queries:** Symptomatic, colloquial, or lay-language. Example: `"What is the best treatment for heart failure in elderly patients?"`
- **Corpus:** Technical, information-dense, formal medical literature. Example: `"In patients ≥65 years with NYHA class III-IV HFrEF, ACE inhibitors demonstrated a 16% reduction in all-cause mortality..."`

Even a powerful embedding model like [[qwen3-embedding]] may embed these far apart because of surface-level form differences — the document never uses the word "best" or "treatment" in the same casual register as the query.

## Why Standard Dense Retrieval Fails

The embedding model learns to map semantically similar texts nearby. But "semantically similar" in its training distribution may not align with "medically relevant to this query." The model may rank a less-relevant but linguistically-similar document ahead of the ground-truth answer.

## Mitigations in This System

Two complementary strategies address the asymmetry:

1. **[[contextual-retrieval]]** — makes documents more self-contained by prepending context that bridges the register gap. A document about ACE inhibitors becomes `[Context: Treatment of heart failure in elderly patients with reduced ejection fraction]: In patients ≥65 years...` — now the embedding includes both technical content and lay-language framing.

2. **[[iterative-centroid-pulling]]** — directly moves the document vector toward the embedding space region where queries for this document naturally land. Bypasses the register gap entirely at the vector level.

## This System's Dataset Characteristics

From the 50-query [[mediqa-dataset]], queries range from colloquial (`"memory"`, `"pork"`, `"veal"`) to formal (`"Prolonged Liver Function Enhancement From Broccoli"`). The corpus has max token length 2,252, median 326 — short, focused passages. The asymmetry is primarily about register, not length.

## References

- [[adr-001]]
- [[contextual-retrieval]]
- [[iterative-centroid-pulling]]
