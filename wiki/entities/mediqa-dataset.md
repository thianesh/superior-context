---
type: entity
title: "MediQA Dataset (Project)"
tags: [dataset, medical, benchmark]
sources: [adr-001, rephrase-checklist]
created: 2026-05-02
updated: 2026-05-02
---

# MediQA Dataset

The medical information retrieval dataset used to benchmark all 4 collections. Consists of queries, a document corpus, ground-truth relevance judgments, and pre-generated rephrased query variants.

## Files

| File | Format | Size |
|---|---|---|
| `dataset/queries.json` | `[{id, text}, ...]` | 50 queries |
| `dataset/corpus.json` | `{doc_id: {text, title, metadata}}` | 2,953 documents |
| `dataset/qrels.json` | `{query_id: [doc_id, ...]}` | Multiple relevant docs per query |
| `dataset/rephrased_queries.json` | `{query_id: [rephrase1, rephrase2, rephrase3]}` | 3 rephrases per query |

## Corpus Statistics

| Stat | Value |
|---|---|
| Total documents | 2,953 |
| Max token length | 2,252 tokens (`MED-957`) |
| Min token length | 15 tokens (`MED-5063`) |
| Median token length | 326 tokens |
| Mean token length | 327 tokens |
| Docs > 1,024 tokens | 6 (0.2%) |
| Docs > 4,096 tokens | 0 |

Token counts approximate via `cl100k_base` BPE. All documents fit comfortably within 4,096 token model context.

## Query Characteristics

50 queries spanning lay-language (`"memory"`, `"pork"`, `"veal"`) to formal medical titles (`"Prolonged Liver Function Enhancement From Broccoli"`). Exhibits strong [[query-passage-asymmetry]].

Doc IDs follow format `MED-NNNN`. Query IDs follow format `PLAIN-NNNN`.

## Rephrased Queries

3 variants per query, validated against the [[rephrase-checklist]]. Used as inputs to [[iterative-centroid-pulling]] — centroid computed from 3 rephrased query embeddings, not the original.

Key quality criteria: must have linguistic diversity (different sentence structure + vocabulary) while preserving medical entity integrity and semantic intent.

## References

- [[adr-001]]
- [[rephrase-checklist]]
- [[benchmark-pipeline]]
- [[query-passage-asymmetry]]
