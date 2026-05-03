# Wiki Log

Append-only chronological record. Parseable with `grep "^## \[" log.md | tail -N`.

Operations: `ingest` | `query` | `lint` | `schema` | `shard`

---

## [2026-05-02] schema | Wiki initialized for superior-context project
   bootstrap: created wiki/ structure, SCHEMA.md customized for medical RAG domain.

## [2026-05-02] ingest | ADR-001: Iterative Centroid Pulling with Contextual Retrieval
   source page: wiki/sources/adr-001.md
   new entity pages: qwen3-embedding, weaviate, lm-studio, mediqa-dataset
   new concept pages: iterative-centroid-pulling, contextual-retrieval, four-collection-architecture, benchmark-pipeline, query-passage-asymmetry, vector-normalization

## [2026-05-02] ingest | Medical Query Rephrase Validation Checklist
   source page: wiki/sources/rephrase-checklist.md
   updated: iterative-centroid-pulling (cross-reference), mediqa-dataset (cross-reference)

## [2026-05-02] schema | Expanded to 5-collection architecture
   added: Combined_005 collection (context + pull α=0.05)
   added: context_count, pull_count, alpha_last tracking properties to all 5 collections
   updated: four-collection-architecture.md → five-collection-architecture

## [2026-05-02] ingest | Context summaries generated via Gemini CLI
   748 unique ground-truth docs for 26 failing queries
   batched 5 docs per gemini session, 4 parallel workers, ~10 min
   cached: results/contexts.json

## [2026-05-02] synthesis | PubMedBERT Run 2 complete + UI compare page
   updated: synthesis/benchmark-results.md (cross-model comparison added)
   updated: entities/pubmedbert.md (results + cosine sim analysis)
   updated: ADR.md (PubMedBERT results table)
   updated: ui.py — strategy-based colors, Model Comparison page, portable JSON loading

## [2026-05-02] schema | Multi-model architecture added
   new entity: wiki/entities/pubmedbert.md
   added: PubMedBERT 5-collection set (PubmedBERT_plain/anthropic/centroid/combined_001/combined_005)
   added: model_config.py — centralizes model→collection→dim→alpha mapping
   updated: all scripts accept --model flag (qwen3|pubmedbert)
   status: PubMedBERT model downloading; experiment pending

## [2026-05-02] synthesis | Run 1 benchmark complete
   new page: wiki/synthesis/benchmark-results.md
   key finding: centroid pull (α=0.01) best on R@3 (+6%); context alone hurts; combined_005 best MRR (+3.6%)
   bug fixed: contextual retrieval used [Context: ...]: bracket format instead of plain text prepend
   updated: contextual-retrieval.md, iterative-centroid-pulling.md, four-collection-architecture.md
