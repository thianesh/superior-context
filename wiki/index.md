# Wiki Index — Superior Context (Medical RAG)

Catalog of all pages. LLM reads this first to identify candidate pages before drilling into specifics. One line per page — keep tight.

Shard when > 150 pages or > 300 lines.

---

## Sources

- [[sources/adr-001]] — ADR-001: full architectural decision for Iterative Centroid Pulling + Contextual Retrieval dual-strategy RAG system.
- [[sources/rephrase-checklist]] — 5-criterion validation checklist for rephrased query variants used as centroid inputs.

## Entities

- [[entities/qwen3-embedding]] — Qwen3-Embedding-0.6B: 1024-dim model served via LM Studio; embedding model for Run 1.
- [[entities/pubmedbert]] — PubMedBERT-109M: 768-dim biomedical BERT; second model for replication experiment (downloading).
- [[entities/weaviate]] — Weaviate vector DB: hosts all 10 collections (5 per model, HNSW, cosine, anonymous local access).
- [[entities/lm-studio]] — LM Studio: local OpenAI-compatible server running embedding models at `http://127.0.0.1:1234`.
- [[entities/mediqa-dataset]] — MediQA Dataset: 50 queries, 2953 corpus docs, qrels, and 3 rephrased variants per query.

## Concepts

- [[concepts/iterative-centroid-pulling]] — Index-time vector shift toward rephrased query centroid; α=0.01 (plain), α=0.01/0.05 (combined); one-shot implemented in Run 1.
- [[concepts/contextual-retrieval]] — Plain-text LLM summary prepended to doc before re-embedding; Anthropic method applied surgically. Plain prepend format critical — brackets hurt.
- [[concepts/four-collection-architecture]] — 5 Weaviate collections (plain/context/centroid/combined_001/combined_005); all start identical; metadata tracks context_count, pull_count, alpha_last.
- [[concepts/benchmark-pipeline]] — 4-step loop: baseline benchmark → failure filter → targeted upgrades → re-benchmark with metrics plot.
- [[concepts/query-passage-asymmetry]] — Core medical RAG problem: colloquial queries vs technical corpus; the motivation for both strategies.
- [[concepts/vector-normalization]] — Re-normalize to unit length after each centroid pull step; required for cosine correctness.

## Synthesis

- [[synthesis/benchmark-results]] — Run 1 (2026-05-02): centroid pull +6% R@3; context alone hurts; combined_005 best MRR +3.6%.
