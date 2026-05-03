# Wiki Schema — Superior Context (Medical RAG)

This wiki documents the research, architecture decisions, and implementation of a medical-domain RAG system using Iterative Centroid Pulling and Contextual Retrieval. Read this file first before any wiki operation — conventions here override the llm-wiki skill defaults.

## Wiki location

- Wiki root: `wiki/`
- Raw sources: `raw/`
- Asset/image storage: `raw/assets/`

## Page types

- `source` (in `wiki/sources/`) — one summary page per ingested source (ADR, checklists, papers).
- `entity` (in `wiki/entities/`) — specific things: models, tools, datasets, collections.
- `concept` (in `wiki/concepts/`) — ideas, methods, strategies, metrics.
- `synthesis` (in `wiki/synthesis/`) — benchmark results, cross-strategy comparisons, query answers filed back.

## Tag taxonomy

- `retrieval` — vector/keyword search mechanisms.
- `embedding` — embedding models, dimensions, tokenization.
- `optimization` — strategies that improve retrieval (pulling, contextualizing).
- `benchmark` — evaluation, metrics, ranking measurement.
- `strategy` — one of the 4 collection strategies in this system.
- `medical` — domain-specific content (queries, corpus characteristics).
- `dataset` — query/corpus/qrels/rephrased data files.
- `pipeline` — ingestion, processing, or evaluation pipelines.
- `decision` — ADRs and architectural choices.
- `open-question` — unresolved questions flagged for follow-up.
- `contested` — claims where experiments contradict each other.

## The 4-Collection Architecture (core invariant)

All 4 Weaviate collections start with identical plain-text vectors (Phase 1 baseline). Upgrades applied selectively per failing query only (Phase 2):

| Collection | Strategy | Modified? |
|---|---|---|
| `plain_embedding` | Baseline dense retrieval | Never modified — pure control |
| `anthropic_context` | Contextual re-embedding with surrounding chunks | Per failing doc only |
| `centroid_pulling` | Vector shift toward rephrased query centroid | Per failing doc only |
| `combined_context_centroid` | Both context + centroid pull | Per failing doc only |

## Page sizing

- Soft cap: 400 lines. Consider splitting.
- Hard cap: 800 lines. Must split.

## Frontmatter requirements

Every page must have: `type`, `title`, `tags`, `created`, `updated`.
- `source` pages add: `raw`, `ingested`
- Non-source pages add: `sources` (list of source-summary slugs drawn from)

## Index structure

Currently flat — single `wiki/index.md`. Shard when > 150 pages or > 300 lines.

## Workflow customizations

- Benchmark results always go in `wiki/synthesis/` with a table of Recall@1, Recall@3, MRR, NDCG@3.
- ADR decisions are primary sources; flag contradictions explicitly, never silently overwrite.
- Math notation (LaTeX) preserved as-is from source.

## User preferences

- Keep concept pages focused on math and implementation — no filler prose.
- Metric tables preferred over prose summaries for benchmark results.

## Lint cadence

- Structural lint: after every 5 ingests.
- Semantic lint: after every benchmark run or major architecture decision.
