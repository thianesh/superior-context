---
type: entity
title: "Weaviate"
tags: [retrieval, pipeline]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Weaviate

Open-source vector database used as the retrieval backbone. Runs locally via Docker. Hosts all 4 collections of the [[four-collection-architecture]].

## Connection Details

| Setting | Value |
|---|---|
| Host | `localhost` |
| HTTP port | 8080 |
| gRPC port | 50051 |
| Auth | Anonymous access (no API key) |
| Client | `weaviate-client >= 4.0.0` |

## Index Configuration

All 4 collections use:
- Vectorizer: `none` (custom vectors supplied externally)
- Vector index: HNSW with cosine distance
- Vector dim: 1024

## Collections

| Name | Strategy |
|---|---|
| `plain_embedding` | Baseline, never modified |
| `anthropic_context` | [[contextual-retrieval]] upgrades |
| `centroid_pulling` | [[iterative-centroid-pulling]] upgrades |
| `combined_context_centroid` | Both strategies |

## Key Operations

- **Search:** `near_vector` cosine similarity, top-10 candidates per query.
- **Insert/Update:** custom vectors (pre-computed by [[qwen3-embedding]] via [[lm-studio]]).
- **Reset:** `delete_collection()` + `create_collection()` — used at start of ingestion.

## Deprecation Notes

Weaviate v4 client deprecated `vectorizer_config` and `vector_index_config` args — use `vector_config` instead. Current code still uses deprecated args (warnings suppressed at runtime); migration deferred.

## References

- [[adr-001]]
- [[four-collection-architecture]]
