---
type: entity
title: "LM Studio"
tags: [embedding, pipeline]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# LM Studio

Local model serving platform used to run [[qwen3-embedding]] 0.6B. Exposes an OpenAI-compatible HTTP API. Selected over Ollama for this project (configured via `EMBEDDING_PROVIDER=lmstudio` env var).

## API Details

```
Base URL:  http://127.0.0.1:1234
Endpoint:  POST /v1/embeddings
Model ID:  text-embedding-qwen3-embedding-0.6b
```

Request payload:
```json
{"model": "text-embedding-qwen3-embedding-0.6b", "input": "<text>"}
```

Response:
```json
{"data": [{"embedding": [...], "index": 0}], "object": "list"}
```

## Env Var Configuration

```
EMBEDDING_PROVIDER=lmstudio   # "lmstudio" | "ollama"
LMSTUDIO_URL=http://127.0.0.1:1234
LMSTUDIO_MODEL=text-embedding-qwen3-embedding-0.6b
INGEST_CONCURRENCY=4
```

The `create_embedding_client()` factory in `weaviate_code/embedding.py` reads these and returns the appropriate client.

## vs Ollama

Ollama uses a different API format (`POST /api/embeddings`, `prompt` field, `embedding` key in response). The `EmbeddingClient` class in `embedding.py` supports both providers via a `provider` parameter. LM Studio was chosen because it was already running with the target model loaded.

## References

- [[adr-001]]
- [[qwen3-embedding]]
