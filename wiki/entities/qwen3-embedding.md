---
type: entity
title: "Qwen3-Embedding-0.6B"
tags: [embedding, retrieval]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Qwen3-Embedding-0.6B

The embedding model used in this system. A 0.6B parameter model from Alibaba's Qwen3 family, optimized for dense retrieval tasks.

## Specs (as used in this project)

| Property | Value |
|---|---|
| Model ID | `text-embedding-qwen3-embedding-0.6b` |
| Output dimension | 1024 |
| Max context | 32,768 tokens (model supports), 4,096 (LM Studio server config) |
| Token approximation | `cl100k_base` BPE (GPT-4 tokenizer, close but not exact) |
| Max corpus doc length | 2,252 tokens (fits in 4,096 with headroom) |
| Corpus median length | 326 tokens |

## Deployment

Served locally via [[lm-studio]] at `http://127.0.0.1:1234/v1/embeddings`. OpenAI-compatible API:

```json
POST /v1/embeddings
{"model": "text-embedding-qwen3-embedding-0.6b", "input": "text to embed"}
```

Response: `{"data": [{"embedding": [...1024 floats...], "index": 0}]}`

## Performance Notes

Powerful for dense retrieval but subject to [[query-passage-asymmetry]] in medical domain — technical corpus vs colloquial queries. This is the core motivation for [[iterative-centroid-pulling]] and [[contextual-retrieval]].

## References

- [[adr-001]]
- [[lm-studio]]
