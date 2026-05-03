# weaviate_code

Python utilities for working with Weaviate vector store using `qwen3-embedding:0.6b` via Ollama.

## Files

| File | Purpose |
|---|---|
| `tokenizer.py` | Token counting & 32K limit validation |
| `embedding.py` | Generate embeddings via Ollama |
| `chunking.py` | Token-level & character-level chunking |
| `weaviate_client.py` | Weaviate insert / update / delete / search |
| `example.py` | Full end-to-end demo |

## Prerequisites

```bash
# 1. Start Weaviate
docker compose up -d

# 2. Pull the embedding model
ollama pull qwen3-embedding:0.6b

# 3. Install dependencies  
pip install weaviate-client tiktoken httpx
```

## Quick Start

```python
from weaviate_code import (
    count_tokens, validate_token_limit, TokenLimitExceededError,
    EmbeddingClient,
    TokenChunker, CharChunker,
    WeaviateVectorStore,
)
```

---

## 1. Tokenizer

```python
from weaviate_code.tokenizer import count_tokens, validate_token_limit, TokenLimitExceededError

text = "Hello, world!"
print(count_tokens(text))  # → 4

# Raises TokenLimitExceededError if text > 32,768 tokens
validate_token_limit(text)
```

> **Note**: Uses `tiktoken` `cl100k_base` BPE — a close approximation of Qwen3's tokenizer.  
> Token counts are slightly conservative (safe to use for limit enforcement).

**Max tokens**: `32,768` (qwen3-embedding:0.6b context window)

---

## 2. Embedding

```python
from weaviate_code.embedding import EmbeddingClient

client = EmbeddingClient(
    base_url="http://localhost:11434",   # Ollama default
    model="qwen3-embedding:0.6b",
)

vector = client.embed("Semantic search is cool")   # → list[float], dim=1024
vectors = client.embed_batch(["text one", "text two"])
```

Token limit is checked **before** the Ollama API call — oversized texts raise `TokenLimitExceededError` immediately.

---

## 3. Chunking

### Token-level (recommended for embeddings)

```python
from weaviate_code.chunking import TokenChunker

chunker = TokenChunker(chunk_size=512, overlap=64)
chunks = chunker.chunk("A very long document ...")   # → list[str]

# With position metadata
meta = chunker.chunk_with_metadata("A very long document ...")
# meta[0].index, meta[0].start (token pos), meta[0].end, meta[0].text
```

### Character-level

```python
from weaviate_code.chunking import CharChunker

chunker = CharChunker(chunk_size=2000, overlap=200)
chunks = chunker.chunk("A very long document ...")   # → list[str]
```

### Convenience wrapper

```python
from weaviate_code.chunking import auto_chunk_for_embedding

chunks = auto_chunk_for_embedding(long_text, max_tokens_per_chunk=512, overlap_tokens=64)
```

---

## 4. Weaviate CRUD

```python
from weaviate_code.embedding import EmbeddingClient
from weaviate_code.weaviate_client import WeaviateVectorStore

emb = EmbeddingClient()

with WeaviateVectorStore(collection_name="MyDocs", embedding_client=emb) as store:
    # Create collection (idempotent)
    store.create_collection(vector_dim=1024)

    # Insert — supply vector manually
    uid = store.insert(
        text="Weaviate is a vector database",
        vector=[0.1, 0.2, ...],
        metadata={"source": "docs", "chunk_index": 0},
    )

    # Insert — auto-embed
    uid = store.insert_with_embedding(
        text="Weaviate is a vector database",
        metadata={"source": "docs", "chunk_index": 0},
    )

    # Search
    results = store.search_with_embedding("vector database", limit=5)
    # → [{"text": ..., "source": ..., "_id": ..., "_distance": ...}, ...]

    # Update (re-embed new text)
    store.update_with_embedding(uid, text="Updated text", metadata={"source": "docs_v2"})

    # Delete
    store.delete(uid)
```

---

## Run the Example

```bash
cd /home/math/code/agent_essential_mcp
python3 weaviate_code/example.py
```

The example:
1. Validates token counts
2. Chunks a sample document (token + char level)
3. Embeds and inserts all chunks into Weaviate
4. Runs a similarity search
5. Updates and deletes the records
