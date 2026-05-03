"""
example.py — End-to-end demonstration of the weaviate_code module

This script shows a complete pipeline:
  1. Chunking a long document (both token-level and character-level)
  2. Generating embeddings with qwen3-embedding:0.6b via Ollama
  3. Inserting chunks into Weaviate
  4. Performing a vector similarity search
  5. Updating an object
  6. Deleting objects

Prerequisites:
  - Docker services running:     docker compose up -d
  - Ollama running with model:   ollama pull qwen3-embedding:0.6b
  - Dependencies installed:      pip install weaviate-client tiktoken httpx
"""

from __future__ import annotations

import pprint
import sys

from weaviate_code.tokenizer import count_tokens, validate_token_limit, TokenLimitExceededError
from weaviate_code.embedding import EmbeddingClient
from weaviate_code.chunking import TokenChunker, CharChunker, auto_chunk_for_embedding
from weaviate_code.weaviate_client import WeaviateVectorStore


# ---------------------------------------------------------------------------
# Sample document
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENT = """\
Weaviate is a cloud-native, open-source vector database that allows you to store
data objects together with their vector embeddings. It is widely used for semantic
search, recommendation engines, and RAG (Retrieval-Augmented Generation) systems.

Qwen3-Embedding is Alibaba's latest series of text embedding models. The 0.6B variant
provides an excellent balance of speed and quality, with a 32,768-token context window
and embedding dimensions up to 1024. It supports over 100 languages and excels at
tasks like semantic similarity, document retrieval, and clustering.

Ollama makes it trivial to run large language models and embedding models locally.
By pulling a model once, you can send HTTP requests to localhost:11434 to generate
embeddings without any cloud API keys or rate limits.
"""

COLLECTION_NAME = "DemoDocuments"


# ---------------------------------------------------------------------------
# Demo helpers
# ---------------------------------------------------------------------------


def demo_tokenizer() -> None:
    print("\n── Tokenizer Demo ───────────────────────────────────────────")
    count = count_tokens(SAMPLE_DOCUMENT)
    print(f"  Document token count (cl100k_base approx): {count}")

    try:
        validate_token_limit(SAMPLE_DOCUMENT, max_tokens=32_768)
        print("  ✅  Document is within the 32,768 token limit.")
    except TokenLimitExceededError as e:
        print(f"  ❌  {e}")
        sys.exit(1)

    # Demonstrate what happens with an oversized text
    huge_text = SAMPLE_DOCUMENT * 1000  # ~600k tokens
    too_many = count_tokens(huge_text)
    try:
        validate_token_limit(huge_text)
    except TokenLimitExceededError as e:
        print(
            f"  🛑  Oversized text ({too_many:,} tokens) correctly rejected: {e}")


def demo_chunking() -> None:
    print("\n── Chunking Demo ────────────────────────────────────────────")

    # Token-level chunking
    token_chunker = TokenChunker(chunk_size=100, overlap=20)
    token_chunks = token_chunker.chunk(SAMPLE_DOCUMENT)
    print(
        f"  TokenChunker(chunk_size=100, overlap=20) → {len(token_chunks)} chunks")
    for i, c in enumerate(token_chunks):
        print(
            f"    chunk[{i}]: {count_tokens(c)} tokens | {len(c)} chars | '{c[:60].strip()}...'")

    print()

    # Character-level chunking
    char_chunker = CharChunker(chunk_size=300, overlap=50)
    char_chunks = char_chunker.chunk(SAMPLE_DOCUMENT)
    print(
        f"  CharChunker(chunk_size=300, overlap=50) → {len(char_chunks)} chunks")
    for i, c in enumerate(char_chunks):
        print(f"    chunk[{i}]: {len(c)} chars | '{c[:60].strip()}...'")

    print()

    # Metadata-rich chunking
    meta_chunks = token_chunker.chunk_with_metadata(SAMPLE_DOCUMENT)
    print(f"  chunk_with_metadata → {len(meta_chunks)} Chunk objects")
    for ch in meta_chunks:
        print(f"    index={ch.index}, tokens=[{ch.start}:{ch.end}]")


def demo_weaviate(embedding_client: EmbeddingClient) -> None:
    print("\n── Weaviate CRUD Demo ───────────────────────────────────────")

    # Auto-chunk the document so each piece fits the embedding model
    chunks = auto_chunk_for_embedding(
        SAMPLE_DOCUMENT, max_tokens_per_chunk=200, overlap_tokens=30)
    print(f"  Document split into {len(chunks)} chunks for embedding.")

    with WeaviateVectorStore(
        collection_name=COLLECTION_NAME,
        embedding_client=embedding_client,
    ) as store:
        # 1. Ensure collection exists
        store.create_collection(vector_dim=1024)
        print(f"  ✅  Collection '{COLLECTION_NAME}' ready.")

        # 2. Insert chunks
        inserted_ids: list[str] = []
        for i, chunk_text in enumerate(chunks):
            uid = store.insert_with_embedding(
                text=chunk_text,
                metadata={"source": "example.py", "chunk_index": i},
            )
            inserted_ids.append(uid)
            print(f"  ➕  Inserted chunk[{i}]: {uid}")

        # 3. Search
        query = "What is Weaviate used for?"
        print(f"\n  🔍  Searching for: '{query}'")
        results = store.search_with_embedding(query_text=query, limit=2)
        for r in results:
            print(
                f"    distance={r['_distance']:.4f} | '{r['text'][:80].strip()}...'")

        # 4. Update the first object
        first_id = inserted_ids[0]
        updated_text = "Weaviate is a powerful vector database for AI-native applications."
        store.update_with_embedding(
            object_id=first_id,
            text=updated_text,
            metadata={"source": "example.py (updated)", "chunk_index": 0},
        )
        print(f"\n  ✏️   Updated object {first_id}")

        # Search again to verify update
        results_after = store.search_with_embedding(
            query_text="vector database for AI applications", limit=1
        )
        if results_after:
            print(
                f"  🔍  After update — top result: '{results_after[0]['text'][:80]}'")

        # 5. Delete all inserted objects
        for uid in inserted_ids:
            store.delete(uid)
        print(
            f"\n  🗑️   Deleted {len(inserted_ids)} objects from '{COLLECTION_NAME}'.")

        # 6. Clean up collection (optional — comment out to keep data)
        store.delete_collection()
        print(f"  🗑️   Deleted collection '{COLLECTION_NAME}'.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 60)
    print(" weaviate_code — End-to-End Demo")
    print(" Model: qwen3-embedding:0.6b | Weaviate: localhost:8080")
    print("=" * 60)

    demo_tokenizer()
    demo_chunking()

    # Embedding client (needs Ollama running)
    print("\n── Embedding Demo ───────────────────────────────────────────")
    emb_client = EmbeddingClient()
    print("  Generating a test embedding (requires Ollama to be running)...")
    try:
        vector = emb_client.embed("Hello, Weaviate!")
        print(f"  ✅  Embedding dimension: {len(vector)}")
    except Exception as e:
        print(f"  ❌  Ollama not available: {e}")
        print("  Skipping Weaviate demo (requires both Ollama and Weaviate).")
        return

    # Weaviate CRUD demo (needs both Ollama and Weaviate running)
    try:
        demo_weaviate(emb_client)
    except Exception as e:
        print(f"\n  ❌  Weaviate error: {e}")
        print("  Make sure Weaviate is running: docker compose up -d")

    print("\n✅  Demo complete.")


if __name__ == "__main__":
    main()
