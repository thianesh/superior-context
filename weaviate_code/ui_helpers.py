"""
ui_helpers.py — Business logic for the Streamlit UI

All Weaviate operations, caching, and data-prep live here so that
app.py stays a clean layout-only file.

Run from inside the weaviate_code/ folder:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import os
from typing import Any

import streamlit as st

# ---------------------------------------------------------------------------
# Path fix: allow running directly from weaviate_code/ folder
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from tokenizer import count_tokens, validate_token_limit, TokenLimitExceededError
from embedding import EmbeddingClient
from chunking import TokenChunker, CharChunker, auto_chunk_for_embedding
from weaviate_client import WeaviateVectorStore


# ---------------------------------------------------------------------------
# Cached connections  (re-used across Streamlit reruns)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_embedding_client(ollama_url: str, model: str) -> EmbeddingClient:
    """Return a cached EmbeddingClient."""
    return EmbeddingClient(base_url=ollama_url, model=model)


@st.cache_resource(show_spinner=False)
def get_store(
    collection_name: str,
    host: str,
    http_port: int,
    grpc_port: int,
    ollama_url: str,
    model: str,
) -> WeaviateVectorStore:
    """Return a cached WeaviateVectorStore with an embedded EmbeddingClient."""
    emb = get_embedding_client(ollama_url, model)
    store = WeaviateVectorStore(
        collection_name=collection_name,
        host=host,
        http_port=http_port,
        grpc_port=grpc_port,
        embedding_client=emb,
    )
    return store


# ---------------------------------------------------------------------------
# Collection helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, ttl=30)
def fetch_collection_names(host: str, http_port: int, grpc_port: int) -> list[str]:
    """Return all collection names from Weaviate (with safe error handling)."""
    try:
        return WeaviateVectorStore.list_collection_names(
            host=host, http_port=http_port, grpc_port=grpc_port
        )
    except Exception as e:
        st.error(f"Cannot connect to Weaviate at {host}:{http_port} — {e}")
        return []


def ensure_collection(store: WeaviateVectorStore) -> None:
    """Create the collection if it doesn't exist yet."""
    store.create_collection(vector_dim=1024)


# ---------------------------------------------------------------------------
# List / Browse
# ---------------------------------------------------------------------------


def fetch_objects(
    store: WeaviateVectorStore,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Fetch a page of objects from the collection."""
    return store.list_objects(limit=limit, offset=offset)


def fetch_total_count(store: WeaviateVectorStore) -> int:
    """Return total object count in the collection."""
    return store.count_objects()


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def semantic_search(
    store: WeaviateVectorStore,
    query_text: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Embed query_text and return top-k similar objects."""
    return store.search_with_embedding(query_text=query_text, limit=limit)


# ---------------------------------------------------------------------------
# Add data
# ---------------------------------------------------------------------------


def add_single_text(
    store: WeaviateVectorStore,
    text: str,
    source: str = "",
    chunk_index: int = 0,
) -> str:
    """Validate, embed, and insert a single piece of text. Returns UUID."""
    validate_token_limit(text)  # raises TokenLimitExceededError if too long
    return store.insert_with_embedding(
        text=text,
        metadata={"source": source, "chunk_index": chunk_index},
    )


def add_chunked_text(
    store: WeaviateVectorStore,
    text: str,
    source: str = "",
    strategy: str = "token",
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[str]:
    """Chunk text, embed each chunk, and insert all. Returns list of UUIDs."""
    if strategy == "token":
        chunker = TokenChunker(chunk_size=chunk_size, overlap=overlap)
    else:
        chunker = CharChunker(chunk_size=chunk_size, overlap=overlap)

    chunks = chunker.chunk(text)
    uids: list[str] = []
    for i, chunk_text in enumerate(chunks):
        uid = store.insert_with_embedding(
            text=chunk_text,
            metadata={"source": source, "chunk_index": i},
        )
        uids.append(uid)
    return uids


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------


def update_object(
    store: WeaviateVectorStore,
    object_id: str,
    new_text: str,
    source: str = "",
) -> None:
    """Re-embed and update an existing object."""
    validate_token_limit(new_text)
    store.update_with_embedding(
        object_id=object_id,
        text=new_text,
        metadata={"source": source},
    )


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


def delete_object(store: WeaviateVectorStore, object_id: str) -> None:
    """Delete an object by UUID."""
    store.delete(object_id)


# ---------------------------------------------------------------------------
# Token info (exposed for the UI)
# ---------------------------------------------------------------------------


def token_info(text: str) -> tuple[int, bool]:
    """Return (token_count, is_within_limit)."""
    count = count_tokens(text)
    return count, count <= 32_768
