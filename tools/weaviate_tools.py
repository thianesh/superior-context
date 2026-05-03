import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal

# Ensure weaviate_code is in the python path
project_root = str(Path(__file__).parent.parent)
weaviate_dir = str(Path(__file__).parent.parent / "weaviate_code")
if weaviate_dir not in sys.path:
    sys.path.insert(0, weaviate_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from weaviate_client import WeaviateVectorStore
from chunking import TokenChunker, CharChunker
from embedding import EmbeddingClient

# ---------------------------------------------------------------------------
# Collection management
# ---------------------------------------------------------------------------

def list_weaviate_collections() -> List[str]:
    """List all available collections in Weaviate."""
    return WeaviateVectorStore.list_collection_names()

def create_weaviate_collection(collection_name: str, vector_dim: int = 1024) -> str:
    """Create a new collection in Weaviate if it does not already exist."""
    with WeaviateVectorStore(collection_name) as store:
        store.create_collection(vector_dim=vector_dim)
    return f"Collection '{collection_name}' created or already exists."

def delete_weaviate_collection(collection_name: str) -> str:
    """Delete a collection and all its objects from Weaviate."""
    with WeaviateVectorStore(collection_name) as store:
        store.delete_collection()
    return f"Collection '{collection_name}' deleted."

# ---------------------------------------------------------------------------
# Data ingestion — with automatic chunking & embedding
# ---------------------------------------------------------------------------

def add_weaviate_data(
    collection_name: str,
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    # --- chunking options ---
    chunking_method: Literal["token", "char"] = "token",
    chunk_size: int = 512,
    overlap: int = 64,
    # --- optional pre-computed vector (single chunk / already-split text) ---
    vector: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Chunk *text*, embed each chunk, and insert all chunks into Weaviate.

    Chunking methods:
      - ``"token"`` (default): Token-level chunking via tiktoken BPE.
        ``chunk_size`` and ``overlap`` are measured in tokens.
        Recommended for embedding pipelines (honours model token limits).
      - ``"char"``: Character-level chunking.
        ``chunk_size`` and ``overlap`` are measured in characters.
        Simpler, language-agnostic.

    If *vector* is supplied, chunking and embedding are **skipped** and the
    text is inserted as a single object with the given pre-computed vector.
    This preserves backwards-compatible behaviour for callers that already
    compute their own embeddings.

    Args:
        collection_name: Target Weaviate collection.
        text:            Raw text to ingest.
        metadata:        Optional key-value metadata attached to every chunk.
        chunking_method: ``"token"`` or ``"char"``.
        chunk_size:      Maximum tokens / characters per chunk. Default 512.
        overlap:         Overlap between consecutive chunks. Default 64.
        vector:          Pre-computed embedding vector (bypasses auto-embed).

    Returns:
        A dict with ``total_chunks``, ``inserted_ids``, and ``collection``.
    """
    # Fast path: caller supplied a pre-computed vector — skip chunking/embedding
    if vector is not None:
        with WeaviateVectorStore(collection_name) as store:
            uid = store.insert(text=text, vector=vector, metadata=metadata)
        return {
            "collection": collection_name,
            "total_chunks": 1,
            "inserted_ids": [uid],
        }

    # Select chunker
    if chunking_method == "char":
        chunker = CharChunker(chunk_size=chunk_size, overlap=overlap)
    else:
        chunker = TokenChunker(chunk_size=chunk_size, overlap=overlap)

    # Chunk the input text
    chunks: List[str] = chunker.chunk(text)
    if not chunks:
        # Empty / whitespace-only input — nothing to insert
        return {
            "collection": collection_name,
            "total_chunks": 0,
            "inserted_ids": [],
        }

    # Embed all chunks
    embedder = EmbeddingClient()
    inserted_ids: List[str] = []

    with WeaviateVectorStore(collection_name) as store:
        for idx, chunk_text in enumerate(chunks):
            chunk_vector = embedder.embed(chunk_text)
            chunk_meta = dict(metadata) if metadata else {}
            chunk_meta["chunk_index"] = idx
            chunk_meta["total_chunks"] = len(chunks)
            chunk_meta["chunking_method"] = chunking_method
            uid = store.insert(text=chunk_text, vector=chunk_vector, metadata=chunk_meta)
            inserted_ids.append(uid)

    return {
        "collection": collection_name,
        "total_chunks": len(chunks),
        "inserted_ids": inserted_ids,
    }

# ---------------------------------------------------------------------------
# Data management
# ---------------------------------------------------------------------------

def delete_weaviate_data(collection_name: str, object_id: str) -> str:
    """Delete an object by its UUID from a Weaviate collection."""
    with WeaviateVectorStore(collection_name) as store:
        store.delete(object_id=object_id)
    return f"Object '{object_id}' deleted from '{collection_name}'."

def update_weaviate_data(collection_name: str, object_id: str, text: Optional[str] = None, vector: Optional[List[float]] = None, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Update an existing object's properties and/or vector in Weaviate."""
    with WeaviateVectorStore(collection_name) as store:
        store.update(object_id=object_id, text=text, vector=vector, metadata=metadata)
    return f"Object '{object_id}' updated in '{collection_name}'."

# ---------------------------------------------------------------------------
# Search & listing
# ---------------------------------------------------------------------------

def search_weaviate_data(
    collection_name: str,
    query_text: str,
    limit: int = 10,
    offset: int = 0,
    return_properties: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Embed *query_text* and perform a vector similarity search in Weaviate.

    The query is automatically embedded using ``EmbeddingClient`` before the
    search, so no pre-computed vector is required.
    """
    query_vector = EmbeddingClient().embed(query_text)
    with WeaviateVectorStore(collection_name) as store:
        results = store.search(
            query_vector=query_vector,
            limit=limit,
            offset=offset,
            return_properties=return_properties,
        )
    return results

def search_weaviate_keyword(collection_name: str, query_text: str, limit: int = 10, offset: int = 0, return_properties: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Perform a keyword (BM25) search in a Weaviate collection."""
    with WeaviateVectorStore(collection_name) as store:
        return store.search_keyword(query_text=query_text, limit=limit, offset=offset, return_properties=return_properties)

def search_weaviate_hybrid(
    collection_name: str,
    query_text: str,
    alpha: float = 0.5,
    limit: int = 10,
    offset: int = 0,
    return_properties: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Embed *query_text* and perform a hybrid (keyword + vector) search in Weaviate.

    The query vector is derived automatically from *query_text* via
    ``EmbeddingClient``, so the caller only needs to supply plain text.
    """
    query_vector = EmbeddingClient().embed(query_text)
    with WeaviateVectorStore(collection_name) as store:
        return store.search_hybrid(
            query_text=query_text,
            query_vector=query_vector,
            alpha=alpha,
            limit=limit,
            offset=offset,
            return_properties=return_properties,
        )

def list_weaviate_data(collection_name: str, limit: int = 50, offset: int = 0, return_properties: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """List items in a Weaviate collection with pagination (limit and offset)."""
    with WeaviateVectorStore(collection_name) as store:
        return store.list_objects(limit=limit, offset=offset, return_properties=return_properties)

def get_weaviate_object_count(collection_name: str) -> int:
    """Return the total number of objects in a Weaviate collection."""
    with WeaviateVectorStore(collection_name) as store:
        return store.count_objects()
