import os
import sys
import numpy as np
from typing import List, Optional, Dict, Any
from pydantic import Field
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
import uuid

# Ensure weaviate tools are accessible
sys.path.insert(0, str(os.path.abspath(os.path.dirname(__file__))))
sys.path.insert(0, str(os.path.abspath(os.path.join(os.path.dirname(__file__), "weaviate_code"))))

from weaviate_code.embedding import EmbeddingClient
from weaviate_code.weaviate_client import WeaviateVectorStore
from tools.weaviate_tools import (
    list_weaviate_collections,
    create_weaviate_collection,
    delete_weaviate_collection,
    add_weaviate_data,
    update_weaviate_data,
    delete_weaviate_data,
    search_weaviate_data,
    search_weaviate_keyword,
    search_weaviate_hybrid,
    list_weaviate_data,
    get_weaviate_object_count
)
import weaviate.classes as wvc

load_dotenv()

port = int(os.environ.get("MCP_PORT", 8787))
mcp = FastMCP("Superior RAG Optimizer", host="0.0.0.0", port=port)

def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

# ---------------------------------------------------------------------------
# WEAVIATE MCP WRAPPERS
# ---------------------------------------------------------------------------

@mcp.tool()
async def weaviate_list_collections(
    dummy: Optional[str] = Field(None, description="Dummy argument, leave empty")
) -> list[str]:
    """List all available collections in Weaviate."""
    return list_weaviate_collections()

@mcp.tool()
async def weaviate_create_collection(
    collection_name: str = Field(description="Name of the collection to create"),
    vector_dim: int = Field(1024, description="Expected embedding dimension")
) -> str:
    """Create a new collection in Weaviate if it does not already exist."""
    return create_weaviate_collection(collection_name, vector_dim)

@mcp.tool()
async def weaviate_delete_collection(
    collection_name: str = Field(description="Name of the collection to delete")
) -> str:
    """Delete an entire collection and all its objects from Weaviate."""
    return delete_weaviate_collection(collection_name)

@mcp.tool()
async def weaviate_add_data(
    collection_name: str = Field(description="Name of the collection"),
    text: str = Field(description="The text content to ingest. Will be automatically chunked and embedded."),
    metadata: Optional[dict] = Field(None, description="Optional metadata key-value pairs attached to every inserted chunk"),
    chunking_method: str = Field("token", description="Chunking strategy: 'token' (BPE token-level, recommended) or 'char' (character-level)"),
    chunk_size: int = Field(512, description="Max tokens per chunk for 'token' method, or max characters for 'char' method"),
    overlap: int = Field(64, description="Number of tokens/characters overlapping between consecutive chunks"),
    vector: Optional[list[float]] = Field(None, description="Pre-computed embedding vector. If supplied, chunking and auto-embedding are skipped.")
) -> dict:
    """Chunk text, embed each chunk automatically, and insert all chunks into Weaviate."""
    return add_weaviate_data(collection_name, text, metadata=metadata, chunking_method=chunking_method, chunk_size=chunk_size, overlap=overlap, vector=vector)

@mcp.tool()
async def weaviate_update_data(
    collection_name: str = Field(description="Name of the collection"),
    object_id: str = Field(description="UUID of the object to update"),
    text: Optional[str] = Field(None, description="New text value"),
    vector: Optional[list[float]] = Field(None, description="New embedding vector"),
    metadata: Optional[dict] = Field(None, description="New metadata dictionary")
) -> str:
    """Update an existing object's properties or vector in Weaviate."""
    return update_weaviate_data(collection_name, object_id, text, vector, metadata)

@mcp.tool()
async def weaviate_delete_data(
    collection_name: str = Field(description="Name of the collection"),
    object_id: str = Field(description="UUID of the object to delete")
) -> str:
    """Delete an object by its UUID from Weaviate."""
    return delete_weaviate_data(collection_name, object_id)

@mcp.tool()
async def weaviate_search_data(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(description="Plain-text query — automatically embedded before the vector search"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Embed a plain-text query and perform a vector similarity search in Weaviate."""
    return search_weaviate_data(collection_name, query_text, limit, offset)

@mcp.tool()
async def weaviate_search_keyword(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(description="The keyword text to search for"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Perform a keyword (BM25) search in a Weaviate collection."""
    return search_weaviate_keyword(collection_name, query_text, limit, offset)

@mcp.tool()
async def weaviate_search_hybrid(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(description="Plain-text query — automatically embedded for the vector component of the hybrid search"),
    alpha: float = Field(0.5, description="Weighting between vector and keyword search (0=BM25 only, 1=vector only, 0.5=equal)"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Embed a plain-text query and perform a hybrid (keyword + vector) search in Weaviate."""
    return search_weaviate_hybrid(collection_name, query_text, alpha, limit, offset)

@mcp.tool()
async def weaviate_list_data(
    collection_name: str = Field(description="Name of the collection"),
    limit: int = Field(50, description="Maximum number of results to return per page"),
    offset: int = Field(0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """List items in a Weaviate collection with pagination."""
    return list_weaviate_data(collection_name, limit, offset)

@mcp.tool()
async def weaviate_count_objects(
    collection_name: str = Field(description="Name of the collection")
) -> int:
    """Count total objects in a Weaviate collection."""
    return get_weaviate_object_count(collection_name)


# ---------------------------------------------------------------------------
# ADR EXPERIMENT TOOLS (REWRITTEN FOR WEAVIATE)
# ---------------------------------------------------------------------------

@mcp.tool()
async def batch_contextual_enrichment(
    document_context: str,
    chunks: List[str]
) -> List[str]:
    """Prepend document context to each chunk."""
    return [f"[Context: {document_context}]: {chunk}" for chunk in chunks]

@mcp.tool()
async def evaluate_rank(
    collection_name: str,
    target_id: str,
    query_text: str
) -> int:
    """Find rank of target_id by computing similarity via Weaviate."""
    results = search_weaviate_data(collection_name, query_text, limit=100, offset=0)
    for i, res in enumerate(results):
        if res.get("_id") == target_id:
            return i + 1
    return -1

@mcp.tool()
async def run_centroid_pull(
    collection_name: str,
    chunk_id: str,
    queries: List[str],
    alpha: float = 0.001
) -> Dict:
    """
    Automate Centroid Pulling:
    1. Fetch current vector from Weaviate.
    2. Generate vectors for queries via EmbeddingClient.
    3. Calculate centroid.
    4. Calculate new shifted vector and update Weaviate.
    """
    ec = EmbeddingClient()
    with WeaviateVectorStore(collection_name) as store:
        collection = store._client.collections.get(collection_name)
        obj = collection.query.fetch_object_by_id(uuid=chunk_id, include_vector=True)
        
        if not obj:
            return {"status": "error", "message": f"Chunk {chunk_id} not found."}
            
        current_v = np.array(obj.vector["default"] if "default" in obj.vector else obj.vector)
        
    query_vs = ec.embed_batch(queries)
    centroid = np.mean(query_vs, axis=0)
    
    new_v = current_v - (current_v - centroid) * alpha
    new_v = normalize(new_v)
    
    # Update DB
    update_weaviate_data(collection_name, chunk_id, vector=new_v.tolist())
    
    return {
        "chunk_id": chunk_id,
        "status": "success",
        "new_vector_preview": new_v.tolist()[:5],
        "message": f"Shifted {chunk_id} towards centroid of {len(queries)} queries."
    }

@mcp.tool()
async def get_chunk_context(
    collection_name: str,
    chunk_id: str,
    window_before: int = 5,
    window_after: int = 5
) -> Dict:
    """
    Retrieve surrounding chunks for Contextual Retrieval using chunk_index metadata.
    """
    with WeaviateVectorStore(collection_name) as store:
        collection = store._client.collections.get(collection_name)
        obj = collection.query.fetch_object_by_id(uuid=chunk_id)
        
        if not obj or "chunk_index" not in obj.properties:
            return {"status": "error", "message": f"Chunk {chunk_id} not found or missing chunk_index."}
            
        target_idx = int(obj.properties["chunk_index"])
        source_doc = str(obj.properties.get("source", ""))
        
        # Fetch surrounding chunks
        min_idx = target_idx - window_before
        max_idx = target_idx + window_after
        
        filter_query = (
            wvc.query.Filter.by_property("source").equal(source_doc) &
            wvc.query.Filter.by_property("chunk_index").greater_or_equal(min_idx) &
            wvc.query.Filter.by_property("chunk_index").less_or_equal(max_idx)
        )
        
        response = collection.query.fetch_objects(
            filters=filter_query,
            return_properties=["text", "chunk_index"],
            limit=100
        )
        
        chunks = sorted(response.objects, key=lambda x: x.properties.get("chunk_index", 0))
        
        before = []
        after = []
        target_text = str(obj.properties.get("text", ""))
        
        for c in chunks:
            c_idx = int(c.properties.get("chunk_index", -1))
            c_text = str(c.properties.get("text", ""))
            if c_idx < target_idx:
                before.append(c_text)
            elif c_idx > target_idx:
                after.append(c_text)
                
    return {
        "target_chunk": target_text,
        "context_before": before,
        "context_after": after,
    }

@mcp.tool()
async def update_chunk_content(
    collection_name: str,
    chunk_id: str,
    new_content: str
) -> Dict:
    """Update chunk text and automatically re-embed it in Weaviate."""
    ec = EmbeddingClient()
    new_vector = ec.embed(new_content)
    update_weaviate_data(collection_name, chunk_id, text=new_content, vector=new_vector)
    
    return {
        "chunk_id": chunk_id,
        "action": "re-indexed",
        "new_content_preview": new_content[:50],
        "status": "completed"
    }

if __name__ == "__main__":
    if "--stdio" in sys.argv:
        mcp.run(transport="stdio")
    else:
        print(f"Started Superior RAG Optimizer MCP server on port {port}...")
        mcp.run(transport="sse")
