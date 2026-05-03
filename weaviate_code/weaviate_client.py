"""
weaviate_client.py — Weaviate CRUD operations for vector data

Provides a high-level ``WeaviateVectorStore`` class with:
  - Collection creation (idempotent)
  - Insert with a pre-computed vector
  - Insert with automatic embedding (via EmbeddingClient)
  - Update vector + properties
  - Delete by UUID
  - Vector similarity search

Connection details (from docker-compose.yml):
  - Host:  localhost
  - Ports: 8080 (HTTP) / 50051 (gRPC)
  - Auth:  Anonymous access enabled (no API key needed)

Requirements:
    pip install weaviate-client>=4.0.0

Example:
    >>> store = WeaviateVectorStore(collection_name="Documents")
    >>> store.create_collection(vector_dim=1024)
    >>> uid = store.insert("hello world", vector=[0.1, 0.2, ...], metadata={"source": "test"})
    >>> store.delete(uid)
    >>> store.close()
"""

from __future__ import annotations

import uuid
from typing import Any

import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.query import MetadataQuery

from embedding import EmbeddingClient

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_HOST = "localhost"
_DEFAULT_HTTP_PORT = 8080
_DEFAULT_GRPC_PORT = 50051


# ---------------------------------------------------------------------------
# WeaviateVectorStore
# ---------------------------------------------------------------------------


class WeaviateVectorStore:
    """Manage a Weaviate collection for vector storage and retrieval.

    Connects to a locally running Weaviate instance (matching the
    docker-compose.yml setup: port 8080 HTTP, 50051 gRPC, no auth).

    Args:
        collection_name: Name of the Weaviate collection (class). Will be
                         created automatically if it does not exist.
        host: Weaviate host. Defaults to "localhost".
        http_port: Weaviate HTTP port. Defaults to 8080.
        grpc_port: Weaviate gRPC port. Defaults to 50051.
        embedding_client: Optional ``EmbeddingClient`` for auto-embedding.
                          Required only for ``insert_with_embedding``.
    """

    def __init__(
        self,
        collection_name: str,
        host: str = _DEFAULT_HOST,
        http_port: int = _DEFAULT_HTTP_PORT,
        grpc_port: int = _DEFAULT_GRPC_PORT,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_client = embedding_client
        self._client = weaviate.connect_to_local(
            host=host,
            port=http_port,
            grpc_port=grpc_port,
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def create_collection(
        self,
        vector_dim: int = 1024,
        extra_properties: list[Property] | None = None,
    ) -> None:
        """Create the Weaviate collection if it does not already exist.

        The collection uses:
          - Cosine distance for similarity search
          - A fixed ``text`` property for the original string
          - A fixed ``source`` property for provenance metadata
          - Any additional *extra_properties* you specify

        Args:
            vector_dim: Expected embedding dimension. Used for documentation;
                        Weaviate v4 does not enforce dimension at the schema level.
            extra_properties: Optional extra ``Property`` objects to add.
        """
        if self._client.collections.exists(self.collection_name):
            return  # Already exists — idempotent

        properties = [
            Property(name="text", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="chunk_index", data_type=DataType.INT),
        ]
        if extra_properties:
            properties.extend(extra_properties)

        self._client.collections.create(
            name=self.collection_name,
            vectorizer_config=Configure.Vectorizer.none(),  # we supply our own vectors
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=wvc.config.VectorDistances.COSINE,
            ),
            properties=properties,
        )

    def delete_collection(self) -> None:
        """Delete the entire collection and all its objects. Use with care."""
        self._client.collections.delete(self.collection_name)

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    def insert(
        self,
        text: str,
        vector: list[float],
        metadata: dict[str, Any] | None = None,
        object_id: str | None = None,
    ) -> str:
        """Insert an object with a pre-computed vector.

        Args:
            text: The original text content (stored as the ``text`` property).
            vector: Pre-computed embedding vector (must match collection dim).
            metadata: Additional key-value metadata stored alongside the object.
                      Keys must match collection properties.
            object_id: Optional UUID string. Generated automatically if omitted.

        Returns:
            String UUID of the inserted object.
        """
        collection = self._client.collections.get(self.collection_name)
        properties: dict[str, Any] = {"text": text}
        if metadata:
            properties.update(metadata)

        uid = object_id or str(uuid.uuid4())
        collection.data.insert(
            properties=properties,
            vector=vector,
            uuid=uid,
        )
        return uid

    def insert_with_embedding(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        object_id: str | None = None,
    ) -> str:
        """Embed *text* automatically, then insert into the collection.

        Requires that an ``EmbeddingClient`` was passed at construction time.

        Args:
            text: Text to embed and store. Token limit is validated before
                  the Ollama API call.
            metadata: Additional metadata stored alongside the object.
            object_id: Optional UUID string.

        Returns:
            String UUID of the inserted object.

        Raises:
            RuntimeError: If no ``EmbeddingClient`` is attached.
            TokenLimitExceededError: If *text* exceeds the embedding model limit.
        """
        if self.embedding_client is None:
            raise RuntimeError(
                "No EmbeddingClient attached. Pass one via the "
                "`embedding_client` argument when constructing WeaviateVectorStore."
            )
        vector = self.embedding_client.embed(text)
        return self.insert(text=text, vector=vector, metadata=metadata, object_id=object_id)

    def update(
        self,
        object_id: str,
        text: str | None = None,
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update an existing object's properties and/or vector.

        Uses Weaviate's ``replace`` semantics — only supply the fields you
        want to change; omitted fields retain their current values via
        ``data.update`` (partial update).

        Args:
            object_id: UUID of the object to update.
            text: New text value (optional).
            vector: New embedding vector (optional).
            metadata: New/updated metadata key-value pairs (optional).
        """
        collection = self._client.collections.get(self.collection_name)
        properties: dict[str, Any] = {}
        if text is not None:
            properties["text"] = text
        if metadata:
            properties.update(metadata)

        update_kwargs: dict[str, Any] = {"uuid": object_id}
        if properties:
            update_kwargs["properties"] = properties
        if vector is not None:
            update_kwargs["vector"] = vector

        collection.data.update(**update_kwargs)

    def update_with_embedding(
        self,
        object_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Re-embed *text* and update both vector and properties.

        Args:
            object_id: UUID of the object to update.
            text: New text to embed and store.
            metadata: Additional metadata to update.

        Raises:
            RuntimeError: If no ``EmbeddingClient`` is attached.
        """
        if self.embedding_client is None:
            raise RuntimeError(
                "No EmbeddingClient attached. Pass one via the "
                "`embedding_client` argument when constructing WeaviateVectorStore."
            )
        vector = self.embedding_client.embed(text)
        self.update(object_id=object_id, text=text, vector=vector, metadata=metadata)

    def delete(self, object_id: str) -> None:
        """Delete an object by its UUID.

        Args:
            object_id: UUID string of the object to remove.
        """
        collection = self._client.collections.get(self.collection_name)
        collection.data.delete_by_id(uuid=object_id)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        offset: int = 0,
        return_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform a vector similarity (near-vector) search.

        Args:
            query_vector: The query embedding vector.
            limit: Maximum number of results to return.
            offset: Number of results to skip (pagination).
            return_properties: List of property names to include in results.
                               Defaults to ["text", "source", "chunk_index"].

        Returns:
            List of dicts, each containing the object's properties plus
            ``_id`` (UUID) and ``_distance`` (cosine distance).
        """
        collection = self._client.collections.get(self.collection_name)
        props = return_properties or ["text", "source", "chunk_index"]

        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=limit,
            offset=offset,
            return_metadata=MetadataQuery(distance=True),
            return_properties=props,
        )

        results = []
        for obj in response.objects:
            row = dict(obj.properties)
            row["_id"] = str(obj.uuid)
            row["_distance"] = obj.metadata.distance
            results.append(row)
        return results

    def search_keyword(
        self,
        query_text: str,
        limit: int = 10,
        offset: int = 0,
        return_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform a keyword (BM25) search.

        Args:
            query_text: The text to search for.
            limit: Maximum number of results to return.
            offset: Number of results to skip (pagination).
            return_properties: List of property names to include in results.
                               Defaults to ["text", "source", "chunk_index"].
                               
        Returns:
            List of dicts, each containing properties plus ``_id`` and ``_score``.
        """
        collection = self._client.collections.get(self.collection_name)
        props = return_properties or ["text", "source", "chunk_index"]

        response = collection.query.bm25(
            query=query_text,
            limit=limit,
            offset=offset,
            return_metadata=MetadataQuery(score=True),
            return_properties=props,
        )

        results = []
        for obj in response.objects:
            row = dict(obj.properties)
            row["_id"] = str(obj.uuid)
            row["_score"] = obj.metadata.score
            results.append(row)
        return results

    def search_hybrid(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        alpha: float = 0.5,
        limit: int = 10,
        offset: int = 0,
        return_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform a hybrid search (keyword + vector).

        Args:
            query_text: The keyword text to search for.
            query_vector: Optional query embedding vector.
            alpha: Weighting for vector search vs keyword search (0 = BM25, 1 = Vector, 0.5 = equal).
            limit: Maximum number of results to return.
            offset: Number of results to skip (pagination).
            return_properties: List of property names to include.

        Returns:
            List of dicts, each containing properties plus ``_id``, ``_score``, and ``_distance``.
        """
        collection = self._client.collections.get(self.collection_name)
        props = return_properties or ["text", "source", "chunk_index"]

        if query_vector is None:
            response = collection.query.hybrid(
                query=query_text,
                alpha=alpha,
                limit=limit,
                offset=offset,
                return_metadata=MetadataQuery(score=True, distance=True),
                return_properties=props,
            )
        else:
            response = collection.query.hybrid(
                query=query_text,
                vector=query_vector,
                alpha=alpha,
                limit=limit,
                offset=offset,
                return_metadata=MetadataQuery(score=True, distance=True),
                return_properties=props,
            )

        results = []
        for obj in response.objects:
            row = dict(obj.properties)
            row["_id"] = str(obj.uuid)
            row["_score"] = obj.metadata.score
            # Weaviate might return distance as None depending on alpha
            row["_distance"] = obj.metadata.distance
            results.append(row)
        return results

    def search_with_embedding(
        self,
        query_text: str,
        limit: int = 10,
        return_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Embed *query_text* and perform a similarity search.

        Args:
            query_text: Text to search for.
            limit: Maximum number of results.
            return_properties: Properties to return.

        Returns:
            Same format as ``search()``.
        """
        if self.embedding_client is None:
            raise RuntimeError(
                "No EmbeddingClient attached. Pass one via the "
                "`embedding_client` argument when constructing WeaviateVectorStore."
            )
        vector = self.embedding_client.embed(query_text)
        return self.search(query_vector=vector, limit=limit, return_properties=return_properties)

    # ------------------------------------------------------------------
    # List / Browse
    # ------------------------------------------------------------------

    def list_objects(
        self,
        limit: int = 50,
        offset: int = 0,
        return_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch objects from the collection with pagination.

        Args:
            limit: Max objects to return per page.
            offset: Number of objects to skip (for pagination).
            return_properties: Properties to include. Defaults to all known props.

        Returns:
            List of dicts with properties plus ``_id`` (UUID string).
        """
        try:
            collection = self._client.collections.get(self.collection_name)
            props = return_properties or ["text", "source", "chunk_index"]

            response = collection.query.fetch_objects(
                limit=limit,
                offset=offset,
                return_properties=props,
            )

            results = []
            for obj in response.objects:
                row = dict(obj.properties)
                row["_id"] = str(obj.uuid)
                results.append(row)
            return results
        except Exception:
            return []

    def count_objects(self) -> int:
        """Return the total number of objects in the collection.

        Returns:
            Integer count, or 0 if the collection is empty / doesn't exist.
        """
        try:
            collection = self._client.collections.get(self.collection_name)
            result = collection.aggregate.over_all(total_count=True)
            return result.total_count or 0
        except Exception:
            return 0

    @staticmethod
    def list_collection_names(
        host: str = _DEFAULT_HOST,
        http_port: int = _DEFAULT_HTTP_PORT,
        grpc_port: int = _DEFAULT_GRPC_PORT,
    ) -> list[str]:
        """Return the names of all collections in Weaviate.

        Args:
            host: Weaviate host.
            http_port: HTTP port.
            grpc_port: gRPC port.

        Returns:
            Sorted list of collection name strings.
        """
        client = weaviate.connect_to_local(host=host, port=http_port, grpc_port=grpc_port)
        try:
            return sorted(client.collections.list_all().keys())
        finally:
            client.close()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the Weaviate client connection."""
        self._client.close()

    def __enter__(self) -> "WeaviateVectorStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
