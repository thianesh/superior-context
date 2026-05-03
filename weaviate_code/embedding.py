"""
embedding.py — Generate text embeddings via Ollama or LM Studio.

Provider is selected via EMBEDDING_PROVIDER env var ("lmstudio" | "ollama").
Use create_embedding_client() to get the right client from environment.

LM Studio uses OpenAI-compatible /v1/embeddings (input field, data[].embedding response).
Ollama uses /api/embeddings (prompt field, embedding response).
"""

from __future__ import annotations

import os

import httpx

try:
    from .tokenizer import QWEN3_EMBEDDING_MAX_TOKENS, validate_token_limit
except ImportError:
    from tokenizer import QWEN3_EMBEDDING_MAX_TOKENS, validate_token_limit

_DEFAULT_OLLAMA_URL = "http://localhost:11434"
_DEFAULT_OLLAMA_MODEL = "qwen3-embedding:0.6b"
_DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234"
_DEFAULT_LMSTUDIO_MODEL = "text-embedding-qwen3-embedding-0.6b"


class EmbeddingError(RuntimeError):
    """Raised when the embedding API returns an unexpected response."""


class EmbeddingClient:
    """Client for generating text embeddings via Ollama or LM Studio.

    Args:
        provider: "ollama" or "lmstudio". Defaults to "ollama".
        base_url: Base URL of the server.
        model: Model name.
        max_tokens: Token limit for pre-call validation.
        timeout: HTTP request timeout in seconds.
    """

    def __init__(
        self,
        provider: str = "ollama",
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int = QWEN3_EMBEDDING_MAX_TOKENS,
        timeout: float = 60.0,
    ) -> None:
        self.provider = provider.lower()
        self.max_tokens = max_tokens
        self.timeout = timeout

        if self.provider == "lmstudio":
            self.base_url = (base_url or _DEFAULT_LMSTUDIO_URL).rstrip("/")
            self.model = model or _DEFAULT_LMSTUDIO_MODEL
            self._endpoint = f"{self.base_url}/v1/embeddings"
        else:
            self.base_url = (base_url or _DEFAULT_OLLAMA_URL).rstrip("/")
            self.model = model or _DEFAULT_OLLAMA_MODEL
            self._endpoint = f"{self.base_url}/api/embeddings"

    def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text string."""
        validate_token_limit(text, self.max_tokens)

        if self.provider == "lmstudio":
            return self._embed_lmstudio(text)
        return self._embed_ollama(text)

    def _embed_lmstudio(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._endpoint, json=payload)

        if response.status_code != 200:
            raise EmbeddingError(
                f"LM Studio returned HTTP {response.status_code}: {response.text}"
            )

        data = response.json()
        try:
            return data["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise EmbeddingError(
                f"Unexpected LM Studio response format. Got: {data}"
            ) from exc

    def _embed_ollama(self, text: str) -> list[float]:
        payload = {
            "model": self.model,
            "prompt": text,
            "options": {"num_ctx": QWEN3_EMBEDDING_MAX_TOKENS},
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._endpoint, json=payload)

        if response.status_code != 200:
            raise EmbeddingError(
                f"Ollama returned HTTP {response.status_code}: {response.text}"
            )

        data = response.json()
        embedding = data.get("embedding")
        if not embedding or not isinstance(embedding, list):
            raise EmbeddingError(
                f"Unexpected Ollama response format — missing 'embedding' key. Got: {data}"
            )
        return embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts, one at a time."""
        return [self.embed(text) for text in texts]

    def embedding_dimension(self) -> int:
        """Return embedding dimension via a probe call."""
        return len(self.embed("probe"))


def create_embedding_client() -> EmbeddingClient:
    """Build EmbeddingClient from environment variables.

    Reads EMBEDDING_PROVIDER ("lmstudio" | "ollama"), plus provider-specific
    URL and model overrides.
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()

    if provider == "lmstudio":
        return EmbeddingClient(
            provider="lmstudio",
            base_url=os.getenv("LMSTUDIO_URL", _DEFAULT_LMSTUDIO_URL),
            model=os.getenv("LMSTUDIO_MODEL", _DEFAULT_LMSTUDIO_MODEL),
        )
    return EmbeddingClient(
        provider="ollama",
        base_url=os.getenv("OLLAMA_URL", _DEFAULT_OLLAMA_URL),
        model=os.getenv("OLLAMA_MODEL", _DEFAULT_OLLAMA_MODEL),
    )
