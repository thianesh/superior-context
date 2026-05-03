"""
chunking.py — Text chunking utilities with configurable overlap

Two strategies are provided:

  TokenChunker — splits text at the **token** level using tiktoken BPE.
                 Preserves token boundaries; recommended for embedding pipelines.

  CharChunker  — splits text at the **character** level.
                 Simple, fast, language-agnostic; useful when token accuracy
                 is not critical or for non-English text.

Both chunkers guarantee:
  - Each chunk has at most ``chunk_size`` units (tokens or characters).
  - Consecutive chunks overlap by ``overlap`` units.
  - The final chunk may be shorter than ``chunk_size``.
  - Empty input returns an empty list.

Example (token-level):
    >>> chunker = TokenChunker(chunk_size=512, overlap=64)
    >>> chunks = chunker.chunk("A very long document...")
    >>> len(chunks)
    4

Example (character-level):
    >>> chunker = CharChunker(chunk_size=1000, overlap=100)
    >>> chunks = chunker.chunk("A very long document...")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from tokenizer import split_tokens, decode_tokens, count_tokens


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single text chunk with optional metadata."""

    text: str
    index: int  # zero-based chunk index
    start: int  # start position in original text (unit = tokens or chars)
    end: int    # end position (exclusive) in original text


class Chunker(Protocol):
    """Common interface for all chunker strategies."""

    def chunk(self, text: str) -> list[str]:
        """Split *text* into overlapping string chunks."""
        ...

    def chunk_with_metadata(self, text: str) -> list[Chunk]:
        """Split *text* and return ``Chunk`` objects with position metadata."""
        ...


# ---------------------------------------------------------------------------
# Token-level chunker
# ---------------------------------------------------------------------------


@dataclass
class TokenChunker:
    """Split text into overlapping windows of BPE tokens.

    Uses tiktoken ``cl100k_base`` encoding (conservative approximation of
    Qwen3's tokenizer — counts are very close but not exact).

    Args:
        chunk_size: Maximum tokens per chunk. Defaults to 512.
        overlap: Number of tokens shared between consecutive chunks.
                 Must be < chunk_size. Defaults to 64.
    """

    chunk_size: int = 512
    overlap: int = 64

    def __post_init__(self) -> None:
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be less than "
                f"chunk_size ({self.chunk_size})."
            )
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.overlap < 0:
            raise ValueError("overlap must be >= 0.")

    def chunk(self, text: str) -> list[str]:
        """Return a list of decoded text chunks.

        Args:
            text: Input text to split.

        Returns:
            List of strings; each string is at most ``chunk_size`` tokens.
        """
        if not text.strip():
            return []
        token_windows = split_tokens(text, self.chunk_size, self.overlap)
        return [decode_tokens(t) for t in token_windows]

    def chunk_with_metadata(self, text: str) -> list[Chunk]:
        """Return chunks with token-level positional metadata.

        Args:
            text: Input text to split.

        Returns:
            List of ``Chunk`` objects with index, start, and end (in tokens).
        """
        if not text.strip():
            return []
        token_windows = split_tokens(text, self.chunk_size, self.overlap)
        step = self.chunk_size - self.overlap
        result: list[Chunk] = []
        for i, tokens in enumerate(token_windows):
            start = i * step
            end = start + len(tokens)
            result.append(
                Chunk(
                    text=decode_tokens(tokens),
                    index=i,
                    start=start,
                    end=end,
                )
            )
        return result

    @property
    def effective_step(self) -> int:
        """Tokens advanced between consecutive chunk start positions."""
        return self.chunk_size - self.overlap


# ---------------------------------------------------------------------------
# Character-level chunker
# ---------------------------------------------------------------------------


@dataclass
class CharChunker:
    """Split text into overlapping windows of characters.

    Args:
        chunk_size: Maximum characters per chunk. Defaults to 2000.
        overlap: Number of characters shared between consecutive chunks.
                 Must be < chunk_size. Defaults to 200.
    """

    chunk_size: int = 2000
    overlap: int = 200

    def __post_init__(self) -> None:
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be less than "
                f"chunk_size ({self.chunk_size})."
            )
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.overlap < 0:
            raise ValueError("overlap must be >= 0.")

    def chunk(self, text: str) -> list[str]:
        """Return a list of character-based text chunks.

        Args:
            text: Input text to split.

        Returns:
            List of strings; each string has at most ``chunk_size`` characters.
        """
        if not text.strip():
            return []
        chunks: list[str] = []
        step = self.chunk_size - self.overlap
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_size]
            if piece:
                chunks.append(piece)
        return chunks

    def chunk_with_metadata(self, text: str) -> list[Chunk]:
        """Return chunks with character-level positional metadata.

        Args:
            text: Input text to split.

        Returns:
            List of ``Chunk`` objects with index, start, and end (in chars).
        """
        if not text.strip():
            return []
        result: list[Chunk] = []
        step = self.chunk_size - self.overlap
        i = 0
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_size]
            if not piece:
                break
            result.append(
                Chunk(
                    text=piece,
                    index=i,
                    start=start,
                    end=start + len(piece),
                )
            )
            i += 1
        return result

    @property
    def effective_step(self) -> int:
        """Characters advanced between consecutive chunk start positions."""
        return self.chunk_size - self.overlap


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------


def auto_chunk_for_embedding(
    text: str,
    max_tokens_per_chunk: int = 512,
    overlap_tokens: int = 64,
) -> list[str]:
    """Convenience function: chunk text so each piece fits an embedding model.

    Uses ``TokenChunker`` internally.

    Args:
        text: Input text.
        max_tokens_per_chunk: Maximum tokens per returned chunk.
        overlap_tokens: Token overlap between chunks.

    Returns:
        List of text strings ready for embedding.
    """
    chunker = TokenChunker(chunk_size=max_tokens_per_chunk, overlap=overlap_tokens)
    return chunker.chunk(text)
