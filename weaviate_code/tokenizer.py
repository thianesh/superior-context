"""
tokenizer.py — Token counting and validation for qwen3-embedding:0.6b

The qwen3-embedding:0.6b model has a maximum context of 32,768 tokens.
Since tiktoken does not ship the Qwen3 vocabulary, we use `cl100k_base`
(GPT-4 / text-embedding-ada-002 BPE) as a conservative approximation.
Qwen3's tokenizer is based on tiktoken with a custom vocab, so counts
will be very close but may differ slightly.

If you need exact Qwen3 token counts, use:
    pip install transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
"""

from __future__ import annotations

import tiktoken

# qwen3-embedding:0.6b maximum context window
QWEN3_EMBEDDING_MAX_TOKENS: int = 32_768

# cl100k_base is the closest publicly available BPE to Qwen3's tokenizer
_ENCODING_NAME = "cl100k_base"
_encoder: tiktoken.Encoding | None = None


def _get_encoder() -> tiktoken.Encoding:
    """Lazy-load the tiktoken encoder (singleton)."""
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding(_ENCODING_NAME)
    return _encoder


class TokenLimitExceededError(ValueError):
    """Raised when a text exceeds the model's maximum token limit."""

    def __init__(self, token_count: int, max_tokens: int = QWEN3_EMBEDDING_MAX_TOKENS) -> None:
        self.token_count = token_count
        self.max_tokens = max_tokens
        super().__init__(
            f"Text has {token_count:,} tokens but the model limit is "
            f"{max_tokens:,} tokens. "
            f"Please chunk your text before embedding (see chunking.py)."
        )


def count_tokens(text: str) -> int:
    """Count the approximate number of tokens in *text* using cl100k_base BPE.

    Args:
        text: The input string to tokenize.

    Returns:
        Integer token count.
    """
    encoder = _get_encoder()
    return len(encoder.encode(text))


def validate_token_limit(
    text: str,
    max_tokens: int = QWEN3_EMBEDDING_MAX_TOKENS,
) -> int:
    """Validate that *text* is within the allowed token budget.

    Args:
        text: The input string to check.
        max_tokens: Maximum allowed tokens (default: 32,768 for qwen3-embedding:0.6b).

    Returns:
        The actual token count if within limits.

    Raises:
        TokenLimitExceededError: If the token count exceeds *max_tokens*.
    """
    count = count_tokens(text)
    if count > max_tokens:
        raise TokenLimitExceededError(token_count=count, max_tokens=max_tokens)
    return count


def split_tokens(text: str, chunk_size: int, overlap: int) -> list[list[int]]:
    """Split encoded tokens into overlapping windows.

    This is a lower-level utility used by TokenChunker in chunking.py.

    Args:
        text: Input text to tokenize and split.
        chunk_size: Number of tokens per chunk.
        overlap: Number of tokens to overlap between consecutive chunks.

    Returns:
        List of token-ID lists; each inner list is one chunk.

    Raises:
        ValueError: If overlap >= chunk_size.
    """
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
        )
    encoder = _get_encoder()
    tokens = encoder.encode(text)

    chunks: list[list[int]] = []
    step = chunk_size - overlap
    for start in range(0, len(tokens), step):
        chunk = tokens[start: start + chunk_size]
        if chunk:
            chunks.append(chunk)
    return chunks


def decode_tokens(token_ids: list[int]) -> str:
    """Decode a list of token IDs back to a string.

    Args:
        token_ids: Token IDs produced by tiktoken.

    Returns:
        Decoded text string.
    """
    encoder = _get_encoder()
    return encoder.decode(token_ids)
