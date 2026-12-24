"""Token and chunk estimation helpers matching OpenAI static vector store chunking."""

from __future__ import annotations

import math

import tiktoken

_ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Return the exact token count for a Markdown document using o200k_base."""
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def estimate_chunks(
    text: str,
    *,
    max_chunk_size_tokens: int = 800,
    chunk_overlap_tokens: int = 150,
) -> tuple[int, int]:
    """Estimate (token_count, chunk_count) under static sliding-window chunking.

    Returns:
        Tuple of (token_count, chunk_count).
    """
    if chunk_overlap_tokens >= max_chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be less than max_chunk_size_tokens")

    tokens = count_tokens(text)
    if tokens == 0:
        return 0, 0
    if tokens <= max_chunk_size_tokens:
        return tokens, 1

    step = max_chunk_size_tokens - chunk_overlap_tokens
    chunks = 1 + math.ceil((tokens - max_chunk_size_tokens) / step)
    return tokens, chunks
