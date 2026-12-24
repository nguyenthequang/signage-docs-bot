"""Unit tests for token and static chunk count estimation."""

import pytest

from src.chunking import count_tokens, estimate_chunks


def test_estimate_chunks_empty_and_short() -> None:
    assert estimate_chunks("") == (0, 0)

    tokens, chunks = estimate_chunks("Hello OptiSigns support!", max_chunk_size_tokens=800, chunk_overlap_tokens=150)
    assert tokens > 0
    assert chunks == 1


def test_estimate_chunks_multi_chunk_sliding_window() -> None:
    text = ("OptiSigns digital signage screen setup guide. " * 250).strip()
    total_tokens = count_tokens(text)
    assert total_tokens > 800

    tokens, chunks = estimate_chunks(text, max_chunk_size_tokens=800, chunk_overlap_tokens=150)
    assert tokens == total_tokens
    assert chunks >= 2


def test_estimate_chunks_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        estimate_chunks("sample", max_chunk_size_tokens=200, chunk_overlap_tokens=200)
