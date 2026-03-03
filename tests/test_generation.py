"""Unit tests for generation: citation extraction, enforcement, insufficient phrase."""

from __future__ import annotations

import pytest

from app.generation.generator import (
    extract_citations,
    all_citations_in_chunks,
    chunks_contain_citation,
    format_context,
    Generator,
    INSUFFICIENT_PHRASE,
)
from app.utils.models import DocumentChunk


def test_extract_citations() -> None:
    text = "According to [Report 2024, 3] and [Manual, 12] we see that."
    out = extract_citations(text)
    assert out == [("Report 2024", 3), ("Manual", 12)]


def test_extract_citations_empty() -> None:
    assert extract_citations("No citations here.") == []


def test_chunks_contain_citation() -> None:
    chunks = [
        DocumentChunk("x", "Report 2024", 3, "1"),
        DocumentChunk("y", "Other", 1, "2"),
    ]
    assert chunks_contain_citation(chunks, "Report 2024", 3) is True
    assert chunks_contain_citation(chunks, "Report 2024", 4) is False


def test_all_citations_in_chunks() -> None:
    chunks = [
        DocumentChunk("x", "A", 1, "1"),
        DocumentChunk("y", "B", 2, "2"),
    ]
    assert all_citations_in_chunks("See [A, 1] and [B, 2].", chunks) is True
    assert all_citations_in_chunks("See [A, 1] and [C, 9].", chunks) is False


def test_format_context() -> None:
    chunks = [
        DocumentChunk("content one", "S1", 1, "1"),
        DocumentChunk("content two", "S2", None, "2"),
    ]
    ctx = format_context(chunks)
    assert "content one" in ctx and "content two" in ctx
    assert "S1" in ctx and "Page: 1" in ctx
    assert "N/A" in ctx or "None" in ctx or "page" in ctx.lower()


def test_generator_empty_chunks_returns_insufficient() -> None:
    gen = Generator(
        api_key="test-key",
        insufficient_phrase=INSUFFICIENT_PHRASE,
    )
    out = gen.generate("What is X?", [])
    assert out.strip() == INSUFFICIENT_PHRASE
