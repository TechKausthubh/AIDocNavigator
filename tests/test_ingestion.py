"""Unit tests for ingestion: chunking, tokenizer, loaders."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from app.utils.tokenizer import count_tokens, split_text_by_tokens
from app.utils.models import DocumentChunk
from app.ingestion.chunker import chunk_pages, _make_chunk_id


def test_count_tokens() -> None:
    n = count_tokens("hello world")
    assert n >= 2


def test_split_text_by_tokens() -> None:
    text = " ".join(["word"] * 200)
    chunks = split_text_by_tokens(text, chunk_size_tokens=50, overlap_tokens=10)
    assert len(chunks) >= 1
    assert all(isinstance(c, str) for c in chunks)


def test_split_text_empty() -> None:
    assert split_text_by_tokens("", 100, 10) == []
    assert split_text_by_tokens("   ", 100, 10) == []


def test_make_chunk_id() -> None:
    a = _make_chunk_id("src", 1, 0)
    b = _make_chunk_id("src", 1, 0)
    assert a == b
    assert _make_chunk_id("src", 2, 0) != a


def test_chunk_pages() -> None:
    pages = [("First page content here.", 1), ("Second page.", 2)]
    chunks = chunk_pages(pages, "test.pdf", chunk_size_tokens=50, overlap_tokens=5)
    assert len(chunks) >= 2
    for c in chunks:
        assert isinstance(c, DocumentChunk)
        assert c.source == "test.pdf"
        assert c.page in (1, 2)
        assert c.chunk_id
