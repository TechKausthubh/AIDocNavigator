"""Unit tests for retrieval: BM25, RRF merge, reranker, hybrid."""

from __future__ import annotations

from unittest.mock import patch
import pytest

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.reranker import Reranker
from app.retrieval.hybrid import _rrf_merge
from app.utils.models import DocumentChunk


def test_bm25_search_returns_chunks() -> None:
    docs = ["first document about dogs", "second doc about cats", "third about dogs and cats"]
    metas = [{"source": "a", "chunk_id": "1", "page": 1}, {"source": "b", "chunk_id": "2", "page": 2}, {"source": "c", "chunk_id": "3", "page": 3}]
    retriever = BM25Retriever(docs, metas)
    results = retriever.search("dogs", top_k=2)
    assert len(results) <= 2
    assert all(isinstance(c, DocumentChunk) for c in results)
    assert results[0].content == "first document about dogs" or results[0].content == "third about dogs and cats"


def test_bm25_empty_docs() -> None:
    retriever = BM25Retriever([], [])
    assert retriever.search("query", top_k=5) == []


def test_rrf_merge_combines_lists() -> None:
    c1 = DocumentChunk("a", "s1", 1, "id1")
    c2 = DocumentChunk("b", "s2", 2, "id2")
    c3 = DocumentChunk("c", "s3", 3, "id3")
    vec = [c1, c3]
    bm25 = [c2, c1]
    merged = _rrf_merge(vec, bm25, vector_weight=0.5)
    assert len(merged) == 3
    ids = [x.chunk_id for x in merged]
    assert "id1" in ids and "id2" in ids and "id3" in ids


def test_reranker_reduces_to_top_k() -> None:
    chunks = [
        DocumentChunk("doc one", "s1", 1, "1"),
        DocumentChunk("doc two", "s2", 2, "2"),
        DocumentChunk("doc three", "s3", 3, "3"),
    ]
    with patch("app.retrieval.reranker.CrossEncoder") as mock_ce:
        mock_ce.return_value.predict.return_value = [0.9, 0.1, 0.5]
        reranker = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        out = reranker.rerank("query about doc", chunks, top_k=2)
    assert len(out) == 2


def test_reranker_empty_chunks() -> None:
    with patch("app.retrieval.reranker.CrossEncoder"):
        reranker = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert reranker.rerank("q", [], top_k=5) == []
