"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mock_settings() -> MagicMock:
    s = MagicMock()
    s.chunk_size_tokens = 600
    s.chunk_overlap_tokens = 100
    s.chroma_persist_directory = str(Path(__file__).parent / "fixtures" / "chroma_test")
    s.chroma_collection_name = "test_collection"
    s.embedding_model = "BAAI/bge-large-en-v1.5"
    s.top_k_vector = 20
    s.top_k_rerank = 5
    s.reranker_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    s.hybrid_vector_weight = 0.5
    s.prompts = {
        "system_prompt": "Answer only from context.",
        "user_prompt_template": "Context:\n{context}\n\nQuestion: {question}",
        "insufficient_info_phrase": "The documents do not contain sufficient information to answer this question.",
    }
    return s
