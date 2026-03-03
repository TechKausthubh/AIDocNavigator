"""Token counting and text splitting utilities."""

from __future__ import annotations

import logging
from typing import List

import tiktoken

logger = logging.getLogger(__name__)

# Use cl100k_base (GPT-4/embedding tokenizer) for consistent token counts
_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return token count for text using cl100k_base."""
    return len(_ENCODING.encode(text))


def split_text_by_tokens(
    text: str,
    chunk_size: int,
    overlap: int,
) -> List[str]:
    """
    Split text into chunks of roughly chunk_size tokens with overlap.
    Uses character-based heuristic when token count is small to avoid encoding overhead.
    """
    if not text or not text.strip():
        return []
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive, overlap non-negative and < chunk_size")

    tokens = _ENCODING.encode(text)
    if len(tokens) <= chunk_size:
        return [text] if tokens else []

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(_ENCODING.decode(chunk_tokens))
        if end >= len(tokens):
            break
        start += step

    return chunks
