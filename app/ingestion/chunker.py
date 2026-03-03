"""Chunking pipeline: token-based splitting with metadata."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import List

from app.utils.models import DocumentChunk
from app.utils.tokenizer import split_text_by_tokens

logger = logging.getLogger(__name__)


def chunk_pages(
    pages: list[tuple[str, int | None]],
    source_label: str,
    chunk_size_tokens: int,
    overlap_tokens: int,
) -> List[DocumentChunk]:
    """
    Chunk a list of (text, page_number) into DocumentChunks with 500-800 token size
    and 100 token overlap. Uses chunk_size_tokens and overlap_tokens from config.
    """
    chunks: List[DocumentChunk] = []
    for page_text, page_num in pages:
        if not page_text.strip():
            continue
        raw_chunks = split_text_by_tokens(page_text, chunk_size_tokens, overlap_tokens)
        for i, content in enumerate(raw_chunks):
            chunk_id = _make_chunk_id(source_label, page_num, i)
            chunks.append(
                DocumentChunk(
                    content=content,
                    source=source_label,
                    page=page_num,
                    chunk_id=chunk_id,
                    metadata={},
                )
            )
    return chunks


def _make_chunk_id(source: str, page: int | None, index: int) -> str:
    """Generate stable chunk_id for deduplication and reference."""
    raw = f"{source}|{page}|{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def ingest_file(
    path_or_url: str | Path,
    chunk_size_tokens: int,
    overlap_tokens: int,
    source_label: str | None = None,
) -> List[DocumentChunk]:
    """
    Load document from path or URL and return chunked DocumentChunks.
    source_label defaults to path name or URL.
    """
    from app.ingestion.loaders import load_document

    if source_label is None:
        source_label = str(path_or_url) if isinstance(path_or_url, str) else Path(path_or_url).name

    pages = load_document(path_or_url)
    return chunk_pages(pages, source_label, chunk_size_tokens, overlap_tokens)
