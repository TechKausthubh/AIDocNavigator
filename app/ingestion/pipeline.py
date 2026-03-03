"""Orchestrates loading, chunking, embedding, and storing documents."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Protocol

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)


class EmbeddingStore(Protocol):
    """Protocol for embedding and persisting chunks."""

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Embed and store chunks."""
        ...


def run_ingestion(
    paths_or_urls: list[str | Path],
    chunk_size_tokens: int,
    overlap_tokens: int,
    store: EmbeddingStore,
) -> int:
    """
    Load, chunk, and store all given paths/URLs. Returns total chunks stored.
    """
    from app.ingestion.chunker import ingest_file

    total = 0
    for item in paths_or_urls:
        try:
            chunks = ingest_file(item, chunk_size_tokens, overlap_tokens)
            if chunks:
                store.add_chunks(chunks)
                total += len(chunks)
                logger.info("Ingested %s: %d chunks", item, len(chunks))
            else:
                logger.warning("No chunks produced for %s", item)
        except Exception as e:
            logger.exception("Ingestion failed for %s: %s", item, e)
            raise
    return total
