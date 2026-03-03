"""Cross-encoder reranker (SentenceTransformers)."""

from __future__ import annotations

import logging
from typing import List

from sentence_transformers import CrossEncoder

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)


class Reranker:
    """Rerank chunks using cross-encoder/ms-marco-MiniLM-L-6-v2."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: List[DocumentChunk],
        top_k: int = 5,
    ) -> List[DocumentChunk]:
        """Score (query, chunk) pairs and return top_k chunks."""
        if not chunks or top_k <= 0:
            return []
        if len(chunks) <= top_k:
            return chunks
        pairs = [(query, c.content) for c in chunks]
        scores = self._model.predict(pairs)
        indexed = list(zip(scores, chunks))
        indexed.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in indexed[:top_k]]
