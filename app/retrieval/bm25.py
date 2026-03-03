"""BM25 keyword search over stored chunks."""

from __future__ import annotations

import logging
from typing import List

from rank_bm25 import BM25Okapi

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer for BM25."""
    return text.lower().split()


class BM25Retriever:
    """BM25 over raw chunk texts. Build from list of (content, metadata)."""

    def __init__(self, documents: list[str], metadatas: list[dict]) -> None:
        if len(documents) != len(metadatas):
            raise ValueError("documents and metadatas length mismatch")
        self._documents = documents
        self._metadatas = metadatas
        tokenized = [_tokenize(d) for d in documents]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 20) -> list[DocumentChunk]:
        """Return top_k chunks by BM25 score."""
        if not self._documents:
            return []
        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        out: list[DocumentChunk] = []
        for i in indices:
            if scores[i] <= 0:
                continue
            meta = self._metadatas[i].copy()
            meta.setdefault("source", "unknown")
            meta.setdefault("chunk_id", str(i))
            out.append(
                DocumentChunk.from_metadata(self._documents[i], meta)
            )
        return out
