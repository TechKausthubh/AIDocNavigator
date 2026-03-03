"""Hybrid retrieval: vector + BM25 with RRF, then rerank."""

from __future__ import annotations

import logging
from typing import List

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.reranker import Reranker
from app.retrieval.store import ChromaStore
from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)

# RRF constant (Reciprocal Rank Fusion)
RRF_K = 60


def _rrf_merge(
    vector_chunks: List[DocumentChunk],
    bm25_chunks: List[DocumentChunk],
    vector_weight: float = 0.5,
) -> List[DocumentChunk]:
    """
    Merge two ranked lists using RRF. vector_weight in [0,1] weights vector vs BM25.
    """
    seen_ids: set[str] = set()
    scores: dict[str, float] = {}

    for rank, c in enumerate(vector_chunks):
        rrf = vector_weight * (1.0 / (RRF_K + rank + 1))
        scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + rrf
        seen_ids.add(c.chunk_id)

    for rank, c in enumerate(bm25_chunks):
        rrf = (1.0 - vector_weight) * (1.0 / (RRF_K + rank + 1))
        scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + rrf
        if c.chunk_id not in seen_ids:
            seen_ids.add(c.chunk_id)
            vector_chunks.append(c)  # keep full list for lookup

    chunk_by_id = {c.chunk_id: c for c in vector_chunks}
    for c in bm25_chunks:
        if c.chunk_id not in chunk_by_id:
            chunk_by_id[c.chunk_id] = c

    sorted_ids = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return [chunk_by_id[i] for i in sorted_ids]


class HybridRetriever:
    """Vector + BM25 with RRF merge, then cross-encoder rerank to top_k."""

    def __init__(
        self,
        store: ChromaStore,
        top_k_vector: int = 20,
        top_k_rerank: int = 5,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        vector_weight: float = 0.5,
    ) -> None:
        self._store = store
        self._top_k_vector = top_k_vector
        self._top_k_rerank = top_k_rerank
        self._reranker = Reranker(reranker_model)
        self._vector_weight = vector_weight
        self._bm25: BM25Retriever | None = None
        self._refresh_bm25()

    def _refresh_bm25(self) -> None:
        """Rebuild BM25 index from current collection. Call after ingestion."""
        docs, metas = self._store.get_all_documents_and_metadata()
        if docs:
            self._bm25 = BM25Retriever(docs, metas)
        else:
            self._bm25 = None

    def refresh_bm25(self) -> None:
        """Public method to refresh BM25 index (e.g. after ingestion)."""
        self._refresh_bm25()

    def retrieve(self, query: str) -> List[DocumentChunk]:
        """
        Run hybrid retrieval: vector top_k + BM25 top_k, RRF merge,
        rerank top 20 to top 5 (configurable).
        """
        collection = self._store.get_collection()
        vector_chunks = self._vector_search(query, collection)
        bm25_chunks = self._bm25.search(query, top_k=self._top_k_vector) if self._bm25 else []
        merged = _rrf_merge(vector_chunks, bm25_chunks, self._vector_weight)
        to_rerank = merged[: self._top_k_vector * 2]  # cap for rerank
        return self._reranker.rerank(query, to_rerank, top_k=self._top_k_rerank)

    def _vector_search(self, query: str, collection) -> List[DocumentChunk]:
        """Query Chroma by vector; return DocumentChunks."""
        embed = self._store._embed([query], is_query=True)[0]
        result = collection.query(
            query_embeddings=[embed],
            n_results=min(self._top_k_vector, collection.count()),
            include=["documents", "metadatas"],
        )
        docs = result["documents"][0] if result["documents"] else []
        metas = result["metadatas"][0] if result["metadatas"] else []
        return [DocumentChunk.from_metadata(d, m) for d, m in zip(docs, metas)]
