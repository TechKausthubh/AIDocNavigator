"""ChromaDB store with SentenceTransformer (BGE) embeddings. Implements EmbeddingStore protocol."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class ChromaStore:
    """Persistent ChromaDB collection with BGE-large-en-v1.5 embeddings."""

    def __init__(
        self,
        persist_directory: str,
        collection_name: str,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
    ) -> None:
        self._persist_directory = Path(persist_directory)
        self._persist_directory.mkdir(parents=True, exist_ok=True)
        self._collection_name = collection_name
        self._model = SentenceTransformer(embedding_model)

        self._chroma = chromadb.PersistentClient(
            path=str(self._persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._chroma.get_or_create_collection(
            name=collection_name,
            metadata={"description": "AIDocNavigator chunks"},
        )

    def _embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if is_query and texts:
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Embed and upsert chunks into Chroma."""
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        texts = [c.content for c in chunks]
        metadatas = [self._sanitize_metadata(c.to_metadata()) for c in chunks]
        embeddings = self._embed(texts, is_query=False)
        self._collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        logger.info("Upserted %d chunks to Chroma", len(chunks))

    @staticmethod
    def _sanitize_metadata(meta: dict) -> dict:
        """Chroma requires str values for metadata."""
        return {k: str(v) if v is not None else "" for k, v in meta.items()}

    def get_collection(self):  # type: ignore[no-any-return]
        """Expose collection for retrieval (query by vector)."""
        return self._collection

    def get_all_documents_and_metadata(self) -> tuple[list[str], list[dict]]:
        """Return (documents, metadatas) for BM25 index. Used by retrieval."""
        result = self._collection.get(include=["documents", "metadatas"])
        docs = result["documents"] or []
        metas = result["metadatas"] or []
        return docs, metas
