"""Data models for ingestion and retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentChunk:
    """A single chunk with metadata for storage and retrieval."""

    content: str
    source: str
    page: int | None
    chunk_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        """Metadata dict for vector store (flat, stringifiable values)."""
        out: dict[str, Any] = {
            "source": self.source,
            "chunk_id": self.chunk_id,
        }
        if self.page is not None:
            out["page"] = self.page
        out.update({k: v for k, v in self.metadata.items() if isinstance(v, (str, int, float, bool))})
        return out

    @classmethod
    def from_metadata(cls, content: str, metadata: dict[str, Any]) -> DocumentChunk:
        """Build chunk from content and stored metadata."""
        page = metadata.get("page")
        if page is not None and page != "":
            try:
                page = int(page)
            except (TypeError, ValueError):
                page = None
        return cls(
            content=content,
            source=metadata.get("source", "unknown"),
            page=page,
            chunk_id=metadata.get("chunk_id", ""),
            metadata={k: v for k, v in metadata.items() if k not in ("source", "page", "chunk_id")},
        )
