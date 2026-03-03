"""Application configuration with .env support and dynamic prompt loading."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


def _load_prompts(prompts_path: Path) -> dict[str, Any]:
    """Load prompts from YAML file. Returns empty dict if file missing."""
    if not prompts_path.exists():
        logger.warning("prompts.yaml not found at %s", prompts_path)
        return {}
    with open(prompts_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    """Application settings from environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API
    app_name: str = Field(default="AIDocNavigator", description="Application name")
    debug: bool = Field(default=False, description="Debug mode")

    # LLM (Claude)
    anthropic_api_key: str = Field(default="", description="Anthropic API key for Claude")
    llm_model: str = Field(default="claude-sonnet-4-20250514", description="Claude model name")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="LLM temperature")
    llm_max_tokens: int = Field(default=2048, ge=1, le=8192, description="Max response tokens")

    # Embeddings (BGE via SentenceTransformers, local)
    embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5",
        description="SentenceTransformer embedding model (e.g. BAAI/bge-large-en-v1.5)",
    )

    # ChromaDB
    chroma_persist_directory: str = Field(
        default="./data/chroma_db",
        description="ChromaDB persistent directory",
    )
    chroma_collection_name: str = Field(default="aidocnavigator", description="Collection name")

    # Chunking
    chunk_size_tokens: int = Field(default=600, ge=100, le=1000, description="Chunk size in tokens")
    chunk_overlap_tokens: int = Field(default=100, ge=0, le=200, description="Overlap in tokens")

    # Retrieval
    top_k_vector: int = Field(default=20, ge=1, le=100, description="Vector search top-k")
    top_k_rerank: int = Field(default=5, ge=1, le=20, description="Chunks after reranking")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="SentenceTransformers reranker model",
    )
    hybrid_vector_weight: float = Field(default=0.5, ge=0.0, le=1.0, description="Vector weight in hybrid")

    # Evaluation
    faithfulness_threshold: float = Field(default=0.85, ge=0.0, le=1.0, description="Min faithfulness for CI")
    eval_dataset_path: str = Field(default="./eval_dataset", description="Path to eval Q&A dataset")

    # Paths (resolved at runtime)
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent)
    prompts_path: Path = Field(default_factory=lambda: Path(__file__).resolve().parent / "prompts.yaml")

    @property
    def prompts(self) -> dict[str, Any]:
        """Load prompts from prompts.yaml (cached per settings instance)."""
        if not hasattr(self, "_prompts_cache"):
            object.__setattr__(self, "_prompts_cache", _load_prompts(self.prompts_path))
        return getattr(self, "_prompts_cache")


def get_settings() -> Settings:
    """Dependency: return application settings."""
    return Settings()
