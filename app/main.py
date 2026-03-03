"""FastAPI application: dependency injection, logging, RAG endpoints."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.generation.generator import Generator
from app.ingestion.pipeline import run_ingestion
from app.retrieval.store import ChromaStore
from app.retrieval.hybrid import HybridRetriever

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _build_store(settings: Settings) -> ChromaStore:
    return ChromaStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )


def _build_retriever(settings: Settings) -> HybridRetriever:
    store = _build_store(settings)
    return HybridRetriever(
        store=store,
        top_k_vector=settings.top_k_vector,
        top_k_rerank=settings.top_k_rerank,
        reranker_model=settings.reranker_model,
        vector_weight=settings.hybrid_vector_weight,
    )


def _build_generator(settings: Settings) -> Generator:
    prompts = settings.prompts
    return Generator(
        api_key=settings.anthropic_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        system_prompt=prompts.get("system_prompt", ""),
        user_prompt_template=prompts.get("user_prompt_template", ""),
        insufficient_phrase=prompts.get("insufficient_info_phrase", "The documents do not contain sufficient information to answer this question."),
    )


# Globals set at startup for DI
_store: ChromaStore | None = None
_retriever: HybridRetriever | None = None
_generator: Generator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _store, _retriever, _generator
    settings = get_settings()
    _store = _build_store(settings)
    _retriever = _build_retriever(settings)
    _generator = _build_generator(settings)
    logger.info("AIDocNavigator RAG pipeline initialized")
    yield
    _store = _retriever = _generator = None


app = FastAPI(
    title="AIDocNavigator",
    description="Production RAG API",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response models ---

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")


class AskResponse(BaseModel):
    answer: str
    sources: list[dict] = Field(default_factory=list, description="Retrieved source chunks (source, page)")


class IngestRequest(BaseModel):
    paths: list[str] = Field(..., description="File paths or URLs to ingest")


class IngestResponse(BaseModel):
    chunks_ingested: int
    message: str


# --- Dependencies ---

def get_retriever() -> HybridRetriever:
    if _retriever is None:
        raise RuntimeError("Retriever not initialized")
    return _retriever


def get_generator() -> Generator:
    if _generator is None:
        raise RuntimeError("Generator not initialized")
    return _generator


def get_store() -> ChromaStore:
    if _store is None:
        raise RuntimeError("Store not initialized")
    return _store


# --- Endpoints ---

@app.get("/health")
def health() -> dict:
    return {"status": "ok", "app": "AIDocNavigator"}


@app.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    retriever: HybridRetriever = Depends(get_retriever),
    generator: Generator = Depends(get_generator),
) -> AskResponse:
    """Run RAG: retrieve chunks, generate answer with citations."""
    try:
        chunks = retriever.retrieve(req.question)
        answer = generator.generate(req.question, chunks)
        sources = [{"source": c.source, "page": c.page} for c in chunks]
        return AskResponse(answer=answer, sources=sources)
    except Exception as e:
        logger.exception("RAG error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    req: IngestRequest,
    store: ChromaStore = Depends(get_store),
    retriever: HybridRetriever = Depends(get_retriever),
    settings: Settings = Depends(get_settings),
) -> IngestResponse:
    """Ingest documents from paths or URLs."""
    if not req.paths:
        raise HTTPException(status_code=400, detail="paths cannot be empty")
    try:
        n = run_ingestion(
            paths_or_urls=req.paths,
            chunk_size_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            store=store,
        )
        retriever.refresh_bm25()
        return IngestResponse(chunks_ingested=n, message=f"Ingested {n} chunks")
    except Exception as e:
        logger.exception("Ingest error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
