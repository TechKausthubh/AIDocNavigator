#!/usr/bin/env python3
"""CLI to ingest documents into the RAG store. Reads paths/URLs from args or stdin."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from app.config import get_settings
from app.ingestion.pipeline import run_ingestion
from app.retrieval.store import ChromaStore

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> int:
    p = argparse.ArgumentParser(description="Ingest documents into AIDocNavigator RAG.")
    p.add_argument("paths", nargs="*", help="File paths or URLs (PDF, Markdown, or URL)")
    p.add_argument("--stdin", action="store_true", help="Read paths one per line from stdin")
    args = p.parse_args()

    paths: list[str | Path] = list(args.paths)
    if args.stdin:
        for line in sys.stdin:
            line = line.strip()
            if line:
                paths.append(line)

    if not paths:
        print("Provide paths as arguments or --stdin", file=sys.stderr)
        return 1

    settings = get_settings()
    store = ChromaStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
    n = run_ingestion(
        paths_or_urls=paths,
        chunk_size_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        store=store,
    )
    print(f"Ingested {n} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
