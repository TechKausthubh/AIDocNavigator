"""Document loaders for PDF, Markdown, and URLs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)


def load_pdf(path: Path) -> list[tuple[str, int | None]]:
    """
    Load PDF and return list of (page_text, page_number).
    page_number is 1-based; None for full-doc concatenation.
    """
    if not path.suffix.lower() == ".pdf":
        raise ValueError(f"Not a PDF file: {path}")
    reader = PdfReader(str(path))
    pages: list[tuple[str, int | None]] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((text.strip(), i + 1))
    return pages


def load_markdown(path: Path) -> list[tuple[str, int | None]]:
    """
    Load markdown file. Returns single block with page None (no page concept).
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    return [(text.strip(), None)]


def load_url(url: str) -> list[tuple[str, int | None]]:
    """
    Fetch URL and extract main text. Returns single block with page None.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {url}")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n").strip()
    return [(text, None)]


def load_document(
    path_or_url: str | Path,
) -> list[tuple[str, int | None]]:
    """
    Dispatch to PDF, Markdown, or URL loader.
    Returns list of (text, page_number).
    """
    if isinstance(path_or_url, str):
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            return load_url(path_or_url)
        path_or_url = Path(path_or_url)
    path = Path(path_or_url)
    if not path.exists():
        raise FileNotFoundError(str(path))
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in (".md", ".markdown"):
        return load_markdown(path)
    raise ValueError(f"Unsupported format: {suffix}. Use .pdf, .md, or URL.")
