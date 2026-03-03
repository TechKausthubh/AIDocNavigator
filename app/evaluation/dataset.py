"""Evaluation helpers: golden dataset loading and RAG run for Ragas."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_golden(path: Path) -> list[dict[str, Any]]:
    """Load golden Q&A JSON (list or single object with 'samples')."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    return [data]
