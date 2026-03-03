"""Answer generation with citation enforcement and no-hallucination fallback."""

from __future__ import annotations

import logging
import re
from typing import List

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from app.utils.models import DocumentChunk

logger = logging.getLogger(__name__)

# Phrase that indicates the model declined to answer from context
INSUFFICIENT_PHRASE = "The documents do not contain sufficient information to answer this question."
CITATION_PATTERN = re.compile(r"\[\s*([^,\]]+)\s*,\s*(\d+)\s*\]")


def format_context(chunks: List[DocumentChunk]) -> str:
    """Format retrieved chunks as context block with source and page."""
    parts = []
    for c in chunks:
        page_str = str(c.page) if c.page is not None else "N/A"
        parts.append(f"[Source: {c.source}, Page: {page_str}]\n{c.content}")
    return "\n\n---\n\n".join(parts)


def extract_citations(answer: str) -> list[tuple[str, int]]:
    """Extract [source, page] citations from answer. Returns list of (source, page)."""
    out = []
    for m in CITATION_PATTERN.finditer(answer):
        try:
            out.append((m.group(1).strip(), int(m.group(2))))
        except ValueError:
            continue
    return out


def chunks_contain_citation(chunks: List[DocumentChunk], source: str, page: int) -> bool:
    """Return True if any chunk has (source, page)."""
    for c in chunks:
        if c.source == source and c.page == page:
            return True
    return False


def all_citations_in_chunks(answer: str, chunks: List[DocumentChunk]) -> bool:
    """Verify every [source, page] in answer exists in retrieved chunks."""
    citations = extract_citations(answer)
    for src, pg in citations:
        if not chunks_contain_citation(chunks, src, pg):
            return False
    return True


class Generator:
    """Generate answer from retrieved chunks with citation enforcement."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        system_prompt: str = "",
        user_prompt_template: str = "",
        insufficient_phrase: str = INSUFFICIENT_PHRASE,
    ) -> None:
        self._llm = ChatAnthropic(
            anthropic_api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._system_prompt = system_prompt or (
            "You are a precise document Q&A assistant. Answer only using the provided context. "
            "Cite every claim as [source, page]. If the context does not contain enough information, "
            "respond with exactly: The documents do not contain sufficient information to answer this question."
        )
        self._user_prompt_template = user_prompt_template or (
            "Context from the documents:\n{context}\n\nQuestion: {question}\n\n"
            "Answer using only the context above. Cite each claim as [source, page]."
        )
        self._insufficient_phrase = insufficient_phrase

    def generate(self, question: str, chunks: List[DocumentChunk]) -> str:
        """
        Generate answer from chunks. If chunks are empty, return insufficient-info phrase.
        Otherwise run LLM and enforce: if model says insufficient or citations not in chunks,
        return the insufficient phrase (no hallucinations).
        """
        if not chunks:
            return self._insufficient_phrase

        context = format_context(chunks)
        user_msg = self._user_prompt_template.format(context=context, question=question)
        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=user_msg),
        ]
        response = self._llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)

        # Citation enforcement: if model produced citations, ensure they exist in chunks
        if CITATION_PATTERN.search(answer):
            if not all_citations_in_chunks(answer, chunks):
                logger.warning("Model cited sources not in retrieved chunks; returning insufficient.")
                return self._insufficient_phrase

        # If model explicitly said insufficient, return it
        if self._insufficient_phrase.lower() in answer.lower():
            return self._insufficient_phrase

        return answer
