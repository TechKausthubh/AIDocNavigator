"""Ragas-based offline evaluation script. Fails CI if faithfulness < threshold."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# Add project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from app.config import get_settings
from app.generation.generator import Generator
from app.retrieval.store import ChromaStore
from app.retrieval.hybrid import HybridRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_golden_dataset(path: Path) -> list[dict]:
    """Load golden Q&A dataset (question, reference_answer, optional reference_contexts)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    return [data]


def run_rag_and_build_dataset(
    golden_path: Path,
    store: ChromaStore,
    retriever: HybridRetriever,
    generator: Generator,
) -> list[dict]:
    """
    For each golden question: retrieve chunks, generate answer.
    Return list of {"question", "ground_truth", "answer", "contexts"} for Ragas.
    """
    golden = load_golden_dataset(golden_path)
    rows = []
    for item in golden:
        question = item.get("question") or item.get("query")
        reference = item.get("reference_answer") or item.get("ground_truth", "")
        if not question:
            continue
        chunks = retriever.retrieve(question)
        answer = generator.generate(question, chunks)
        contexts = [[c.content for c in chunks]]
        rows.append({
            "question": question,
            "ground_truth": reference,
            "answer": answer,
            "contexts": contexts,
        })
    return rows


def main() -> int:
    settings = get_settings()
    faithfulness_threshold = float(
        os.environ.get("FAITHFULNESS_THRESHOLD") or str(settings.faithfulness_threshold)
    )

    eval_dir = Path(settings.eval_dataset_path)
    golden_path = eval_dir / "golden.json"
    if not golden_path.exists():
        logger.error("Golden dataset not found: %s", golden_path)
        return 1

    store = ChromaStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
    )
    retriever = HybridRetriever(
        store=store,
        top_k_vector=settings.top_k_vector,
        top_k_rerank=settings.top_k_rerank,
        reranker_model=settings.reranker_model,
        vector_weight=settings.hybrid_vector_weight,
    )
    prompts = settings.prompts
    generator = Generator(
        api_key=settings.anthropic_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        system_prompt=prompts.get("system_prompt", ""),
        user_prompt_template=prompts.get("user_prompt_template", ""),
        insufficient_phrase=prompts.get("insufficient_info_phrase", "The documents do not contain sufficient information to answer this question."),
    )

    logger.info("Running RAG on golden dataset...")
    eval_rows = run_rag_and_build_dataset(golden_path, store, retriever, generator)
    if not eval_rows:
        logger.error("No evaluation rows produced. Check golden.json and ingested docs.")
        return 1

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy

    dataset = Dataset.from_list(eval_rows)
    logger.info("Running Ragas evaluation (faithfulness, answer_relevancy)...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        raise_exceptions=False,
    )

    # result is EvaluationResult; scores is list of dicts per row
    scores = result.scores if hasattr(result, "scores") else []
    if not scores:
        logger.error("No scores returned from Ragas")
        return 1

    faith_scores = [s.get("faithfulness") for s in scores if s.get("faithfulness") is not None]
    rel_scores = [s.get("answer_relevancy") for s in scores if s.get("answer_relevancy") is not None]

    import math
    faith_mean = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0
    rel_mean = sum(rel_scores) / len(rel_scores) if rel_scores else 0.0

    # Handle nan
    if math.isnan(faith_mean):
        faith_mean = 0.0
    if math.isnan(rel_mean):
        rel_mean = 0.0

    logger.info("Faithfulness: %.4f (threshold %.2f)", faith_mean, faithfulness_threshold)
    logger.info("Answer relevance: %.4f", rel_mean)

    if faith_mean < faithfulness_threshold:
        logger.error("Faithfulness %.4f below threshold %.2f; failing build.", faith_mean, faithfulness_threshold)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
