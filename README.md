# AIDocNavigator

Production-grade, domain-specific RAG: FastAPI + Claude + ChromaDB + BM25 + cross-encoder reranker. Citations in `[source, page]`; no hallucinations.

## Stack

- **Backend:** FastAPI  
- **LLM:** Claude (Anthropic), configurable  
- **Embeddings:** BGE-large-en-v1.5 (SentenceTransformers, local)  
- **Vector store:** ChromaDB (local persistent)  
- **Keyword search:** BM25 (rank-bm25)  
- **Reranker:** cross-encoder/ms-marco-MiniLM-L-6-v2  
- **Orchestration:** LangChain  
- **Evaluation:** Ragas (faithfulness ≥ 0.85 gates CI)  
- **CI:** GitHub Actions  
- **Python:** 3.11+  

## Setup

```bash
cp .env.example .env
# Set ANTHROPIC_API_KEY in .env

python3 -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Run

```bash
# API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Ingest documents (PDF, .md, or URL)
python scripts/ingest.py data/raw/doc.pdf
python scripts/ingest.py https://example.com/page

# Evaluate (Ragas; exits 1 if faithfulness < 0.85)
python scripts/run_eval.py
```

## API

- `GET /health` — health check  
- `POST /ask` — body: `{"question": "..."}` → `{"answer": "...", "sources": [{"source", "page"}, ...]}`  
- `POST /ingest` — body: `{"paths": ["path/or/url", ...]}` → `{"chunks_ingested": n}`  

## Eval dataset

Put 50–200 Q&A pairs in `eval_dataset/golden.json`:

```json
[
  {"question": "...", "reference_answer": "...", "reference_contexts": []},
  ...
]
```

Run ingestion before `run_eval.py` so retrieval has content; otherwise all answers are the insufficient-information phrase (faithful but not useful for relevance).

## Tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker build -t aidocnavigator .
docker run -p 8000:8000 --env-file .env aidocnavigator
```

## CI

GitHub Actions runs unit tests and Ragas evaluation. Set repo secret: `ANTHROPIC_API_KEY`. Eval job fails if mean faithfulness < 0.85.
