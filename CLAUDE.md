# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable + dev deps)
pip install -e ".[dev]"

# Run all tests
pytest

# Run a single test file
pytest tests/test_ingestion.py

# Run a single test by name
pytest tests/test_ingestion.py::test_chunks_carry_required_metadata

# Start the API server locally
uvicorn auditqa.api:app --reload

# CLI
python cli.py ingest <path>
python cli.py ask "<question>"
python cli.py eval

# Docker (one-command)
./run.sh
```

## Architecture

The pipeline is a linear chain: **ingest → store → retrieve → generate**, with an orthogonal **evaluate** path that reuses the same retrieve+generate steps.

```
cli.py / api.py
      │
      ▼
ingestion.py   → Chunk dataclass (text + metadata: page_num, chunk_index, source_file, char_start)
      │
      ▼
store.py        → VectorStore wraps a ChromaDB in-memory collection; embeds via retrieval.py
      │
      ▼
retrieval.py    → sentence-transformers all-MiniLM-L6-v2; embeds query, delegates to VectorStore.query
      │
      ▼
generation.py   → Anthropic SDK call; returns GenerationResult(answer, citations[])
                  Citations format: [1] p.4 — "...excerpt..."
                  Empty chunks → short-circuit, no LLM call

evaluation.py   → uses generate_synthetic_qa (LLM → JSON) + judge_answer (LLM-as-judge 1–5)
                  EvalReport.failures = scores ≤ 2
```

**Session state**: `cli.py` writes the active document path to `.auditqa_session` so subsequent `ask`/`eval` commands don't need to re-specify it.

**Re-ingestion**: `VectorStore.add_chunks` must handle a collection that already exists — upsert, don't crash.

**Retry logic lives in `generation.py`**: exponential backoff, max 3 attempts, for Anthropic API timeout/rate-limit errors only.

## Tech choices — do not change without flagging

| Concern | Choice |
|---|---|
| PDF parsing | `pdfplumber` (no cloud dependency) |
| Vector store | `chromadb` in-memory |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` |
| LLM calls | Anthropic SDK directly — no LangChain/LlamaIndex |
| API | FastAPI with Pydantic request/response models |
| CLI | `typer` |

## Chunking contract

- ~200-token target, 20-token overlap
- Split on `\n\n` first; fall back to sentence splitting only when a paragraph exceeds the token limit
- Every `Chunk` carries: `page_num`, `chunk_index`, `source_file`, `char_start`

## Evaluation rubric (LLM-as-judge — use exactly)

5 = perfectly correct and complete · 4 = correct with minor gaps · 3 = partially correct, meaningful gaps · 2 = mostly wrong · 1 = completely wrong or hallucinated

Instruct the judge to be critical, not charitable. Score 3 is not "pretty good."

## Build order (follow this sequence)

1. Scaffold ✓
2. `ingestion.py` + `test_ingestion.py`
3. `store.py` + `retrieval.py` + `test_retrieval.py`
4. `generation.py` (retry logic + citation formatting)
5. `evaluation.py` + `test_evaluation.py` (mock LLM in tests)
6. `api.py` + `cli.py`
7. Docker / `run.sh`
8. README (last)
