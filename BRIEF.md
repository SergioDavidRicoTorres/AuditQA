# AuditQA — Project Brief for Claude Code

## What I'm building

A Python application called **AuditQA** for a technical interview. It should be clean,
production-minded, and well-structured — not over-engineered, but clearly the work of
someone who thinks carefully about how these systems fail.

---

## What it does

1. Ingests a document (PDF or plain text)
2. Chunks it intelligently and stores embeddings in ChromaDB (in-memory)
3. Answers natural language questions about the document with cited source chunks
4. Optionally runs a self-evaluation: generates synthetic Q&A pairs from the document
   using an LLM, runs the RAG pipeline against each, and scores every answer using
   LLM-as-judge (1–5 score + one-line rationale). Reports mean score and any failures.

---

## Tech choices — intentional, don't change without flagging

| Concern | Choice | Reason |
|---|---|---|
| PDF parsing | `pdfplumber` | No cloud dependency, sufficient for well-formed PDFs, fits scope |
| Vector store | `chromadb` in-memory | No infra needed, runnable locally |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` | Free, no API key required |
| LLM calls | Anthropic SDK directly | No LangChain, no LlamaIndex — more transparent, easier to debug |
| API | `FastAPI` | Single clean `/query` endpoint |
| CLI | `typer` | Clean CLI alongside the API |
| Packaging | `Docker` + `docker-compose` | One-command runnable |
| Tests | `pytest` | Meaningful tests, not coverage theatre |
| Config | `python-dotenv` | `.env.example` committed, `.env` gitignored |

---

## Project structure

```
auditqa/
├── auditqa/
│   ├── __init__.py
│   ├── ingestion.py        # PDF/text parsing + chunking
│   ├── store.py            # ChromaDB wrapper
│   ├── retrieval.py        # embedding query + reranking
│   ├── generation.py       # LLM call: answer + citations
│   ├── evaluation.py       # synth Q gen + LLM-as-judge
│   └── api.py              # FastAPI app
├── cli.py                  # typer CLI entry point
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_evaluation.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .env.example
└── README.md
```

---

## Implementation details

### Chunking strategy
Semantic-aware with a 200-token target size and 20-token overlap. Preserve page numbers
as metadata on each chunk. Do not use naive fixed-size splitting — write a function that
respects paragraph/sentence boundaries (split on double newlines first, then fall back to
sentence splitting if a paragraph exceeds the token limit).

Each chunk carries metadata: `page_num`, `chunk_index`, `source_file`, `char_start`.

### Citation format
Every answer must include the top-3 source chunks with page number and a short excerpt.

Format: `[1] p.4 — "...the standard requires..."`

### Evaluation logic
- Generate 5 synthetic Q&A pairs from the document using the LLM. Prompt it to produce
  factual questions answerable from the text. Output must be JSON — validate the schema,
  wrap in try/except.
- For each synthetic question, run the full RAG pipeline and get an answer.
- Judge each answer with a second LLM call: compare the RAG answer against the reference
  answer, score 1–5, give a one-line rationale.
- Output: mean score, per-question breakdown, flag any score ≤ 2 as failures.

### LLM-as-judge scoring rubric (use this exactly)
- 5 = perfectly correct and complete
- 4 = correct with minor gaps
- 3 = partially correct, meaningful gaps
- 2 = mostly wrong
- 1 = completely wrong or hallucinated

Instruct the judge to be critical, not charitable. Score 3 is not "pretty good."

### Error handling requirements
| Scenario | Expected behaviour |
|---|---|
| PDF that can't be parsed | Clear error message, not a stack trace |
| LLM API timeout / rate limit | Retry with exponential backoff, max 3 attempts |
| Empty retrieval result | Return "no relevant content found" — do not call the LLM |
| ChromaDB collection already exists | Handle gracefully on re-ingestion |

---

## API + CLI spec

**FastAPI** — one `POST /query` endpoint:
- Request: `{ document_path, question, run_eval: bool }`
- Response: `{ answer, citations, eval_result? }`
- Pydantic models for all request/response shapes

**CLI with typer:**
- `auditqa ingest <path>` — parse, chunk, embed, store
- `auditqa ask <question>` — query the active document
- `auditqa eval` — run the self-evaluation suite

Store the active document path in a `.auditqa_session` file so the user does not need to
repeat it on every command.

---

## Docker

- `Dockerfile`: Python 3.11-slim, non-root user
- `docker-compose.yml`: mount a `./docs` volume so PDFs can be dropped in without rebuilding
- A `run.sh` script or `Makefile` target so the interviewer can clone and run with one command

---

## README requirements

The README must include:

1. **How to run** — both Docker and local paths
2. **Environment variables** — list from `.env.example`
3. **A "decisions" section** covering:
   - Why `pdfplumber` over `unstructured` or `LlamaParse`
   - Why no LangChain — direct SDK use is more transparent
   - Why `sentence-transformers` for embeddings, and what you'd swap in for production
   - Why in-memory ChromaDB, and what you'd use in production (pgvector)
   - **Evaluation leakage note:** generating synthetic questions from the same document
     being retrieved from produces an optimistic eval score, because question phrasing can
     directly match chunk text. In production you'd use a held-out eval set, or generate
     questions from a summary of the document rather than the document itself. This is the
     same class of problem as train/test leakage in offline recommender system evaluation.

---

## Build order

Implement in this exact sequence. Suggest a git commit after each layer.

1. **Scaffold** — full directory structure with empty files and stubs
2. **Ingestion** — `ingestion.py` + `test_ingestion.py`
3. **Store + retrieval** — `store.py` + `retrieval.py` + `test_retrieval.py`
4. **Generation** — `generation.py` with retry logic and citation formatting
5. **Evaluation** — `evaluation.py` + `test_evaluation.py` (mock LLM calls in tests)
6. **API + CLI** — `api.py` + `cli.py`
7. **Docker** — `Dockerfile` + `docker-compose.yml` + `run.sh`
8. **README** — write last, once everything is working

---

## Git hygiene

Meaningful commits as we go — one per layer minimum. Not one giant commit at the end.
Suggested commit messages:

```
feat: scaffold project structure and stubs
feat: ingestion — pdf parsing and semantic chunking
feat: store and retrieval — chromadb wrapper and reranker
feat: generation — rag answer with citations and retry logic
feat: evaluation — synth q gen and llm-as-judge scoring
feat: api and cli — fastapi endpoint and typer commands
chore: docker packaging and run script
docs: readme with setup and decisions
```
