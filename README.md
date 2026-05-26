# AuditQA

A RAG pipeline for document Q&A with a self-evaluation layer. Point it at a PDF, ask questions, get cited answers. Run `eval` to get a scored report on how well the system actually understands the document.

---

## How to run

### Local

```bash
pip install -e ".[dev]"
cp .env.example .env        # add your ANTHROPIC_API_KEY
python cli.py ingest docs/your_document.pdf
python cli.py ask "Your question here"
python cli.py eval
```

### Docker (API only)

```bash
cp .env.example .env        # add your ANTHROPIC_API_KEY
./run.sh                    # or: make run
```

API at `http://localhost:8000`, docs at `http://localhost:8000/docs`.

Drop PDFs into `./docs/` — they're available inside the container at `/app/docs/`.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"document_path": "/app/docs/your_document.pdf", "question": "...", "run_eval": false}'
```

---

## Architecture

The pipeline is deliberately linear: no orchestration framework, no abstraction layers, nothing that adds complexity without adding value. Every step is explicit, every prompt is readable, every failure is traceable.

**ingest → store → retrieve → generate**, with an orthogonal **evaluate** path that reuses retrieve + generate.

```
cli.py / api.py
      │
      ▼
ingestion.py    PDF/text → Chunk(text, page_num, chunk_index, source_file, char_start)
      │
      ▼
store.py        ChromaDB in-memory collection; chunks embedded on add, queried by vector
      │
      ▼
retrieval.py    Embeds query with all-MiniLM-L6-v2; fetches top-5 by cosine similarity;
                reranks by term-overlap boost; returns top-3
      │
      ▼
generation.py   Anthropic SDK call with strict grounding prompt; citations built from
                input chunks ([1] p.4 — "...excerpt..."); exponential backoff on errors

evaluation.py   Separate path: LLM generates 5 synthetic Q&A pairs from the document,
                runs the full RAG pipeline on each, scores every answer 1–5 with
                LLM-as-judge, reports mean score and flags failures (score ≤ 2)
```

Each layer is independently testable. The test suite mocks the LLM everywhere — no API calls during `pytest`.

---

## Stack

| Concern | Choice | Why |
|---|---|---|
| PDF parsing | `pdfplumber` | No cloud dependency, no API key, sufficient for text-layer PDFs; `unstructured` or `LlamaParse` would be the production upgrade |
| Vector store | `chromadb` in-memory | No infrastructure, runs locally; `pgvector` on Postgres is the natural production path — no new service if you're already running Postgres |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` | Free, no API key, fast enough for this scope; `voyage-3` or `text-embedding-3-large` would improve retrieval quality on technical documents |
| LLM | Anthropic SDK directly | No LangChain — the retrieval prompt, judge prompt, and Q-generation prompt are all in one place, explicit and editable. No abstraction layer to debug when outputs drift |
| API | FastAPI | Single endpoint, Pydantic I/O |
| CLI | Typer | Thin wrapper over the same pipeline |

---

## Chunking

~200-token target, 20-token overlap. Splits on `\n\n` first (paragraph boundaries), falls back to sentence splitting for paragraphs that exceed the token limit, falls back to word groups for sentences that exceed it. Every chunk carries `page_num`, `chunk_index`, `source_file`, `char_start`.

The 200-token target balances retrieval precision against context completeness — shorter chunks retrieve more precisely but lose the surrounding context the LLM needs for coherent answers. The overlap is at the unit level (whole sentences or paragraphs), not character-level, so chunk boundaries are always semantically clean.

---

## Evaluation

The eval loop is a standalone diagnostic, not part of every query:

1. LLM generates 5 factual Q&A pairs from the document (JSON, schema-validated)
2. Each question runs through the full RAG pipeline
3. A second LLM call judges the RAG answer against the reference (1–5 rubric)
4. Reports mean score and per-question breakdown

Rubric: 5 = perfect · 4 = correct with minor gaps · 3 = partially correct · 2 = mostly wrong · 1 = hallucinated

The judge prompt is explicitly calibrated against leniency — score 3 means meaningful gaps, not "pretty good." Most off-the-shelf eval pipelines fail because the judge rewards fluency over correctness. The rubric is in the prompt, not implied.

**Known limitation — evaluation leakage:** synthetic questions are generated from the same chunks the retriever searches over. Questions end up phrased similarly to the source text, which inflates scores. In production you'd use a held-out eval set or generate questions from a document summary rather than the document itself. This is the same class of problem as train/test leakage in recommender system offline evaluation — the metric looks good precisely because the test set overlaps with what the system has already seen.

Real-world results across four documents with different structural profiles:

| Document | Mean | Failures | Notes |
|---|---|---|---|
| EY EU AI Act guide | 5.0 / 5 | 0 | Clean prose summary, factual content, easy retrieval |
| Anthropic RSP v3.2 | 3.6 / 5 | 2 | Table linearisation + retrieval miss on structural reasoning |
| Attention Is All You Need | 3.4 / 5 | 1 | Retrieved correct numbers but presented them ambiguously; positional encoding rationale not retrieved at all |
| Myth of Sisyphus | 2.8 / 5 | 3 | Argumentative text — the answer is the whole essay, not a chunk |

The degradation pattern is consistent: RAG works when the answer lives in a locatable passage. It breaks down when comprehension requires synthesis across the whole document. The scores don't lie.

---

## Limitations

**PDF parsing** — `pdfplumber` extracts text only. Tables are linearised row-by-row (column alignment lost), figures and diagrams are silently dropped, multi-column layouts get interleaved, scanned PDFs return nothing. For production, swap in `unstructured` or `LlamaParse`, or add a table-detection pass using `pdfplumber`'s `extract_table()` before falling back to raw text.

**In-memory store** — the ChromaDB collection lives in RAM for the process lifetime. The CLI re-embeds the document on every command (each invocation is a fresh process). A 10-page PDF takes ~5–10 seconds to index. For production, `pgvector` on Postgres eliminates re-indexing and adds persistence with no new infrastructure if Postgres is already in the stack.

**Embeddings** — `all-MiniLM-L6-v2` is fast and free but not state-of-the-art. For production, `text-embedding-3-large` (OpenAI) or `voyage-3` (Anthropic) would improve retrieval quality meaningfully, especially on technical or domain-specific documents.

**No conversation history** — each `ask` is stateless. Follow-up questions have no context from the previous answer. The natural fix is appending prior Q&A pairs to the retrieval query and generation context; kept stateless here to keep the scope honest.

**Strict grounding is a feature, not a bug** — the generation prompt instructs the model to answer only from retrieved chunks and refuse inference questions it can't ground. For an audit or compliance use case this is the right tradeoff: a system that says "not found in the document" is more trustworthy than one that synthesizes an answer from partial context. It would be the wrong tradeoff for an analytical assistant where synthesis is the point.

---

## If I had another day

The highest-value next step is persistent storage with document versioning. Right now, re-ingesting a modified document silently replaces the old collection with no diff, no audit trail, and no way to compare answers across versions. In a real compliance workflow — where documents get updated and teams need to know what changed — that's the first thing that breaks.

---

## Project structure

```
auditqa/
├── auditqa/
│   ├── ingestion.py      chunking pipeline
│   ├── store.py          chromadb wrapper
│   ├── retrieval.py      embedding + reranking
│   ├── generation.py     LLM call + citations + retry
│   ├── evaluation.py     synthetic Q gen + judge
│   └── api.py            FastAPI app
├── cli.py                typer CLI
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_evaluation.py
├── Dockerfile            multi-stage, non-root, model pre-baked
├── docker-compose.yml
├── run.sh                one-command startup
└── Makefile
```

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | — | Anthropic API key |
| `AUDITQA_MODEL` | No | `claude-sonnet-4-6` | Claude model override |

---

## Tests

```bash
pytest                          # all tests
pytest tests/test_ingestion.py  # single file
pytest tests/test_ingestion.py::test_chunks_carry_required_metadata  # single test
```

58 tests, no API calls. LLM interactions are mocked throughout.
