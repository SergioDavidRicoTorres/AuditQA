"""FastAPI application — POST /query endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from auditqa.evaluation import run_evaluation
from auditqa.generation import generate_answer
from auditqa.ingestion import Chunk, ingest
from auditqa.retrieval import retrieve
from auditqa.store import VectorStore

app = FastAPI(title="AuditQA")

# ---------------------------------------------------------------------------
# Module-level state
# Keeps the store and raw chunks alive between requests so re-ingestion only
# happens when the document_path changes.
# ---------------------------------------------------------------------------
_store: VectorStore | None = None
_chunks: list[Chunk] | None = None
_current_doc: str | None = None


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    document_path: str
    question: str
    run_eval: bool = False


class CitationModel(BaseModel):
    index: int
    page_num: int
    excerpt: str


class EvalResultModel(BaseModel):
    mean_score: float
    failures: int


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationModel]
    eval_result: EvalResultModel | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk_as_dict(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "page_num": chunk.page_num,
        "chunk_index": chunk.chunk_index,
        "source_file": chunk.source_file,
        "char_start": chunk.char_start,
    }


def _ensure_loaded(document_path: str) -> tuple[VectorStore, list[Chunk]]:
    """Return the store and raw chunks, re-ingesting only when the document changes."""
    global _store, _chunks, _current_doc

    if document_path == _current_doc and _store is not None and _chunks is not None:
        return _store, _chunks

    path = Path(document_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {document_path}")

    try:
        new_chunks = ingest(path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if _store is None:
        _store = VectorStore()
    else:
        _store.reset()

    _store.add_chunks(new_chunks)
    _chunks = new_chunks
    _current_doc = document_path

    return _store, _chunks


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Ingest the document if it has changed, answer the question, optionally evaluate."""
    store, chunks = _ensure_loaded(request.document_path)

    retrieved = retrieve(request.question, store)
    gen_result = generate_answer(request.question, retrieved)

    citations = [
        CitationModel(index=c.index, page_num=c.page_num, excerpt=c.excerpt)
        for c in gen_result.citations
    ]

    eval_result: EvalResultModel | None = None
    if request.run_eval:
        chunk_dicts = [_chunk_as_dict(c) for c in chunks]
        report = run_evaluation(chunk_dicts, store)
        eval_result = EvalResultModel(
            mean_score=round(report.mean_score, 2),
            failures=len(report.failures),
        )

    return QueryResponse(
        answer=gen_result.answer,
        citations=citations,
        eval_result=eval_result,
    )
