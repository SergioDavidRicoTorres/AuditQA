"""Typer CLI entry point for AuditQA."""

from __future__ import annotations

from pathlib import Path

import typer

from auditqa.evaluation import run_evaluation
from auditqa.generation import generate_answer
from auditqa.ingestion import Chunk
from auditqa.ingestion import ingest as ingest_document
from auditqa.retrieval import retrieve
from auditqa.store import VectorStore

app = typer.Typer(
    help="AuditQA — document Q&A with self-evaluation.",
    no_args_is_help=True,
)

SESSION_FILE = ".auditqa_session"


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def _save_session(path: str) -> None:
    Path(SESSION_FILE).write_text(path, encoding="utf-8")


def _load_session() -> str:
    session = Path(SESSION_FILE)
    if not session.exists():
        typer.echo(
            "No document loaded. Run:  auditqa ingest <path>",
            err=True,
        )
        raise typer.Exit(code=1)
    return session.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Pipeline helper — shared by ask and eval
# ---------------------------------------------------------------------------

def _prepare_store(doc_path: str) -> tuple[VectorStore, list[Chunk]]:
    """Ingest the document and return a ready store plus the raw chunks.

    Each CLI command runs in a fresh process, so this always re-ingests.
    The session file only records *which* document to use.
    """
    path = Path(doc_path)
    if not path.exists():
        typer.echo(f"File not found: {doc_path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Indexing {path.name}…")
    try:
        chunks = ingest_document(path)
    except ValueError as exc:
        typer.echo(f"Error reading document: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    store = VectorStore()
    store.add_chunks(chunks)
    typer.echo(f"Ready — {len(chunks)} chunks indexed.")
    return store, chunks


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def ingest(
    path: str = typer.Argument(..., help="Path to a PDF or plain-text file"),
) -> None:
    """Parse, chunk, embed, and store the document. Saves the path to .auditqa_session."""
    resolved = str(Path(path).resolve())
    if not Path(resolved).exists():
        typer.echo(f"File not found: {path}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Ingesting {Path(resolved).name}…")
    try:
        chunks = ingest_document(resolved)
    except ValueError as exc:
        typer.echo(f"Error reading document: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    store = VectorStore()
    store.add_chunks(chunks)
    _save_session(resolved)
    typer.echo(f"Done — {len(chunks)} chunks stored. Session saved.")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask about the loaded document"),
) -> None:
    """Answer a question about the active document (loaded via ingest)."""
    doc_path = _load_session()
    store, _ = _prepare_store(doc_path)

    retrieved = retrieve(question, store)
    result = generate_answer(question, retrieved)

    typer.echo(f"\nAnswer:\n{result.answer}\n")

    if result.citations:
        typer.echo("Sources:")
        for c in result.citations:
            typer.echo(f'  [{c.index}] p.{c.page_num} — "{c.excerpt}"')


@app.command(name="eval")
def eval_cmd() -> None:
    """Run the self-evaluation suite against the active document."""
    doc_path = _load_session()
    store, chunks = _prepare_store(doc_path)

    typer.echo("\nRunning evaluation (5 synthetic questions)…")
    chunk_dicts = [
        {
            "text": c.text,
            "page_num": c.page_num,
            "chunk_index": c.chunk_index,
            "source_file": c.source_file,
            "char_start": c.char_start,
        }
        for c in chunks
    ]

    try:
        report = run_evaluation(chunk_dicts, store)
    except ValueError as exc:
        typer.echo(f"Evaluation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nResults:")
    for r in report.results:
        flag = " ⚠ FAILURE" if r.score <= 2 else ""
        typer.echo(f"  [score {r.score}/5]{flag}")
        typer.echo(f"    Q: {r.question}")
        typer.echo(f"    {r.rationale}")

    typer.echo(f"\nMean score : {report.mean_score:.2f} / 5.0")
    typer.echo(f"Failures   : {len(report.failures)} (score ≤ 2)")


if __name__ == "__main__":
    app()
