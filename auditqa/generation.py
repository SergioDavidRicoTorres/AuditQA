"""LLM answer generation with citations and retry logic."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

load_dotenv()

_MODEL = os.getenv("AUDITQA_MODEL", "claude-sonnet-4-6")
_MAX_TOKENS = 1024
_MAX_RETRIES = 3
_MIN_RELEVANCE_SCORE = 0.25   # cosine similarity below this → skip the LLM
_EXCERPT_CHARS = 120           # max characters in a citation excerpt

_SYSTEM_PROMPT = """\
You are a precise document analyst. Answer the question using only the numbered \
context chunks supplied by the user. Do not draw on any external knowledge.

Rules:
- Cite every claim inline with the source number in square brackets: [1], [2], [3].
- If a chunk is not relevant to the answer, do not cite it.
- If the context does not contain enough information to answer the question fully, \
say exactly: "The provided documents do not contain sufficient information to answer \
this question." Do not guess or speculate."""

_NO_CONTENT_RESPONSE = "No relevant content found in the provided document."


@dataclass
class Citation:
    index: int
    page_num: int
    excerpt: str


@dataclass
class GenerationResult:
    answer: str
    citations: list[Citation]


def format_citation(index: int, chunk: dict) -> Citation:
    """Build a Citation from a retrieved chunk dict.

    Excerpt is capped at _EXCERPT_CHARS characters and cropped at a word boundary.
    """
    text = chunk["text"]
    if len(text) <= _EXCERPT_CHARS:
        excerpt = text
    else:
        # Crop at the last word boundary before the limit, then add ellipsis.
        excerpt = text[:_EXCERPT_CHARS].rsplit(" ", 1)[0] + "..."
    return Citation(index=index, page_num=chunk["page_num"], excerpt=excerpt)


def _build_user_message(question: str, chunks: list[dict]) -> str:
    """Assemble the user turn: numbered context blocks followed by the question."""
    blocks = [
        f"[{i}] (p. {chunk['page_num']})\n{chunk['text']}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    context = "\n\n".join(blocks)
    return f"Context:\n\n{context}\n\nQuestion: {question}"


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, (anthropic.APITimeoutError, anthropic.RateLimitError)) or (
        isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500
    )


def generate_answer(question: str, chunks: list[dict]) -> GenerationResult:
    """Return a grounded answer with citations for the given question and chunks.

    Short-circuits without calling the LLM when:
    - chunks is empty, or
    - no chunk's cosine similarity score meets _MIN_RELEVANCE_SCORE.

    Retries up to _MAX_RETRIES times with exponential backoff (2 s, 4 s) on
    transient API errors; re-raises on the final failure.
    """
    if not chunks:
        return GenerationResult(answer=_NO_CONTENT_RESPONSE, citations=[])

    best_score = max(c.get("score", 0.0) for c in chunks)
    if best_score < _MIN_RELEVANCE_SCORE:
        return GenerationResult(answer=_NO_CONTENT_RESPONSE, citations=[])

    citations = [format_citation(i + 1, chunk) for i, chunk in enumerate(chunks)]
    user_message = _build_user_message(question, chunks)
    client = anthropic.Anthropic()

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.messages.create(
                model=_MODEL,
                max_tokens=_MAX_TOKENS,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            return GenerationResult(answer=response.content[0].text, citations=citations)
        except Exception as exc:
            if not _is_retryable(exc):
                raise
            last_exc = exc
            if attempt < _MAX_RETRIES - 1:
                time.sleep(2 ** (attempt + 1))  # 2 s, then 4 s

    raise last_exc  # type: ignore[misc]
