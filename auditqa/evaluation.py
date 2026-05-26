"""Synthetic Q&A generation and LLM-as-judge evaluation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

from auditqa.generation import generate_answer
from auditqa.retrieval import retrieve

load_dotenv()

_MODEL = os.getenv("AUDITQA_MODEL", "claude-sonnet-4-6")
# Number of chunks fed to the Q&A generator — enough for coverage without a huge prompt.
_MAX_CONTEXT_CHUNKS = 15


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SyntheticQA:
    question: str
    reference_answer: str


@dataclass
class JudgeResult:
    question: str
    rag_answer: str
    reference_answer: str
    score: int        # 1–5
    rationale: str


@dataclass
class EvalReport:
    mean_score: float
    results: list[JudgeResult]

    @property
    def failures(self) -> list[JudgeResult]:
        return [r for r in self.results if r.score <= 2]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _llm(system: str, user: str, max_tokens: int = 1024) -> str:
    """Make a single Anthropic API call and return the response text."""
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


def _extract_json(text: str) -> str:
    """Strip markdown code fences if the model wrapped its JSON output."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    return m.group(1).strip() if m else text


def _validate_qa_item(item: object) -> SyntheticQA | None:
    """Return a SyntheticQA if item is a valid dict, else None."""
    if not isinstance(item, dict):
        return None
    q = item.get("question")
    a = item.get("reference_answer")
    if isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip():
        return SyntheticQA(question=q.strip(), reference_answer=a.strip())
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_QA_SYSTEM = """\
You are a precise question generator for document evaluation.
Given document excerpts, produce factual question-answer pairs that are directly \
and unambiguously answerable from the provided text alone.

Respond with ONLY a JSON array — no prose, no markdown, no code fences.
Each element must have exactly two string keys:
  "question"         — a specific, factual question
  "reference_answer" — the correct answer drawn verbatim or closely paraphrased \
from the text"""

_JUDGE_SYSTEM = """\
You are a strict evaluator of question-answering systems. Your job is to score a \
RAG-generated answer against a reference answer using the rubric below.

Scoring rubric — apply it critically, not charitably:
  5 = perfectly correct and complete; no meaningful omissions
  4 = correct with only minor gaps that do not affect the core answer
  3 = partially correct; contains meaningful gaps or minor errors — this is NOT a good score
  2 = mostly wrong; the correct information is largely absent or misrepresented
  1 = completely wrong or hallucinated; bears no resemblance to the reference

Instructions:
- Compare factual content, not phrasing.
- If the RAG answer omits key facts from the reference, penalise accordingly.
- Score 3 means the answer failed in a meaningful way.
- Do not give benefit of the doubt for vague or incomplete answers.

Respond with ONLY a JSON object — no prose, no markdown, no code fences:
  {"score": <integer 1-5>, "rationale": "<one sentence>"}"""


def generate_synthetic_qa(chunks: list[dict], n: int = 5) -> list[SyntheticQA]:
    """Ask the LLM to produce n factual Q&A pairs from document chunks.

    Raises ValueError if the model returns unparseable JSON or if no items
    pass schema validation (both fields present and non-empty strings).
    """
    context_chunks = chunks[:_MAX_CONTEXT_CHUNKS]
    context = "\n---\n".join(
        f"[p. {c['page_num']}] {c['text']}" for c in context_chunks
    )
    user = (
        f"Document excerpts:\n\n{context}\n\n"
        f"Generate exactly {n} factual questions answerable from these excerpts. "
        f"Return a JSON array of {n} objects, each with keys "
        f'"question" and "reference_answer".'
    )

    raw = _llm(_QA_SYSTEM, user)

    try:
        parsed = json.loads(_extract_json(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned malformed JSON for synthetic Q&A generation.\n"
            f"Raw response: {raw[:300]}"
        ) from exc

    if not isinstance(parsed, list):
        raise ValueError(
            f"Expected a JSON array, got {type(parsed).__name__}. "
            f"Raw response: {raw[:300]}"
        )

    valid = [item for item in parsed if (_validate_qa_item(item) is not None)]
    pairs = [_validate_qa_item(item) for item in valid]  # type: ignore[misc]

    if not pairs:
        raise ValueError(
            f"No valid Q&A items found in LLM response (expected keys: "
            f"'question', 'reference_answer'). Raw: {raw[:300]}"
        )

    return pairs  # type: ignore[return-value]


def judge_answer(qa: SyntheticQA, rag_answer: str) -> JudgeResult:
    """Score rag_answer against qa.reference_answer using LLM-as-judge.

    Returns a JudgeResult with score ∈ [1, 5] and a one-line rationale.
    Raises ValueError if the model returns unparseable or out-of-range output.
    """
    user = (
        f"Question: {qa.question}\n\n"
        f"Reference answer: {qa.reference_answer}\n\n"
        f"RAG answer: {rag_answer}"
    )

    raw = _llm(_JUDGE_SYSTEM, user, max_tokens=256)

    try:
        parsed = json.loads(_extract_json(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Judge returned malformed JSON.\nRaw response: {raw[:300]}"
        ) from exc

    score = parsed.get("score")
    rationale = parsed.get("rationale", "")

    if not isinstance(score, int) or not (1 <= score <= 5):
        raise ValueError(
            f"Judge score must be an integer 1–5, got {score!r}. "
            f"Raw response: {raw[:300]}"
        )
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"Judge rationale must be a non-empty string. Got: {rationale!r}")

    return JudgeResult(
        question=qa.question,
        rag_answer=rag_answer,
        reference_answer=qa.reference_answer,
        score=score,
        rationale=rationale.strip(),
    )


def run_evaluation(
    chunks: list[dict], store, n_synthetic: int = 5
) -> EvalReport:
    """Generate synthetic Q&A pairs, run the full RAG pipeline on each question,
    judge every answer, and return an EvalReport.

    The store argument is passed through to retrieve(); it must already contain
    the ingested document.
    """
    pairs = generate_synthetic_qa(chunks, n=n_synthetic)

    results: list[JudgeResult] = []
    for qa in pairs:
        retrieved = retrieve(qa.question, store)
        gen_result = generate_answer(qa.question, retrieved)
        judgment = judge_answer(qa, gen_result.answer)
        results.append(judgment)

    mean = sum(r.score for r in results) / len(results) if results else 0.0
    return EvalReport(mean_score=mean, results=results)
