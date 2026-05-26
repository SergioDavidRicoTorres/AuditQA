"""Tests for synthetic Q&A generation and LLM-as-judge evaluation.

All LLM calls are mocked — tests validate parsing, schema handling, scoring
aggregation, and failure flagging without hitting the Anthropic API.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, call, patch

import pytest

from auditqa.evaluation import (
    EvalReport,
    JudgeResult,
    SyntheticQA,
    _extract_json,
    _validate_qa_item,
    generate_synthetic_qa,
    judge_answer,
    run_evaluation,
)


# ---------------------------------------------------------------------------
# Fixtures / shared data
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS = [
    {"text": "The standard requires full compliance by Q4.", "page_num": 1, "chunk_index": 0, "score": 0.9},
    {"text": "The internal audit team is responsible.", "page_num": 2, "chunk_index": 1, "score": 0.8},
]

VALID_QA_JSON = json.dumps([
    {"question": "What does the standard require?", "reference_answer": "Full compliance by Q4."},
    {"question": "Who is responsible for the audit?", "reference_answer": "The internal audit team."},
])

VALID_JUDGE_JSON = json.dumps({"score": 4, "rationale": "Correct with a minor omission."})


def make_judge_result(score: int, question: str = "Q?") -> JudgeResult:
    return JudgeResult(
        question=question,
        rag_answer="some answer",
        reference_answer="reference",
        score=score,
        rationale="test rationale",
    )


# ---------------------------------------------------------------------------
# _extract_json helper
# ---------------------------------------------------------------------------

def test_extract_json_passthrough_for_plain_json() -> None:
    raw = '{"score": 3, "rationale": "ok"}'
    assert _extract_json(raw) == raw


def test_extract_json_strips_markdown_fences() -> None:
    raw = "```json\n[{\"question\": \"Q?\"}]\n```"
    result = _extract_json(raw)
    assert result == '[{"question": "Q?"}]'


def test_extract_json_strips_fences_without_language_tag() -> None:
    raw = "```\n{\"score\": 5}\n```"
    assert _extract_json(raw) == '{"score": 5}'


# ---------------------------------------------------------------------------
# _validate_qa_item helper
# ---------------------------------------------------------------------------

def test_validate_qa_item_returns_synthetic_qa_for_valid_dict() -> None:
    item = {"question": "What is required?", "reference_answer": "Full compliance."}
    result = _validate_qa_item(item)
    assert result is not None
    assert result.question == "What is required?"
    assert result.reference_answer == "Full compliance."


def test_validate_qa_item_returns_none_for_missing_key() -> None:
    assert _validate_qa_item({"question": "Q?"}) is None
    assert _validate_qa_item({"reference_answer": "A."}) is None


def test_validate_qa_item_returns_none_for_non_dict() -> None:
    assert _validate_qa_item("a string") is None
    assert _validate_qa_item(42) is None


def test_validate_qa_item_returns_none_for_empty_strings() -> None:
    assert _validate_qa_item({"question": "", "reference_answer": "A."}) is None
    assert _validate_qa_item({"question": "Q?", "reference_answer": "  "}) is None


# ---------------------------------------------------------------------------
# generate_synthetic_qa
# ---------------------------------------------------------------------------

def test_generate_synthetic_qa_parses_valid_json() -> None:
    with patch("auditqa.evaluation._llm", return_value=VALID_QA_JSON):
        pairs = generate_synthetic_qa(SAMPLE_CHUNKS, n=2)

    assert len(pairs) == 2
    assert all(isinstance(p, SyntheticQA) for p in pairs)
    assert pairs[0].question == "What does the standard require?"
    assert pairs[0].reference_answer == "Full compliance by Q4."
    assert pairs[1].question == "Who is responsible for the audit?"


def test_generate_synthetic_qa_accepts_markdown_wrapped_json() -> None:
    wrapped = f"```json\n{VALID_QA_JSON}\n```"
    with patch("auditqa.evaluation._llm", return_value=wrapped):
        pairs = generate_synthetic_qa(SAMPLE_CHUNKS, n=2)
    assert len(pairs) == 2


def test_generate_synthetic_qa_handles_malformed_json() -> None:
    """Unparseable JSON must raise ValueError, not a raw JSONDecodeError."""
    with patch("auditqa.evaluation._llm", return_value="this is not json at all"):
        with pytest.raises(ValueError, match="malformed JSON"):
            generate_synthetic_qa(SAMPLE_CHUNKS, n=2)


def test_generate_synthetic_qa_raises_when_response_is_not_a_list() -> None:
    with patch("auditqa.evaluation._llm", return_value='{"question": "Q?"}'):
        with pytest.raises(ValueError, match="JSON array"):
            generate_synthetic_qa(SAMPLE_CHUNKS, n=2)


def test_generate_synthetic_qa_validates_schema_missing_keys() -> None:
    """Items missing required keys must be dropped; if none survive, raise."""
    bad_items = json.dumps([
        {"q": "wrong key", "ans": "wrong key"},
        {"question": "Only question, no answer key"},
    ])
    with patch("auditqa.evaluation._llm", return_value=bad_items):
        with pytest.raises(ValueError, match="No valid Q&A items"):
            generate_synthetic_qa(SAMPLE_CHUNKS, n=2)


def test_generate_synthetic_qa_filters_invalid_items_keeps_valid() -> None:
    """Valid items survive even when mixed with invalid ones."""
    mixed = json.dumps([
        {"question": "Valid question?", "reference_answer": "Valid answer."},
        {"bad_key": "no question or answer here"},
    ])
    with patch("auditqa.evaluation._llm", return_value=mixed):
        pairs = generate_synthetic_qa(SAMPLE_CHUNKS, n=2)
    assert len(pairs) == 1
    assert pairs[0].question == "Valid question?"


def test_generate_synthetic_qa_passes_correct_n_to_prompt() -> None:
    """The prompt sent to the LLM must mention the requested n."""
    with patch("auditqa.evaluation._llm", return_value=VALID_QA_JSON) as mock_llm:
        generate_synthetic_qa(SAMPLE_CHUNKS, n=2)
    _, user_arg = mock_llm.call_args.args
    assert "2" in user_arg


# ---------------------------------------------------------------------------
# judge_answer
# ---------------------------------------------------------------------------

def test_judge_returns_correct_score_and_rationale() -> None:
    qa = SyntheticQA(question="What is required?", reference_answer="Full compliance.")
    with patch("auditqa.evaluation._llm", return_value=VALID_JUDGE_JSON):
        result = judge_answer(qa, "The standard requires compliance.")

    assert result.score == 4
    assert result.rationale == "Correct with a minor omission."
    assert result.question == qa.question
    assert result.reference_answer == qa.reference_answer


def test_judge_score_is_in_valid_range() -> None:
    qa = SyntheticQA(question="Q?", reference_answer="R.")
    for score in range(1, 6):
        payload = json.dumps({"score": score, "rationale": "Rationale here."})
        with patch("auditqa.evaluation._llm", return_value=payload):
            result = judge_answer(qa, "rag answer")
        assert 1 <= result.score <= 5


def test_judge_raises_on_malformed_json() -> None:
    qa = SyntheticQA(question="Q?", reference_answer="R.")
    with patch("auditqa.evaluation._llm", return_value="not json"):
        with pytest.raises(ValueError, match="malformed JSON"):
            judge_answer(qa, "answer")


def test_judge_raises_on_out_of_range_score() -> None:
    qa = SyntheticQA(question="Q?", reference_answer="R.")
    bad_payload = json.dumps({"score": 6, "rationale": "Perfect."})
    with patch("auditqa.evaluation._llm", return_value=bad_payload):
        with pytest.raises(ValueError, match="score must be an integer 1–5"):
            judge_answer(qa, "answer")


def test_judge_raises_on_missing_rationale() -> None:
    qa = SyntheticQA(question="Q?", reference_answer="R.")
    bad_payload = json.dumps({"score": 3})
    with patch("auditqa.evaluation._llm", return_value=bad_payload):
        with pytest.raises(ValueError, match="rationale"):
            judge_answer(qa, "answer")


def test_judge_accepts_markdown_wrapped_json() -> None:
    qa = SyntheticQA(question="Q?", reference_answer="R.")
    wrapped = f"```json\n{VALID_JUDGE_JSON}\n```"
    with patch("auditqa.evaluation._llm", return_value=wrapped):
        result = judge_answer(qa, "rag answer")
    assert result.score == 4


# ---------------------------------------------------------------------------
# EvalReport — aggregation and failure flagging (no mocks needed)
# ---------------------------------------------------------------------------

def test_eval_report_mean_score_is_correct() -> None:
    results = [make_judge_result(s) for s in [5, 4, 3, 2, 1]]
    report = EvalReport(mean_score=sum(r.score for r in results) / len(results), results=results)
    assert report.mean_score == pytest.approx(3.0)


def test_eval_report_mean_score_single_result() -> None:
    results = [make_judge_result(5)]
    report = EvalReport(mean_score=5.0, results=results)
    assert report.mean_score == pytest.approx(5.0)


def test_eval_report_failures_contains_scores_lte_2() -> None:
    results = [make_judge_result(s) for s in [5, 3, 2, 1, 4]]
    report = EvalReport(mean_score=3.0, results=results)
    assert len(report.failures) == 2
    assert all(r.score <= 2 for r in report.failures)


def test_eval_report_no_failures_when_all_scores_above_2() -> None:
    results = [make_judge_result(s) for s in [3, 4, 5]]
    report = EvalReport(mean_score=4.0, results=results)
    assert report.failures == []


def test_eval_report_boundary_score_2_is_a_failure() -> None:
    results = [make_judge_result(2)]
    report = EvalReport(mean_score=2.0, results=results)
    assert len(report.failures) == 1


def test_eval_report_boundary_score_3_is_not_a_failure() -> None:
    results = [make_judge_result(3)]
    report = EvalReport(mean_score=3.0, results=results)
    assert report.failures == []


# ---------------------------------------------------------------------------
# run_evaluation — wires together all components (all callees mocked)
# ---------------------------------------------------------------------------

def _make_gen_result(answer: str) -> MagicMock:
    r = MagicMock()
    r.answer = answer
    return r


def test_run_evaluation_returns_report_with_correct_mean() -> None:
    pairs = [SyntheticQA("Q1", "R1"), SyntheticQA("Q2", "R2"), SyntheticQA("Q3", "R3")]
    judge_results = [make_judge_result(s) for s in [5, 3, 1]]

    with (
        patch("auditqa.evaluation.generate_synthetic_qa", return_value=pairs),
        patch("auditqa.evaluation.retrieve", return_value=[]),
        patch("auditqa.evaluation.generate_answer", side_effect=[_make_gen_result(f"A{i}") for i in range(3)]),
        patch("auditqa.evaluation.judge_answer", side_effect=judge_results),
    ):
        report = run_evaluation(SAMPLE_CHUNKS, store=MagicMock(), n_synthetic=3)

    assert report.mean_score == pytest.approx((5 + 3 + 1) / 3)
    assert len(report.results) == 3


def test_run_evaluation_flags_failures_correctly() -> None:
    pairs = [SyntheticQA("Q1", "R1"), SyntheticQA("Q2", "R2")]
    judge_results = [make_judge_result(2), make_judge_result(5)]

    with (
        patch("auditqa.evaluation.generate_synthetic_qa", return_value=pairs),
        patch("auditqa.evaluation.retrieve", return_value=[]),
        patch("auditqa.evaluation.generate_answer", side_effect=[_make_gen_result("A1"), _make_gen_result("A2")]),
        patch("auditqa.evaluation.judge_answer", side_effect=judge_results),
    ):
        report = run_evaluation(SAMPLE_CHUNKS, store=MagicMock(), n_synthetic=2)

    assert len(report.failures) == 1
    assert report.failures[0].score == 2


def test_run_evaluation_calls_retrieve_once_per_question() -> None:
    pairs = [SyntheticQA("Q1", "R1"), SyntheticQA("Q2", "R2")]

    with (
        patch("auditqa.evaluation.generate_synthetic_qa", return_value=pairs),
        patch("auditqa.evaluation.retrieve", return_value=[]) as mock_retrieve,
        patch("auditqa.evaluation.generate_answer", return_value=_make_gen_result("A")),
        patch("auditqa.evaluation.judge_answer", side_effect=[make_judge_result(4), make_judge_result(3)]),
    ):
        run_evaluation(SAMPLE_CHUNKS, store=MagicMock(), n_synthetic=2)

    assert mock_retrieve.call_count == 2


def test_run_evaluation_passes_rag_answer_to_judge() -> None:
    """judge_answer must receive the answer text from generate_answer, not the QA reference."""
    pairs = [SyntheticQA("Q1", "R1")]

    with (
        patch("auditqa.evaluation.generate_synthetic_qa", return_value=pairs),
        patch("auditqa.evaluation.retrieve", return_value=[]),
        patch("auditqa.evaluation.generate_answer", return_value=_make_gen_result("the rag answer")),
        patch("auditqa.evaluation.judge_answer", return_value=make_judge_result(4)) as mock_judge,
    ):
        run_evaluation(SAMPLE_CHUNKS, store=MagicMock(), n_synthetic=1)

    _, rag_answer_arg = mock_judge.call_args.args
    assert rag_answer_arg == "the rag answer"
