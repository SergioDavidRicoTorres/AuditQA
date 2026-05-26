"""Tests for the vector store and retrieval/reranking layer."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest

from auditqa.ingestion import Chunk
from auditqa.retrieval import _term_overlap_boost, retrieve
from auditqa.store import VectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fresh_store() -> VectorStore:
    """Create a VectorStore with a unique collection name so tests don't share state.

    EphemeralClient() is a process-level singleton in ChromaDB — all instances
    share the same in-memory backend. Unique collection names give each test a
    clean, isolated namespace.
    """
    return VectorStore(collection_name=f"test_{uuid.uuid4().hex}")


def make_chunk(
    text: str,
    *,
    page_num: int = 1,
    chunk_index: int = 0,
    source: str = "test.txt",
    char_start: int = 0,
) -> Chunk:
    return Chunk(
        text=text,
        page_num=page_num,
        chunk_index=chunk_index,
        source_file=source,
        char_start=char_start,
    )


def fake_embed(vectors: dict[str, list[float]]):
    """Return a callable that maps text → vector from the given dict.

    All vectors must share the same dimension. Unknown text returns a zero vector
    of the same dimension.
    """
    dim = next(iter(vectors.values()), [0.0]).__len__()

    def _embed(text: str) -> list[float]:
        return vectors.get(text, [0.0] * dim)

    return _embed


# ---------------------------------------------------------------------------
# VectorStore — basic operations
# ---------------------------------------------------------------------------

def test_empty_store_query_returns_empty_list() -> None:
    store = fresh_store()
    assert store.query("anything") == []


def test_add_and_query_returns_chunk() -> None:
    chunk = make_chunk("Audit compliance findings for Q4.", chunk_index=0)
    vectors = {
        chunk.text: [1.0, 0.0, 0.0],
        "audit compliance": [1.0, 0.0, 0.0],
    }
    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks([chunk])
        results = store.query("audit compliance")

    assert len(results) == 1
    assert results[0]["text"] == chunk.text
    assert results[0]["page_num"] == 1
    assert "score" in results[0]


def test_result_carries_all_metadata_fields() -> None:
    chunk = make_chunk("Internal control assessment.", chunk_index=3, page_num=2, char_start=42)
    vectors = {chunk.text: [1.0, 0.0, 0.0], "control": [1.0, 0.0, 0.0]}
    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks([chunk])
        results = store.query("control")

    r = results[0]
    assert r["page_num"] == 2
    assert r["chunk_index"] == 3
    assert r["source_file"] == "test.txt"
    assert r["char_start"] == 42


def test_reingestion_does_not_duplicate_chunks() -> None:
    """add_chunks called twice with the same chunk must not double the result count."""
    chunk = make_chunk("Regulatory requirements overview.", chunk_index=0)
    vectors = {chunk.text: [1.0, 0.0, 0.0], "regulatory": [1.0, 0.0, 0.0]}
    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks([chunk])
        store.add_chunks([chunk])
        results = store.query("regulatory", n_results=10)

    assert len(results) == 1, f"Expected 1 result after re-ingestion, got {len(results)}"


def test_reset_clears_all_chunks() -> None:
    chunk = make_chunk("Internal control assessment.", chunk_index=0)
    vectors = {chunk.text: [1.0, 0.0, 0.0], "control": [1.0, 0.0, 0.0]}
    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks([chunk])
        store.reset()
        results = store.query("control")

    assert results == []


def test_query_n_results_limit_is_respected() -> None:
    chunks = [make_chunk(f"Chunk {i} about findings.", chunk_index=i) for i in range(5)]
    # Give each chunk a distinct orthogonal-ish vector so they're all retrievable
    vecs = [[float(j == i % 3) for j in range(3)] for i in range(5)]
    vectors = {c.text: vecs[i] for i, c in enumerate(chunks)}
    vectors["query"] = [1.0, 0.0, 0.0]
    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks(chunks)
        results = store.query("query", n_results=2)

    assert len(results) <= 2


# ---------------------------------------------------------------------------
# _term_overlap_boost — unit tests (no I/O, no mocks needed)
# ---------------------------------------------------------------------------

def test_boost_is_one_when_all_terms_present() -> None:
    boost = _term_overlap_boost(
        "compliance audit standard",
        "The compliance audit standard requires careful review.",
    )
    assert boost == pytest.approx(1.0)


def test_boost_is_zero_when_no_terms_present() -> None:
    boost = _term_overlap_boost(
        "compliance audit standard",
        "Quarterly revenue grew by twelve percent this period.",
    )
    assert boost == pytest.approx(0.0)


def test_boost_is_partial_for_partial_match() -> None:
    # query has 2 meaningful terms: "audit", "findings"
    # chunk contains "audit" but not "findings"
    boost = _term_overlap_boost("audit findings", "The audit process was reviewed.")
    assert 0.0 < boost < 1.0


def test_boost_ignores_stopwords() -> None:
    # "the", "is", "for" are all stopwords — nothing meaningful left
    boost = _term_overlap_boost("the is for", "Anything at all in this text.")
    assert boost == pytest.approx(0.0)


def test_boost_is_case_insensitive() -> None:
    boost_lower = _term_overlap_boost("compliance", "compliance review")
    boost_upper = _term_overlap_boost("Compliance", "COMPLIANCE REVIEW")
    assert boost_lower == boost_upper


# ---------------------------------------------------------------------------
# retrieve() — reranker logic (store.query mocked)
# ---------------------------------------------------------------------------

def test_retrieve_empty_store_returns_empty() -> None:
    store = MagicMock(spec=VectorStore)
    store.query.return_value = []
    assert retrieve("any question", store) == []


def test_retrieve_returns_at_most_three_results() -> None:
    store = MagicMock(spec=VectorStore)
    store.query.return_value = [
        {"text": f"Candidate {i}.", "score": 0.9 - i * 0.05,
         "page_num": 1, "chunk_index": i, "source_file": "doc.txt", "char_start": 0}
        for i in range(5)
    ]
    results = retrieve("candidate question", store)
    assert len(results) <= 3


def test_retrieve_result_carries_rerank_score() -> None:
    store = MagicMock(spec=VectorStore)
    store.query.return_value = [
        {"text": "Audit finding on page one.", "score": 0.8,
         "page_num": 1, "chunk_index": 0, "source_file": "doc.txt", "char_start": 0}
    ]
    results = retrieve("audit", store)
    assert "rerank_score" in results[0]


def test_retrieve_reranker_promotes_term_rich_chunk() -> None:
    """A chunk with lower cosine score but full term overlap should rank above
    one with higher cosine score but no matching terms."""
    store = MagicMock(spec=VectorStore)
    query = "compliance audit standard requirements"

    # chunk_A: highest raw cosine score, zero term overlap
    # chunk_B: lower cosine score, full term overlap
    # Expected rerank_scores:
    #   A = 0.92 + 0.3 * 0.0 = 0.92
    #   B = 0.65 + 0.3 * 1.0 = 0.95  ← should win
    store.query.return_value = [
        {
            "text": "General financial information without matching vocabulary.",
            "score": 0.92,
            "page_num": 1, "chunk_index": 0, "source_file": "doc.txt", "char_start": 0,
        },
        {
            "text": "The compliance audit standard outlines requirements for internal review.",
            "score": 0.65,
            "page_num": 2, "chunk_index": 1, "source_file": "doc.txt", "char_start": 100,
        },
    ]

    results = retrieve(query, store)

    assert results[0]["chunk_index"] == 1, (
        "Term-rich chunk (index 1, score 0.95) should rank above "
        "high-cosine chunk (index 0, score 0.92)"
    )


def test_retrieve_scores_are_descending() -> None:
    store = MagicMock(spec=VectorStore)
    store.query.return_value = [
        {"text": f"Chunk {i} about compliance.", "score": 0.9 - i * 0.1,
         "page_num": 1, "chunk_index": i, "source_file": "doc.txt", "char_start": 0}
        for i in range(4)
    ]
    results = retrieve("compliance", store)
    scores = [r["rerank_score"] for r in results]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# retrieve() — integration with real VectorStore (embed mocked)
# ---------------------------------------------------------------------------

def test_retrieve_relevance_order_with_real_store() -> None:
    """End-to-end: controlled mock embeddings prove that the most relevant
    chunk (by cosine + term overlap) surfaces at position 0."""
    query = "internal audit compliance review"

    chunks = [
        make_chunk(
            "The internal audit compliance review process ensures standards are met.",
            chunk_index=0,
        ),
        make_chunk(
            "Quarterly earnings report shows revenue growth of twelve percent.",
            chunk_index=1,
        ),
        make_chunk(
            "The weather forecast predicts rain for the upcoming weekend.",
            chunk_index=2,
        ),
    ]

    # chunk_0 shares direction with query → cosine sim = 1.0
    # chunk_1 partially similar → cosine sim = 0.6
    # chunk_2 orthogonal → cosine sim = 0.0
    vectors = {
        chunks[0].text: [1.0, 0.0, 0.0],
        chunks[1].text: [0.6, 0.8, 0.0],   # already unit-length
        chunks[2].text: [0.0, 0.0, 1.0],
        query: [1.0, 0.0, 0.0],
    }

    with patch("auditqa.retrieval.embed", side_effect=fake_embed(vectors)):
        store = fresh_store()
        store.add_chunks(chunks)
        results = retrieve(query, store)

    assert results, "Expected non-empty results"
    assert results[0]["chunk_index"] == 0, (
        "chunk_0 should rank first: cosine_sim=1.0 + full term overlap"
    )
    # Verify descending order
    scores = [r["rerank_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
