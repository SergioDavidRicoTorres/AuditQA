"""Embedding generation and chunk retrieval with term-overlap reranking."""

from __future__ import annotations

import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from auditqa.store import VectorStore

_MODEL_NAME = "all-MiniLM-L6-v2"
_BOOST_WEIGHT = 0.3
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "and", "or", "but", "not",
    "it", "its", "this", "that", "by", "from", "as", "into", "has", "have",
})


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load all-MiniLM-L6-v2 once; subsequent calls return the cached instance."""
    return SentenceTransformer(_MODEL_NAME)


def embed(text: str) -> list[float]:
    """Return a normalised embedding vector for text."""
    return get_embedder().encode(text, normalize_embeddings=True).tolist()


def _term_overlap_boost(query: str, chunk_text: str) -> float:
    """Fraction of meaningful query terms that appear as words in chunk_text.

    Filters stopwords and tokens shorter than 3 characters so short, common
    words don't inflate the score.
    """
    query_terms = {
        t.lower()
        for t in re.findall(r"\w+", query)
        if len(t) > 2 and t.lower() not in _STOPWORDS
    }
    if not query_terms:
        return 0.0
    chunk_words = set(re.findall(r"\w+", chunk_text.lower()))
    hits = sum(1 for term in query_terms if term in chunk_words)
    return hits / len(query_terms)


def retrieve(question: str, store: VectorStore, n_results: int = 5) -> list[dict]:
    """Return the top-3 chunks most relevant to question.

    Step 1 — cosine search: fetch up to n_results candidates from the store.
    Step 2 — rerank: add a term-overlap boost so chunks that contain the
              query vocabulary are promoted even when their embedding score
              is slightly lower.
    Step 3 — return the top-3 by combined score, each dict carrying both
              'score' (cosine similarity) and 'rerank_score'.
    """
    candidates = store.query(question, n_results=n_results)
    if not candidates:
        return []

    for chunk in candidates:
        boost = _term_overlap_boost(question, chunk["text"])
        chunk["rerank_score"] = chunk["score"] + _BOOST_WEIGHT * boost

    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:3]
