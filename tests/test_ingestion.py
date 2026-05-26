"""Tests for document parsing and chunking."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from auditqa.ingestion import (
    TARGET_TOKENS,
    Chunk,
    _count_tokens,
    chunk_document,
    ingest,
    load_document,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pages(content_per_page: list[str]) -> list[tuple[int, str]]:
    return [(i + 1, text) for i, text in enumerate(content_per_page)]


def mock_pdf(pages_text: list[str]):
    """Return a context-manager mock for pdfplumber.open with given page texts."""
    fake_pages = []
    for text in pages_text:
        p = MagicMock()
        p.extract_text.return_value = text
        fake_pages.append(p)
    pdf = MagicMock()
    pdf.__enter__ = MagicMock(return_value=pdf)
    pdf.__exit__ = MagicMock(return_value=False)
    pdf.pages = fake_pages
    return pdf


# ---------------------------------------------------------------------------
# load_document
# ---------------------------------------------------------------------------

def test_load_plain_text_returns_single_page(tmp_path: Path) -> None:
    f = tmp_path / "doc.txt"
    f.write_text("Hello world.\n\nSecond paragraph.", encoding="utf-8")
    pages = load_document(f)
    assert len(pages) == 1
    assert pages[0][0] == 1
    assert "Hello world" in pages[0][1]
    assert "Second paragraph" in pages[0][1]


def test_load_pdf_returns_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.touch()
    with patch("auditqa.ingestion.pdfplumber.open", return_value=mock_pdf([
        "Page one content.",
        "Page two content.",
        "Page three content.",
    ])):
        pages = load_document(pdf_path)
    assert pages == [
        (1, "Page one content."),
        (2, "Page two content."),
        (3, "Page three content."),
    ]


def test_load_unsupported_format_raises(tmp_path: Path) -> None:
    f = tmp_path / "doc.docx"
    f.touch()
    with pytest.raises(ValueError, match="Unsupported"):
        load_document(f)


# ---------------------------------------------------------------------------
# chunk_document — metadata correctness
# ---------------------------------------------------------------------------

def test_chunks_carry_required_metadata() -> None:
    pages = make_pages(["Short paragraph one.\n\nShort paragraph two."])
    chunks = chunk_document(pages, "test.txt")
    assert chunks
    for chunk in chunks:
        assert isinstance(chunk.page_num, int)
        assert isinstance(chunk.chunk_index, int)
        assert isinstance(chunk.source_file, str)
        assert isinstance(chunk.char_start, int)
        assert chunk.source_file == "test.txt"
        assert chunk.char_start >= 0


def test_chunk_indices_are_sequential_across_pages() -> None:
    pages = make_pages([
        "Page one paragraph.\n\nAnother paragraph here.",
        "Page two paragraph.\n\nMore content here.",
    ])
    chunks = chunk_document(pages, "test.txt")
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_three_page_pdf_chunks_carry_correct_page_num() -> None:
    """Chunks produced from each page must carry that page's page_num."""
    pages = [
        (1, "Alpha content on page one. Audit findings from the first section."),
        (2, "Beta content on page two. More findings from the second section."),
        (3, "Gamma content on page three. Final observations from third section."),
    ]
    chunks = chunk_document(pages, "report.pdf")
    assert chunks

    page_to_chunks: dict[int, list[Chunk]] = {1: [], 2: [], 3: []}
    for chunk in chunks:
        page_to_chunks[chunk.page_num].append(chunk)

    assert page_to_chunks[1], "Expected chunks from page 1"
    assert page_to_chunks[2], "Expected chunks from page 2"
    assert page_to_chunks[3], "Expected chunks from page 3"

    # Spot-check: text in page-1 chunks should come from page 1 source
    for chunk in page_to_chunks[1]:
        assert "Alpha" in chunk.text or "Audit" in chunk.text or "first" in chunk.text

    for chunk in page_to_chunks[2]:
        assert "Beta" in chunk.text or "More" in chunk.text or "second" in chunk.text


# ---------------------------------------------------------------------------
# chunk_document — paragraph boundary respect
# ---------------------------------------------------------------------------

def test_chunks_respect_paragraph_boundaries() -> None:
    """Two paragraphs totalling >TARGET_TOKENS must not be merged into one chunk."""
    para_a = " ".join(["wordA"] * 110)   # 110 tokens
    para_b = " ".join(["wordB"] * 110)   # 110 tokens — 220 together > TARGET
    pages = make_pages([f"{para_a}\n\n{para_b}"])
    chunks = chunk_document(pages, "test.txt")

    # At least one chunk must contain only wordA tokens (no wordB)
    assert any(
        "wordA" in c.text and "wordB" not in c.text for c in chunks
    ), "Expected a chunk containing only paragraph A"


# ---------------------------------------------------------------------------
# chunk_document — sentence fallback
# ---------------------------------------------------------------------------

def test_long_paragraph_falls_back_to_sentence_split() -> None:
    """A single paragraph exceeding TARGET_TOKENS must be split into multiple chunks."""
    # 30 sentences × ~8 tokens each ≈ 240 tokens — exceeds TARGET_TOKENS
    long_para = ". ".join(
        ["This sentence contains about eight distinct tokens"] * 30
    ) + "."
    pages = make_pages([long_para])
    chunks = chunk_document(pages, "test.txt")
    assert len(chunks) > 1, "Oversized paragraph should yield multiple chunks"


def test_no_chunk_exceeds_220_tokens() -> None:
    """No chunk may exceed 220 tokens (target 200 + one sentence of headroom)."""
    # Mix of short paragraphs, one oversized paragraph, and a plain-text page
    sentences_page = " ".join(
        [f"Sentence {i} is about an audit finding." for i in range(50)]
    )
    long_para = " ".join(["word"] * 250)   # single paragraph, 250 tokens
    mixed_page = f"Short intro.\n\n{long_para}\n\nShort outro."

    pages = [
        (1, sentences_page),
        (2, mixed_page),
        (3, sentences_page),
    ]
    chunks = chunk_document(pages, "report.pdf")
    for chunk in chunks:
        n = _count_tokens(chunk.text)
        assert n <= 220, (
            f"Chunk {chunk.chunk_index} on page {chunk.page_num} has {n} tokens"
        )


# ---------------------------------------------------------------------------
# chunk_document — overlap
# ---------------------------------------------------------------------------

def test_chunk_overlap_is_preserved() -> None:
    """Sentences near the chunk boundary should appear in both adjacent chunks."""
    # 60 sentences × ~7 tokens each ≈ 420 tokens → at least 2 chunks
    sentences = [
        f"Finding {i} relates to compliance standard seven." for i in range(60)
    ]
    text = " ".join(sentences)
    pages = make_pages([text])
    chunks = chunk_document(pages, "test.txt")

    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test overlap")

    # Extract sentence numbers from each chunk
    def sentence_ids(chunk_text: str) -> set[int]:
        return {int(m) for m in re.findall(r'Finding (\d+)', chunk_text)}

    ids_0 = sentence_ids(chunks[0].text)
    ids_1 = sentence_ids(chunks[1].text)
    shared = ids_0 & ids_1

    assert shared, (
        f"Expected overlapping sentences between chunks 0 and 1. "
        f"Chunk 0 sentences: {sorted(ids_0)[-5:]}, Chunk 1 sentences: {sorted(ids_1)[:5]}"
    )


# ---------------------------------------------------------------------------
# ingest (integration)
# ---------------------------------------------------------------------------

def test_ingest_plain_text_end_to_end(tmp_path: Path) -> None:
    """ingest() on a .txt file returns Chunks with source_file set to the path."""
    content = "\n\n".join([f"Paragraph {i} with some audit content." for i in range(5)])
    f = tmp_path / "report.txt"
    f.write_text(content, encoding="utf-8")

    chunks = ingest(f)
    assert chunks
    assert all(c.source_file == str(f) for c in chunks)
    assert all(c.page_num == 1 for c in chunks)
