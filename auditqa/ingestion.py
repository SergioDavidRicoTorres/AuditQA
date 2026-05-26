"""PDF/text parsing and semantic chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

TARGET_TOKENS = 200
OVERLAP_TOKENS = 20

_PARA_SEP = re.compile(r'\n\n+')
_SENT_SEP = re.compile(r'(?<=[.!?])\s+')


@dataclass
class Chunk:
    text: str
    page_num: int
    chunk_index: int
    source_file: str
    char_start: int


def _count_tokens(text: str) -> int:
    return len(text.split())


def _paragraphs_with_positions(text: str) -> list[tuple[str, int]]:
    """Split on double newlines; return (stripped_text, char_start) pairs."""
    result: list[tuple[str, int]] = []
    pos = 0
    for m in _PARA_SEP.finditer(text):
        seg = text[pos : m.start()]
        stripped = seg.strip()
        if stripped:
            leading = len(seg) - len(seg.lstrip())
            result.append((stripped, pos + leading))
        pos = m.end()
    remainder = text[pos:]
    stripped = remainder.strip()
    if stripped:
        leading = len(remainder) - len(remainder.lstrip())
        result.append((stripped, pos + leading))
    return result


def _sentences_with_positions(text: str, base: int) -> list[tuple[str, int]]:
    """Split text into sentences; return (sentence, absolute_char_start) pairs."""
    result: list[tuple[str, int]] = []
    pos = 0
    for m in _SENT_SEP.finditer(text):
        seg = text[pos : m.start()].strip()
        if seg:
            result.append((seg, base + pos))
        pos = m.end()
    remainder = text[pos:].strip()
    if remainder:
        result.append((remainder, base + pos))
    return result or [(text.strip(), base)]


def _word_groups_with_positions(text: str, base: int) -> list[tuple[str, int]]:
    """Last-resort word-level split so no unit exceeds TARGET_TOKENS."""
    words = text.split()
    groups: list[tuple[str, int]] = []
    consumed_chars = 0
    for i in range(0, len(words), TARGET_TOKENS):
        group = " ".join(words[i : i + TARGET_TOKENS])
        groups.append((group, base + consumed_chars))
        consumed_chars += len(group) + 1
    return groups


def _decompose_page(text: str) -> list[tuple[str, int]]:
    """Return (unit_text, char_start) pairs for a single page.

    Splits on paragraphs first; falls back to sentences for oversized paragraphs;
    falls back to word groups for oversized sentences.
    """
    units: list[tuple[str, int]] = []
    for para, para_start in _paragraphs_with_positions(text):
        if _count_tokens(para) <= TARGET_TOKENS:
            units.append((para, para_start))
        else:
            for sent, sent_start in _sentences_with_positions(para, para_start):
                if _count_tokens(sent) <= TARGET_TOKENS:
                    units.append((sent, sent_start))
                else:
                    units.extend(_word_groups_with_positions(sent, sent_start))
    return units


def _pack_units(
    units: list[tuple[str, int]],
    page_num: int,
    source_file: str,
    first_chunk_index: int,
) -> list[Chunk]:
    """Pack units into Chunks with TARGET_TOKENS target and OVERLAP_TOKENS overlap."""
    chunks: list[Chunk] = []
    chunk_index = first_chunk_index
    i = 0

    while i < len(units):
        packed: list[tuple[str, int]] = []
        token_count = 0
        j = i

        while j < len(units):
            unit_text, _ = units[j]
            t = _count_tokens(unit_text)
            if packed and token_count + t > TARGET_TOKENS:
                break
            packed.append(units[j])
            token_count += t
            j += 1

        # Safety: always make forward progress
        if not packed:
            packed = [units[i]]
            j = i + 1

        chunks.append(Chunk(
            text=" ".join(u[0] for u in packed),
            page_num=page_num,
            chunk_index=chunk_index,
            source_file=source_file,
            char_start=packed[0][1],
        ))
        chunk_index += 1

        # Step back by up to OVERLAP_TOKENS to seed the next chunk
        overlap_tokens = 0
        step_back = 0
        for k in range(j - 1, i, -1):
            t = _count_tokens(units[k][0])
            if overlap_tokens + t <= OVERLAP_TOKENS:
                overlap_tokens += t
                step_back += 1
            else:
                break

        next_i = j - step_back
        i = next_i if next_i > i else j

    return chunks


def load_document(path: Path) -> list[tuple[int, str]]:
    """Return list of (page_num, text) tuples from a PDF or plain-text file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages: list[tuple[int, str]] = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                pages.append((i, text))
        if not pages:
            raise ValueError(f"Could not extract any text from {path.name}")
        return pages
    elif suffix in (".txt", ".text") or not suffix:
        return [(1, path.read_text(encoding="utf-8"))]
    else:
        raise ValueError(
            f"Unsupported file format: {suffix!r}. Supported formats: .pdf, .txt"
        )


def chunk_document(pages: list[tuple[int, str]], source_file: str) -> list[Chunk]:
    """Split pages into Chunks (~{TARGET_TOKENS}-token target, {OVERLAP_TOKENS}-token overlap)."""
    all_chunks: list[Chunk] = []
    for page_num, page_text in pages:
        if not page_text.strip():
            continue
        units = _decompose_page(page_text)
        if not units:
            continue
        page_chunks = _pack_units(units, page_num, source_file, len(all_chunks))
        all_chunks.extend(page_chunks)
    return all_chunks


def ingest(path: Path) -> list[Chunk]:
    """Parse document at path and return chunks ready for embedding."""
    path = Path(path)
    pages = load_document(path)
    return chunk_document(pages, str(path))
