"""ChromaDB in-memory vector store wrapper."""

from __future__ import annotations

import chromadb

from auditqa.ingestion import Chunk


class VectorStore:
    """Thin wrapper around a ChromaDB in-memory collection."""

    def __init__(self, collection_name: str = "auditqa") -> None:
        self._client = chromadb.EphemeralClient()
        self._name = collection_name
        self._col = self._client.get_or_create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks. Safe to call again on the same document — no duplicates."""
        # Deferred import breaks the store ↔ retrieval circular dependency.
        from auditqa.retrieval import embed  # noqa: PLC0415

        if not chunks:
            return

        self._col.upsert(
            ids=[f"{c.source_file}::{c.chunk_index}" for c in chunks],
            embeddings=[embed(c.text) for c in chunks],
            metadatas=[
                {
                    "page_num": c.page_num,
                    "chunk_index": c.chunk_index,
                    "source_file": c.source_file,
                    "char_start": c.char_start,
                }
                for c in chunks
            ],
            documents=[c.text for c in chunks],
        )

    def query(self, text: str, n_results: int = 5) -> list[dict]:
        """Embed text and return top-n chunks by cosine similarity.

        Returns an empty list when the store is empty rather than raising.
        Each result dict contains: text, page_num, chunk_index, source_file,
        char_start, score (cosine similarity, higher = more relevant).
        """
        from auditqa.retrieval import embed  # noqa: PLC0415

        count = self._col.count()
        if count == 0:
            return []

        results = self._col.query(
            query_embeddings=[embed(text)],
            n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )

        return [
            {
                "text": doc,
                "page_num": meta["page_num"],
                "chunk_index": meta["chunk_index"],
                "source_file": meta["source_file"],
                "char_start": meta["char_start"],
                # ChromaDB cosine space returns distance ∈ [0, 2]; normalised
                # embeddings make it ∈ [0, 1], so similarity = 1 − distance.
                "score": 1.0 - dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def reset(self) -> None:
        """Drop and recreate the collection, removing all stored chunks."""
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine"},
        )
