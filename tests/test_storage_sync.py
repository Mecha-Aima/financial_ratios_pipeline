"""
tests/test_phase2_ingestion.py
==============================
Phase 2 — Chunking and vector store unit tests (no network).

All Qdrant calls are mocked via a fake ``QdrantClient``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from storage.chunker import Chunk, ChunkMetadata, chunk_markdown


# ── Chunker tests ─────────────────────────────────────────────────────────────

def test_chunk_empty_text_returns_empty_list() -> None:
    assert chunk_markdown("", "test.md") == []


def test_chunk_single_paragraph() -> None:
    text = "Revenue was £1,234 million in the year ending December 2023."
    chunks = chunk_markdown(text, "report.md")
    assert len(chunks) >= 1
    assert chunks[0].text.strip() == text.strip()
    assert chunks[0].metadata.source == "report.md"
    assert chunks[0].metadata.page_index == 0


def test_chunk_respects_page_separator() -> None:
    text = "Page 1 content\n\n---\n\nPage 2 content"
    chunks = chunk_markdown(text, "report.md")
    # Should produce chunks from both pages
    sources = {c.metadata.page_index for c in chunks}
    assert 0 in sources and 1 in sources


def test_chunk_heading_extraction() -> None:
    text = "## Revenue\n\nTotal revenue: £5,000m\n\n## Profit\n\nNet profit: £500m"
    chunks = chunk_markdown(text, "report.md")
    sections = {c.metadata.section for c in chunks}
    assert "Revenue" in sections or any("Revenue" in s for s in sections)


def test_chunk_indices_are_sequential() -> None:
    # Create a long text to force multiple chunks
    text = " ".join(["word"] * 2000)  # well above chunk_size_tokens
    chunks = chunk_markdown(text, "report.md")
    indices = [c.metadata.chunk_index for c in chunks]
    assert indices == list(range(len(indices))), "chunk_index must be sequential"


def test_chunk_token_count_within_bounds() -> None:
    from config import settings

    text = "\n\n---\n\n".join(["word " * 1000 for _ in range(3)])
    chunks = chunk_markdown(text, "report.md")
    for chunk in chunks:
        assert chunk.token_count <= settings.chunk_size_tokens + 50, (
            f"Chunk {chunk.metadata.chunk_index} exceeds token limit: {chunk.token_count}"
        )


# ── Vector store tests ────────────────────────────────────────────────────────

def test_qdrant_store_upsert_raises_on_mismatch() -> None:
    """Mismatched chunks and vectors must raise ValueError."""
    from storage.qdrant_client import QdrantStore

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []

    store = QdrantStore(client=mock_client)
    chunks = [Chunk("text", ChunkMetadata("a.md", 0, "", 0))]
    vectors: list[list[float]] = []

    with pytest.raises(ValueError, match="same length"):
        store.upsert(chunks, vectors)


def test_qdrant_store_upsert_calls_client() -> None:
    """Upsert must call ``client.upsert`` with the right collection name."""
    from storage.qdrant_client import QdrantStore

    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []

    store = QdrantStore(client=mock_client)

    # Patch ensure_collection to avoid collection-creation side-effects
    store._collection = "test_collection"

    chunk = Chunk("Revenue: £5,000m", ChunkMetadata("report.md", 0, "Revenue", 0))
    vec = [0.1] * 768

    store.upsert([chunk], [vec])

    mock_client.upsert.assert_called_once()
    call_kwargs = mock_client.upsert.call_args[1]
    assert call_kwargs["collection_name"] == "test_collection"


def test_qdrant_store_search_returns_payloads() -> None:
    """``search`` must return parsed payload dicts."""
    from storage.qdrant_client import QdrantStore

    mock_client = MagicMock()
    fake_hit = MagicMock()
    fake_hit.payload = {"text": "Hello", "source": "a.md", "page_index": 0, "section": "", "chunk_index": 0}
    fake_hit.score = 0.98
    mock_client.query_points.return_value.points = [fake_hit]

    store = QdrantStore(client=mock_client)
    store._collection = "test_collection"

    results = store.search([0.0] * 768, top_k=1)
    assert len(results) == 1
    assert results[0]["text"] == "Hello"
    assert results[0]["score"] == pytest.approx(0.98)


def test_qdrant_ensure_collection_skips_if_exists() -> None:
    from storage.qdrant_client import QdrantStore
    from qdrant_client.models import CollectionDescription

    mock_client = MagicMock()
    existing_col = MagicMock(spec=CollectionDescription)
    existing_col.name = "financial_ratios"
    mock_client.get_collections.return_value.collections = [existing_col]

    store = QdrantStore(client=mock_client)
    store._collection = "financial_ratios"
    store.ensure_collection()

    mock_client.create_collection.assert_not_called()
