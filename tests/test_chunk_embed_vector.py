"""
tests/test_phase3_retrieval.py
==============================
Phase 3 — Retrieval unit tests (mocked NIM embeddings, mocked Qdrant).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_embed_texts_returns_correct_shape() -> None:
    """embed_texts must return one vector per input text."""
    from openai import OpenAI

    fake_data = [MagicMock(embedding=[0.1] * 768, index=0)]
    mock_response = MagicMock()
    mock_response.data = fake_data

    with patch("storage.embed._get_client") as mock_get:
        mock_client = MagicMock(spec=OpenAI)
        mock_client.embeddings.create.return_value = mock_response
        mock_get.return_value = mock_client

        from storage.embed import embed_texts
        result = embed_texts(["Hello world"])

    assert len(result) == 1
    assert len(result[0]) == 768


def test_embed_texts_empty_list() -> None:
    """embed_texts([]) must return [] without calling the API."""
    with patch("storage.embed._get_client") as mock_get:
        from storage.embed import embed_texts
        result = embed_texts([])

    assert result == []
    mock_get.assert_not_called()


def test_embed_query_returns_single_vector() -> None:
    """embed_query wraps embed_texts and returns the first element."""
    fake_vec = [0.5] * 768
    with patch("storage.embed.embed_texts", return_value=[fake_vec]):
        from storage.embed import embed_query
        result = embed_query("What is the P/E ratio?")
    assert result == fake_vec


def test_retrieve_calls_embed_and_search() -> None:
    """retrieve must call embed_query then store.search and return payloads."""
    fake_vec = [0.1] * 768
    fake_results = [{"text": "P/E: 12.5", "source": "a.md", "page_index": 0, "score": 0.9}]

    mock_store = MagicMock()
    mock_store.search.return_value = fake_results

    with patch("storage.retriever.embed_query", return_value=fake_vec):
        from storage.retriever import retrieve
        results = retrieve("What is P/E ratio?", top_k=3, store=mock_store)

    mock_store.search.assert_called_once_with(fake_vec, top_k=3, source=None)
    assert results == fake_results
