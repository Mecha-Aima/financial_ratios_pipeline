"""
retrieval/retriever.py
======================
Combine embedding + Qdrant search into a single retrieval call.

``retrieve(query, top_k)``
    Embed the query, search Qdrant, and return the top-k chunk payloads.
"""

from __future__ import annotations

import logging
from typing import Any

from storage.qdrant_client import QdrantStore
from storage.embed import embed_query

log = logging.getLogger(__name__)


def retrieve(
    query: str,
    top_k: int = 5,
    store: QdrantStore | None = None,
    source: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant document chunks for a natural-language query.

    Parameters
    ----------
    query:
        Natural-language question or key phrase.
    top_k:
        Number of chunks to return.
    store:
        Optional ``QdrantStore`` instance (injected for testing).
    source:
        Optional source document name to restrict the search to one report.
        If omitted, a default store connected to ``settings.qdrant_url`` is used.

    Returns
    -------
    list[dict]
        Ordered list of chunk payloads (most relevant first), each with keys
        ``text``, ``source``, ``page_index``, ``section``, ``chunk_index``,
        and ``score``.
    """
    if store is None:
        store = QdrantStore()

    vector = embed_query(query)
    results = store.search(vector, top_k=top_k, source=source)
    log.info("Retrieved %d chunks for query: %r", len(results), query[:60])
    return results
