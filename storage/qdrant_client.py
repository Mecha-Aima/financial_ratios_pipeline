"""
ingestion/vector_store.py
=========================
Qdrant vector store operations: create collection, upsert chunks, delete.

The ``QdrantStore`` class wraps the Qdrant client for our specific collection
schema.  All embedding is delegated to ``retrieval.embedder`` — this module
only handles the vector DB side.

Public API
----------
``QdrantStore``
    Main class exposing ``ensure_collection``, ``upsert``, and ``delete_all``.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from config import settings
from storage.chunker import Chunk

log = logging.getLogger(__name__)


class QdrantStore:
    """
    Thin wrapper around ``QdrantClient`` for the financial-ratios collection.

    Parameters
    ----------
    client:
        Optional pre-built ``QdrantClient``.  If omitted, the store connects
        to the URL and API key from ``settings``.
    """

    def __init__(self, client: QdrantClient | None = None) -> None:
        if client is not None:
            self._client = client
        else:
            self._client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
            )
        self._collection = settings.qdrant_collection_name

    # ── Collection management ─────────────────────────────────────────────────

    def ensure_collection(self) -> None:
        """
        Create the Qdrant collection if it does not exist.

        Uses ``settings.nim_embed_dimensions`` as the vector size and
        cosine distance (standard for NIM embedding models).
        """
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            log.info("Collection '%s' already exists — skipping creation.", self._collection)
            self._index_source()
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(
                size=settings.nim_embed_dimensions,
                distance=Distance.COSINE,
            ),
        )
        log.info("Created Qdrant collection '%s' (dim=%d).", self._collection, settings.nim_embed_dimensions)
        self._index_source()

    def _index_source(self) -> None:
        """Keyword index on ``source``; Qdrant Cloud strict mode needs it to filter by report."""
        self._client.create_payload_index(self._collection, "source", PayloadSchemaType.KEYWORD)

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """
        Insert or update (upsert) chunk points in the Qdrant collection.

        Parameters
        ----------
        chunks:
            Chunk objects whose text and metadata will be stored as payload.
        vectors:
            Pre-computed embedding vectors aligned 1-to-1 with ``chunks``.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks ({len(chunks)}) and vectors ({len(vectors)}) must have the same length."
            )

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "text": chunk.text,
                    "source": chunk.metadata.source,
                    "page_index": chunk.metadata.page_index,
                    "section": chunk.metadata.section,
                    "chunk_index": chunk.metadata.chunk_index,
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        self._client.upsert(collection_name=self._collection, points=points)
        log.info("Upserted %d points into '%s'.", len(points), self._collection)

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-k most similar chunks for a query embedding,
        optionally restricted to one source document (e.g. ``"SBRY_2025.md"``).

        Returns
        -------
        list[dict]
            Each dict has keys ``text``, ``source``, ``page_index``,
            ``section``, ``chunk_index``, and ``score``.
        """
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=(
                Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
                if source
                else None
            ),
        )
        results = []
        for hit in response.points:
            payload = dict(hit.payload or {})
            payload["score"] = hit.score
            results.append(payload)
        return results

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete_source(self, source: str) -> None:
        """Remove every chunk of one source document, so re-ingesting doesn't duplicate it."""
        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
            ),
        )

    def delete_all(self) -> None:
        """Drop and recreate the collection (clears all data)."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            self._client.delete_collection(self._collection)
            log.info("Deleted collection '%s'.", self._collection)
        self.ensure_collection()
