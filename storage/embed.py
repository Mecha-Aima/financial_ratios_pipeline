"""
retrieval/embedder.py
=====================
Embed text using NVIDIA NIM's embedding API (OpenAI-compatible interface).

The NIM embedding endpoint is accessed via the ``openai`` SDK pointed at the
NIM base URL, which is the standard integration pattern for NVIDIA NIM.

Public API
----------
``embed_texts(texts: list[str]) -> list[list[float]]``
    Return a list of embedding vectors (one per input text).

``embed_query(text: str) -> list[float]``
    Embed a single query string (convenience wrapper).
"""

from __future__ import annotations

import logging

from openai import OpenAI

from config import settings

log = logging.getLogger(__name__)

# ── Module-level client (lazily initialised) ──────────────────────────────────

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.nvidia_api_key,
            base_url=settings.nim_base_url,
        )
    return _client


# ── Public API ────────────────────────────────────────────────────────────────

def embed_texts(
    texts: list[str],
    batch_size: int = 32,
    input_type: str = "passage",
) -> list[list[float]]:
    """
    Embed a list of texts using the NIM embedding model.

    Parameters
    ----------
    texts:
        List of strings to embed.
    batch_size:
        NIM API requests per batch (avoids oversized payloads).
    input_type:
        NIM input type: "passage" or "query".

    Returns
    -------
    list[list[float]]
        Embedding vectors aligned 1-to-1 with ``texts``.
    """
    if not texts:
        return []

    client = _get_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=settings.nim_embed_model,
            input=batch,
            encoding_format="float",
            extra_body={"input_type": input_type},
        )
        # Sort by index in case the API returns out of order
        sorted_data = sorted(response.data, key=lambda d: d.index)
        all_embeddings.extend([d.embedding for d in sorted_data])
        log.debug("Embedded batch %d-%d (%d texts)", i, i + len(batch) - 1, len(batch))

    log.info("Embedded %d texts via NIM (%s).", len(texts), settings.nim_embed_model)
    return all_embeddings


def embed_query(text: str) -> list[float]:
    """
    Embed a single query string.

    Parameters
    ----------
    text:
        The query to embed.

    Returns
    -------
    list[float]
        Embedding vector of dimension ``settings.nim_embed_dimensions``.
    """
    vectors = embed_texts([text], input_type="query")
    return vectors[0]
