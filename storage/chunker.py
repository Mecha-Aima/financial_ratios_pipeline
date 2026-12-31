"""
ingestion/chunker.py
====================
Split Markdown documents into token-bounded chunks suitable for embedding.

Strategy
--------
* Split on ``---`` (Mirage/OCR page separators) first.
* Within each page, split on headings (``## `` / ``### ``) to respect
  semantic section boundaries.
* If a section still exceeds ``chunk_size_tokens``, fall back to a sliding
  window over lines, overlapping by ``chunk_overlap_tokens`` tokens.
* Each chunk carries ``ChunkMetadata`` for provenance tracking in Qdrant.

Public API
----------
``chunk_markdown(text, source_name) -> list[Chunk]``
    Split a Markdown string into ``Chunk`` objects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache
from typing import Iterator

import tiktoken

from config import settings

# ── Tokeniser ─────────────────────────────────────────────────────────────────

@cache
def _encoding() -> tiktoken.Encoding:
    """Load the tokenizer on first use; tiktoken downloads it, so not at import time."""
    return tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_encoding().encode(text))


def _token_chunks(text: str, max_tokens: int, overlap: int) -> Iterator[str]:
    """Sliding-window token chunker for a block of text."""
    tokens = _encoding().encode(text)
    if len(tokens) <= max_tokens:
        yield text
        return

    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        yield _encoding().decode(chunk_tokens)
        if end == len(tokens):
            break
        start += max_tokens - overlap


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class ChunkMetadata:
    """Provenance information attached to each chunk."""

    source: str         # e.g. "annual_report_2023.md"
    page_index: int     # 0-based page number in the PDF
    section: str        # Heading under which this chunk falls, or ""
    chunk_index: int    # Global chunk index within the document


@dataclass
class Chunk:
    """A single embeddable text unit."""

    text: str
    metadata: ChunkMetadata = field(default_factory=lambda: ChunkMetadata("", 0, "", 0))

    @property
    def token_count(self) -> int:
        return _count_tokens(self.text)


# ── Main entry-point ──────────────────────────────────────────────────────────

def chunk_markdown(text: str, source_name: str) -> list[Chunk]:
    """
    Split a Markdown document into embeddable chunks.

    Parameters
    ----------
    text:
        Full Markdown content of the document.
    source_name:
        Filename or identifier used in ``ChunkMetadata.source``.

    Returns
    -------
    list[Chunk]
        Ordered list of chunks.
    """
    max_tokens = settings.chunk_size_tokens
    overlap = settings.chunk_overlap_tokens

    # Split into pages (OCR uses ``---`` as page separator)
    pages = re.split(r"\n\s*---\s*\n", text)

    chunks: list[Chunk] = []
    global_idx = 0

    for page_idx, page_text in enumerate(pages):
        if not page_text.strip():
            continue

        # Split page into sections on headings
        sections = re.split(r"(?m)^(#{1,3} .+)$", page_text)

        current_heading = ""
        current_body = ""

        def _flush(heading: str, body: str) -> None:
            nonlocal global_idx
            block = (f"{heading}\n\n{body}" if heading else body).strip()
            if not block:
                return
            for piece in _token_chunks(block, max_tokens, overlap):
                if not piece.strip():
                    continue
                chunks.append(
                    Chunk(
                        text=piece.strip(),
                        metadata=ChunkMetadata(
                            source=source_name,
                            page_index=page_idx,
                            section=heading.strip("# \n"),
                            chunk_index=global_idx,
                        ),
                    )
                )
                global_idx += 1

        for part in sections:
            if re.match(r"^#{1,3} .+", part.strip()):
                _flush(current_heading, current_body)
                current_heading = part.strip()
                current_body = ""
            else:
                current_body += part

        _flush(current_heading, current_body)

    return chunks
