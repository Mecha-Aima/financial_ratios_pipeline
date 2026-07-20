"""
ocr/parse.py
============
PDF → Markdown conversion via the Chandra OCR Modal endpoint.

Architecture
------------
* Uses PyMuPDF (fitz) to rasterise each PDF page to a JPEG image.
* Submits each page image to the Chandra vLLM API at the Modal endpoint,
  which returns clean Markdown text for that page.
* Pages are processed in parallel (up to ``settings.chandra_ocr_max_workers``
  threads) to keep overall latency low.
* The combined per-page Markdowns are written to a ``.md`` file in the
  ``markdown/`` directory and optionally uploaded to GCS.

Public API
----------
``pdf_to_markdown(pdf_path: Path) -> str``
    Convert a local PDF file to Markdown text.  Returns the combined string.

``parse_directory(pdf_dir: Path, md_dir: Path) -> list[Path]``
    Batch-convert all PDFs in ``pdf_dir``, write ``.md`` files to ``md_dir``.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import logging
from pathlib import Path

import fitz  # PyMuPDF
import httpx

from config import settings

log = logging.getLogger(__name__)

# ── Chandra endpoint ──────────────────────────────────────────────────────────

_API_URL = f"{settings.chandra_modal_endpoint}/v1/chat/completions"

OCR_PROMPT = "Extract the text and layout from this document page as Markdown, keeping all tables formatted."


def _page_to_png_b64(page: fitz.Page, dpi: int) -> str:
    """Rasterise a PDF page at the given DPI and return a base-64 PNG string."""
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    png_bytes: bytes = pix.tobytes("png")
    return base64.b64encode(png_bytes).decode("ascii")


def _ocr_page(page_index: int, image_b64: str) -> tuple[int, str]:
    """
    Send one page image to the Chandra vLLM endpoint.

    Returns ``(page_index, markdown_text)`` so the caller can reassemble
    pages in correct order even when using thread-pool concurrency.
    """
    payload = {
        "model": settings.chandra_modal_model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        }],
        "max_completion_tokens": 4096,
    }

    with httpx.Client(timeout=300.0, follow_redirects=True) as client:
        response = client.post(
            _API_URL,
            content=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
    response.raise_for_status()
    data = response.json()
    text: str = data["choices"][0]["message"]["content"]
    return page_index, text


def pdf_to_markdown(pdf_path: Path) -> str:
    """
    Convert a PDF file to Markdown using the Chandra Modal OCR endpoint.

    Parameters
    ----------
    pdf_path:
        Path to a local PDF file.

    Returns
    -------
    str
        Combined Markdown text for the entire document (pages in order,
        separated by a horizontal rule).

    Raises
    ------
    FileNotFoundError
        If ``pdf_path`` does not exist.
    httpx.HTTPStatusError
        If the Chandra API returns an HTTP error code.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    log.info("OCR: %s (%d pages) → Chandra @ %s", pdf_path.name, n_pages, _API_URL)

    dpi = settings.chandra_ocr_dpi
    max_workers = settings.chandra_ocr_max_workers

    # Rasterise all pages up front (fast, no network)
    page_images: list[tuple[int, str]] = [
        (i, _page_to_png_b64(doc[i], dpi)) for i in range(n_pages)
    ]

    # Submit pages in parallel
    results: dict[int, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_ocr_page, idx, img): idx
            for idx, img in page_images
        }
        for fut in concurrent.futures.as_completed(futures):
            idx, md = fut.result()  # raises on HTTP error
            results[idx] = md
            log.debug("  ✓ page %d/%d", idx + 1, n_pages)

    # Reassemble in page order
    pages_md = [results[i] for i in range(n_pages)]
    combined = "\n\n---\n\n".join(pages_md)
    log.info("OCR complete: %s → %d chars", pdf_path.name, len(combined))
    return combined


def parse_directory(
    pdf_dir: Path,
    md_dir: Path,
    overwrite: bool = False,
) -> list[Path]:
    """
    Convert all PDFs in ``pdf_dir`` and write Markdown files to ``md_dir``.

    Parameters
    ----------
    pdf_dir:
        Directory containing source PDF files.
    md_dir:
        Directory where ``.md`` output files will be written.
    overwrite:
        If ``False`` (default), skip PDFs whose ``.md`` already exists.

    Returns
    -------
    list[Path]
        Paths of the Markdown files that were written (skipped files excluded).
    """
    md_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        log.warning("parse_directory: no PDFs found in %s", pdf_dir)
        return []

    for pdf_path in pdf_paths:
        out_path = md_dir / (pdf_path.stem + ".md")
        if out_path.exists() and not overwrite:
            log.info("Skipping (already exists): %s", out_path.name)
            continue
        md_text = pdf_to_markdown(pdf_path)
        out_path.write_text(md_text, encoding="utf-8")
        log.info("Written: %s (%d bytes)", out_path.name, len(md_text.encode()))
        written.append(out_path)

    return written
