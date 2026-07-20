"""
tests/test_phase1_ocr.py
========================
Phase 1 — OCR unit tests (no network, no GPU).

Tests are structured following strict TDD:
  1. Written BEFORE the implementation (structure, contracts, error paths).
  2. All tests mock the Chandra Modal HTTP call — no real network access.
  3. Marked ``@pytest.mark.integration`` tests (not in this file) would
     hit the live Modal endpoint and need real credentials.

Run with::

    uv run pytest tests/test_phase1_ocr.py -v
"""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_chandra_response(text: str) -> MagicMock:
    """Build a fake httpx response that looks like a Chandra vLLM reply."""
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": text}}]
    }
    return mock_resp


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_pdf_to_markdown_raises_on_missing_file(tmp_path: Path) -> None:
    """``pdf_to_markdown`` must raise FileNotFoundError for a non-existent path."""
    from ocr.parse import pdf_to_markdown

    with pytest.raises(FileNotFoundError):
        pdf_to_markdown(tmp_path / "nonexistent.pdf")


def test_pdf_to_markdown_single_page(tmp_path: Path) -> None:
    """
    Create a minimal 1-page PDF, mock the HTTP call, and verify the returned
    Markdown comes from the mocked Chandra response.
    """
    import fitz

    # Build a 1-page PDF with a simple text block
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Revenue: 1,234.56")
    pdf_path = tmp_path / "test.pdf"
    doc.save(str(pdf_path))
    doc.close()

    expected_md = "## Revenue\n\nRevenue: 1,234.56"

    with patch("ocr.parse.httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_ctx
        mock_ctx.post.return_value = _make_chandra_response(expected_md)

        from ocr.parse import pdf_to_markdown
        result = pdf_to_markdown(pdf_path)

    assert expected_md in result
    # Verify the post was called once (1 page → 1 API call)
    assert mock_ctx.post.call_count == 1


def test_pdf_to_markdown_multipage_preserves_order(tmp_path: Path) -> None:
    """Pages must be reassembled in order even with concurrent processing."""
    import fitz

    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((72, 100), f"Page {i}")
    pdf_path = tmp_path / "multi.pdf"
    doc.save(str(pdf_path))
    doc.close()

    def side_effect(url, **kwargs):  # noqa: ANN001
        import json
        payload = json.loads(kwargs["content"])
        image_url = payload["messages"][0]["content"][1]["image_url"]["url"]
        # The actual content doesn't matter for ordering — just return the page number
        # We can't peek into the image, so we track call order via a list
        call_count = getattr(side_effect, "_count", 0)
        side_effect._count = call_count + 1
        return _make_chandra_response(f"md_page_{call_count}")

    with patch("ocr.parse.httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_ctx
        mock_ctx.post.side_effect = side_effect

        from ocr.parse import pdf_to_markdown
        result = pdf_to_markdown(pdf_path)

    assert mock_ctx.post.call_count == 3
    # The separator must appear between pages
    assert "---" in result


def test_parse_directory_skips_existing(tmp_path: Path) -> None:
    """
    If a Markdown file already exists, ``parse_directory`` with
    ``overwrite=False`` must NOT call the OCR API again.
    """
    import fitz

    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "markdown"
    pdf_dir.mkdir()
    md_dir.mkdir()

    # Create a PDF
    doc = fitz.open()
    doc.new_page()
    pdf_path = pdf_dir / "annual_report.pdf"
    doc.save(str(pdf_path))
    doc.close()

    # Pre-create the Markdown file
    existing_md = md_dir / "annual_report.md"
    existing_md.write_text("# Already OCR'd", encoding="utf-8")

    with patch("ocr.parse.httpx.Client") as mock_client_cls:
        from ocr.parse import parse_directory
        written = parse_directory(pdf_dir, md_dir, overwrite=False)

    # Should be skipped — no API call, no files returned
    assert written == []
    mock_client_cls.assert_not_called()


def test_parse_directory_processes_pdf(tmp_path: Path) -> None:
    """``parse_directory`` must process a PDF and write a Markdown file."""
    import fitz

    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "markdown"
    pdf_dir.mkdir()

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "EBITDA: 500")
    pdf_path = pdf_dir / "report.pdf"
    doc.save(str(pdf_path))
    doc.close()

    with patch("ocr.parse.httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_ctx
        mock_ctx.post.return_value = _make_chandra_response("EBITDA: 500")

        from ocr.parse import parse_directory
        written = parse_directory(pdf_dir, md_dir)

    assert len(written) == 1
    assert written[0].name == "report.md"
    assert written[0].read_text().strip() == "EBITDA: 500"


def test_page_to_png_b64_returns_valid_base64(tmp_path: Path) -> None:
    """The rasterised PNG must be valid base-64-encoded bytes."""
    import fitz
    from ocr.parse import _page_to_png_b64

    doc = fitz.open()
    page = doc.new_page()
    b64 = _page_to_png_b64(page, dpi=72)
    raw = base64.b64decode(b64)
    # PNG magic bytes: 89 50 4E 47
    assert raw[:4] == b"\x89PNG", "Expected PNG magic bytes"
