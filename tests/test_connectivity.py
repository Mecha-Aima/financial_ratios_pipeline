"""
tests/test_connectivity.py
==========================
Phase 0 — Environment & scaffolding smoke tests + live connectivity integration tests.

These tests verify:
  1. The ``config`` module is importable and returns a ``Settings`` object.
  2. Every required sub-package (ocr, storage, agent, eval) is importable.
  3. The ``Settings`` object exposes all required field names.
  4. The updated directory skeleton exists.
  5. (Integration) Live connection to GCS, Qdrant, NVIDIA NIM, and Chandra OCR.

Run unit tests:
    uv run pytest tests/test_connectivity.py -m "not integration" -v

Run integration tests:
    uv run pytest tests/test_connectivity.py -m "integration" -v
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ── 1. Config import ──────────────────────────────────────────────────────────

def test_config_importable() -> None:
    """config.py must be importable without a real .env file."""
    config = importlib.import_module("config")
    assert hasattr(config, "settings"), "config module must expose a `settings` singleton"
    assert hasattr(config, "Settings"), "config module must expose the `Settings` class"


def test_settings_has_required_fields() -> None:
    """All critical fields must exist on the settings object."""
    from config import settings

    required_fields = [
        "gcs_bucket_name",
        "qdrant_url",
        "qdrant_collection_name",
        "nvidia_api_key",
        "nim_base_url",
        "nim_chat_model",
        "nim_embed_model",
        "nim_embed_dimensions",
        "chandra_modal_endpoint",
        "chandra_modal_model",
        "chandra_ocr_dpi",
        "chandra_ocr_max_workers",
        "chunk_size_tokens",
        "chunk_overlap_tokens",
        "eval_tolerance",
        "agent_max_iterations",
        "langchain_tracing_v2",
        "langchain_api_key",
        "langchain_project",
    ]
    for field in required_fields:
        assert hasattr(settings, field), f"Settings is missing field: {field!r}"


def test_settings_default_values() -> None:
    """Defaults must be sane (non-None, non-empty for numeric fields)."""
    from config import settings

    assert settings.nim_embed_dimensions > 0
    assert settings.chunk_size_tokens > 0
    assert settings.chunk_overlap_tokens >= 0
    assert settings.chunk_overlap_tokens < settings.chunk_size_tokens
    assert 0.0 < settings.eval_tolerance < 1.0
    assert settings.agent_max_iterations > 0
    assert settings.chandra_ocr_dpi >= 72


# ── 2. Sub-package imports ────────────────────────────────────────────────────

@pytest.mark.parametrize("package", [
    "ocr",
    "storage",
    "agent",
    "eval",
])
def test_package_importable(package: str) -> None:
    """Every sub-package __init__ must be importable without side-effects."""
    importlib.import_module(package)


# ── 3. Directory skeleton ─────────────────────────────────────────────────────

@pytest.mark.parametrize("directory", [
    "ocr",
    "storage",
    "agent",
    "eval",
    "frontend",
    "tests",
    "tests/fixtures",
    "data",
    "data/raw_pdfs",
    "data/markdown_cache",
    "data/ground_truth",
])
def test_directory_exists(directory: str) -> None:
    """Every expected directory must exist in the repo root."""
    project_root = Path(__file__).parent.parent
    target = project_root / directory
    assert target.is_dir(), f"Expected directory not found: {target}"


# ── 4. Key files present ──────────────────────────────────────────────────────

@pytest.mark.parametrize("filepath", [
    "pyproject.toml",
    ".env.example",
    "config.py",
    ".gitignore",
])
def test_key_file_exists(filepath: str) -> None:
    """Essential scaffolding files must exist at the repo root."""
    project_root = Path(__file__).parent.parent
    target = project_root / filepath
    assert target.exists(), f"Expected file not found: {target}"


# ── 5. Integration Tests (Live Connectivity) ──────────────────────────────────

@pytest.mark.integration
def test_gcs_connectivity(tmp_path: Path) -> None:
    """Verify write, list, and delete connectivity with live GCS bucket."""
    from storage.gcs_client import upload_markdown, list_markdown_blobs, _get_bucket
    from config import settings

    assert settings.gcs_bucket_name, "GCS_BUCKET_NAME is not configured"

    # Create a small temp markdown file
    temp_file = tmp_path / "connectivity_check.md"
    temp_file.write_text("# GCS Connectivity Test\nSuccess.", encoding="utf-8")

    # Upload file
    blob_name = upload_markdown(temp_file, gcs_prefix="test_connectivity")
    try:
        # List blobs and assert our uploaded file is present
        blobs = list_markdown_blobs(prefix="test_connectivity/")
        assert blob_name in blobs, f"Expected blob {blob_name!r} not found in GCS list: {blobs}"
    finally:
        # Clean up the test blob from GCS
        bucket = _get_bucket()
        bucket.blob(blob_name).delete()


@pytest.mark.integration
def test_qdrant_connectivity() -> None:
    """Verify live Qdrant cluster connection and collection lifecycle."""
    from storage.qdrant_client import QdrantStore
    from config import settings

    test_collection = "financial_ratios_test_connectivity"
    original_collection = settings.qdrant_collection_name
    settings.qdrant_collection_name = test_collection

    try:
        store = QdrantStore()
        # Creates collection if missing
        store.ensure_collection()

        collections = store._client.get_collections().collections
        collection_names = {c.name for c in collections}
        assert test_collection in collection_names, f"Collection {test_collection!r} not found in Qdrant."

        # Search query check
        res = store.search([0.0] * settings.nim_embed_dimensions, top_k=1)
        assert isinstance(res, list)
    finally:
        # Tear down test collection
        store = QdrantStore()
        store._client.delete_collection(test_collection)
        settings.qdrant_collection_name = original_collection


@pytest.mark.integration
def test_nvidia_nim_embedding() -> None:
    """Verify connection and output dimension of NVIDIA NIM embedding API."""
    from storage.embed import embed_query
    from config import settings

    assert settings.nvidia_api_key, "NVIDIA_API_KEY is not configured"

    vec = embed_query("NVIDIA NIM connectivity check")
    assert isinstance(vec, list)
    assert len(vec) == settings.nim_embed_dimensions, f"Expected {settings.nim_embed_dimensions} dimensions, got {len(vec)}"
    assert all(isinstance(x, float) for x in vec)


@pytest.mark.integration
def test_nvidia_nim_chat() -> None:
    """Verify connection to NVIDIA NIM LLM chat API."""
    from openai import OpenAI
    from config import settings

    assert settings.nvidia_api_key, "NVIDIA_API_KEY is not configured"

    client = OpenAI(
        api_key=settings.nvidia_api_key,
        base_url=settings.nim_base_url,
    )
    response = client.chat.completions.create(
        model=settings.nim_chat_model,
        messages=[{"role": "user", "content": "Return the word 'OK' only."}],
        max_tokens=10,
        temperature=0.0,
    )
    answer = response.choices[0].message.content.strip()
    assert len(answer) > 0, "NIM chat API returned empty response"


@pytest.mark.integration
def test_chandra_ocr_connectivity() -> None:
    """Verify connection to Chandra OCR Modal endpoint."""
    from ocr.parse import _ocr_page

    from PIL import Image
    import io
    import base64
    
    img = Image.new("RGB", (10, 10), color="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    tiny_png_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    
    idx, text = _ocr_page(0, tiny_png_b64)
    assert isinstance(text, str)
    assert len(text) >= 0


@pytest.mark.integration
def test_langsmith_connectivity() -> None:
    """Verify LangSmith integration is active or can be resolved."""
    from config import settings

    if settings.langchain_api_key in ("", "ls__your-langsmith-key"):
        pytest.skip("LangSmith API key is not configured.")

    assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"
    assert os.environ.get("LANGCHAIN_API_KEY") == settings.langchain_api_key
