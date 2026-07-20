"""
config.py
=========
Central configuration module.  Every other module in the project imports
settings from here — never from ``os.getenv`` directly.

Usage::

    from config import settings
    bucket = settings.gcs_bucket_name
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Project-wide settings loaded from the ``.env`` file.

    All fields default to safe placeholder values so the project can be
    imported and unit-tested without a real ``.env`` present, as long as
    tests that touch external services are marked ``@pytest.mark.integration``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── GCS ──────────────────────────────────────────────────────────────────
    gcs_bucket_name: str = Field(
        default="financial-ratios-pipeline-docs",
        description="Name of the GCS bucket that stores OCR'd markdown files.",
    )
    gcs_project_id: str = Field(
        default="",
        description="GCP project ID that owns the bucket.",
    )
    google_application_credentials: str = Field(
        default="",
        description="Absolute path to the GCP service-account JSON key file.",
    )
    gcs_access_key_id: str = Field(
        default="dummy_access_key",
        description="GCS HMAC Access Key ID for S3 compatibility in Mirage.",
    )
    gcs_secret_access_key: str = Field(
        default="dummy_secret_key",
        description="GCS HMAC Secret Access Key for S3 compatibility in Mirage.",
    )

    # ── Qdrant ───────────────────────────────────────────────────────────────
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant cluster URL (Cloud or local).",
    )
    qdrant_api_key: str = Field(
        default="",
        description="Qdrant Cloud API key (empty string for local unauthenticated).",
    )
    qdrant_collection_name: str = Field(
        default="financial_ratios",
        description="Qdrant collection that stores document chunks.",
    )

    # ── NVIDIA NIM ───────────────────────────────────────────────────────────
    nvidia_api_key: str = Field(
        default="",
        description="NVIDIA NIM API key (starts with 'nvapi-').",
    )
    nim_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="Base URL for NVIDIA NIM OpenAI-compatible API.",
    )
    nim_chat_model: str = Field(
        default="nvidia/nemotron-3-nano-30b-a3b",
        description="NIM model ID used by the deep-agent reasoning LLM.",
    )
    nim_embed_model: str = Field(
        default="nvidia/nv-embedqa-e5-v5",
        description="NIM embedding model for chunked document retrieval.",
    )
    nim_embed_dimensions: int = Field(
        default=768,
        description="Output dimensionality of the NIM embedding model.",
    )

    # ── LangSmith ────────────────────────────────────────────────────────────
    langchain_tracing_v2: str = Field(
        default="false",
        description="Set to 'true' to enable LangSmith tracing.",
    )
    langchain_api_key: str = Field(
        default="",
        description="LangSmith API key.",
    )
    langchain_project: str = Field(
        default="financial-ratios-pipeline",
        description="LangSmith project name that groups traces.",
    )

    # ── Chandra Modal OCR ────────────────────────────────────────────────────
    chandra_modal_endpoint: str = Field(
        default="https://mecha-aima--chandra-ocr-server-vllmserver-serve.modal.run",
        description="Base URL of the Modal-hosted Chandra OCR vLLM server.",
    )
    chandra_modal_model: str = Field(
        default="chandra",
        description="Model name to pass to the vLLM /v1/chat/completions endpoint.",
    )
    chandra_ocr_dpi: int = Field(
        default=200,
        description="DPI used when rasterising PDF pages to JPEG for OCR.",
    )
    chandra_ocr_max_workers: int = Field(
        default=4,
        description="Max concurrent threads for parallel page OCR.",
    )

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size_tokens: int = Field(
        default=600,
        description="Target token size for each document chunk.",
    )
    chunk_overlap_tokens: int = Field(
        default=80,
        description="Token overlap between consecutive chunks within a page.",
    )

    # ── Evaluation ───────────────────────────────────────────────────────────
    eval_tolerance: float = Field(
        default=0.1,
        description="Absolute tolerance (|expected - actual| ≤ tol) for pass/fail.",
    )

    # ── Agent ────────────────────────────────────────────────────────────────
    agent_max_iterations: int = Field(
        default=20,
        description="Maximum tool-call iterations the deep agent may perform per run.",
    )


# Module-level singleton — import this everywhere.
settings = Settings()

import os
if settings.langchain_tracing_v2.lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    if settings.langchain_api_key:
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    if settings.langchain_project:
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
