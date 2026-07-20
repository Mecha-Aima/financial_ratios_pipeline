"""
ingestion/gcs_store.py
======================
Upload Markdown files to GCS and download them back.

This module wraps ``google.cloud.storage`` to provide two simple operations:

* ``upload_markdown(local_path, gcs_prefix)`` — upload a single ``.md`` file
* ``download_markdown(gcs_blob_name, local_path)`` — download a blob to disk
* ``list_markdown_blobs(prefix)`` — list all Markdown blobs under a GCS prefix

The GCS bucket is read from ``settings.gcs_bucket_name``.
Authentication relies on ``GOOGLE_APPLICATION_CREDENTIALS`` being set in the
environment (handled automatically by the GCP SDK).
"""

from __future__ import annotations

import logging
from pathlib import Path

from google.cloud import storage  # type: ignore[import-untyped]

from config import settings

log = logging.getLogger(__name__)

# ── Module-level client (lazily initialised to avoid startup overhead) ─────────

_client: storage.Client | None = None


from google.oauth2 import service_account


def _get_client() -> storage.Client:
    global _client
    if _client is None:
        path = settings.google_application_credentials
        if path:
            credentials = service_account.Credentials.from_service_account_file(path)
            _client = storage.Client(project=settings.gcs_project_id or None, credentials=credentials)
        else:
            _client = storage.Client(project=settings.gcs_project_id or None)
    return _client


def _get_bucket() -> storage.Bucket:
    return _get_client().bucket(settings.gcs_bucket_name)


# ── Public API ────────────────────────────────────────────────────────────────

def upload_markdown(local_path: Path, gcs_prefix: str = "markdown") -> str:
    """
    Upload a local Markdown file to GCS.

    Parameters
    ----------
    local_path:
        Path to the local ``.md`` file.
    gcs_prefix:
        GCS "folder" prefix (no trailing slash needed).

    Returns
    -------
    str
        The full GCS blob name (e.g. ``"markdown/annual_report_2023.md"``).
    """
    blob_name = f"{gcs_prefix}/{local_path.name}"
    bucket = _get_bucket()
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(str(local_path), content_type="text/markdown")
    log.info("Uploaded %s → gs://%s/%s", local_path.name, settings.gcs_bucket_name, blob_name)
    return blob_name


def download_markdown(gcs_blob_name: str, local_path: Path) -> Path:
    """
    Download a GCS Markdown blob to a local file.

    Parameters
    ----------
    gcs_blob_name:
        Full blob name inside the bucket (e.g. ``"markdown/report.md"``).
    local_path:
        Destination file path on the local filesystem.

    Returns
    -------
    Path
        ``local_path`` (for chaining).
    """
    local_path.parent.mkdir(parents=True, exist_ok=True)
    bucket = _get_bucket()
    blob = bucket.blob(gcs_blob_name)
    blob.download_to_filename(str(local_path))
    log.info("Downloaded gs://%s/%s → %s", settings.gcs_bucket_name, gcs_blob_name, local_path)
    return local_path


def list_markdown_blobs(prefix: str = "markdown/") -> list[str]:
    """
    Return a list of blob names under ``prefix`` in the configured bucket.

    Parameters
    ----------
    prefix:
        GCS key prefix to filter (e.g. ``"markdown/"``).

    Returns
    -------
    list[str]
        Sorted list of blob names.
    """
    blobs = _get_client().list_blobs(settings.gcs_bucket_name, prefix=prefix)
    names = sorted(b.name for b in blobs)
    log.info("Listed %d blobs under gs://%s/%s", len(names), settings.gcs_bucket_name, prefix)
    return names
