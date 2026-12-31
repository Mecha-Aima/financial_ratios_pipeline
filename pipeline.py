"""
pipeline.py
===========
End-to-end run for one company: OCR → GCS + Qdrant → ratio agent → evaluation.

Shared by the Streamlit app (Phase 9) and the regression script (Phase 10).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from agent.runner import extract_ratios
from config import settings
from eval.evaluate import evaluate_report, find_ground_truth, ungrounded_sources

MD_CACHE = Path("data/markdown_cache")
GROUND_TRUTH = Path("data/ground_truth")


def ingest_pdf(pdf_path: Path, ticker: str, fiscal_year: str) -> str:
    """OCR a report, cache and upload its markdown to GCS, and index it in Qdrant."""
    from ocr.parse import pdf_to_markdown
    from storage.chunker import chunk_markdown
    from storage.embed import embed_texts
    from storage.gcs_client import upload_markdown
    from storage.qdrant_client import QdrantStore

    markdown = pdf_to_markdown(pdf_path)
    md_path = MD_CACHE / f"{ticker}_{fiscal_year}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    upload_markdown(md_path)

    chunks = chunk_markdown(markdown, md_path.name)
    store = QdrantStore()
    store.ensure_collection()
    store.delete_source(md_path.name)
    store.upsert(chunks, embed_texts([c.text for c in chunks]))
    return markdown


def load_markdown(ticker: str, fiscal_year: str) -> str:
    """Markdown for an already-ingested report, from the local cache or GCS."""
    md_path = MD_CACHE / f"{ticker}_{fiscal_year}.md"
    if not md_path.exists():
        from storage.gcs_client import download_markdown

        download_markdown(f"markdown/{md_path.name}", md_path)
    return md_path.read_text(encoding="utf-8")


def run_company(ticker: str, fiscal_year: str, pdf_path: Path | None = None) -> dict:
    """Extract, ground-check and evaluate one company's ratios, timing each stage."""
    t0 = time.perf_counter()
    markdown = (
        ingest_pdf(pdf_path, ticker, fiscal_year)
        if pdf_path
        else load_markdown(ticker, fiscal_year)
    )
    t1 = time.perf_counter()
    run = extract_ratios(ticker, fiscal_year)
    t2 = time.perf_counter()

    gt_path = find_ground_truth(ticker, GROUND_TRUTH)
    gt = json.loads(gt_path.read_text()) if gt_path else None
    return {
        "ticker": ticker,
        "fiscal_year": fiscal_year,
        "sector": (gt or {}).get("sector"),
        "report": run.report.model_dump(),
        "evaluation": evaluate_report(run.report, gt, fiscal_year) if gt else [],
        "ungrounded": ungrounded_sources(run.report, markdown),
        "run_id": run.run_id,
        "langsmith_project": settings.langchain_project
        if settings.langchain_tracing_v2.lower() == "true"
        else None,
        "latency_s": {"ingest": round(t1 - t0, 2), "agent": round(t2 - t1, 2)},
    }
