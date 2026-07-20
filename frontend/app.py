"""
frontend/app.py
===============
Streamlit UI for the Financial Ratios Pipeline.

Layout
------
* Sidebar: document status (GCS blobs), re-index button.
* Main area: chat-style question input → agent answer display.
* Expandable: retrieved chunk context used by the agent.
"""

from __future__ import annotations

import json
import os
import sys

import streamlit as st

# Add project root to path so all modules are importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings

st.set_page_config(
    page_title="Financial Ratios Pipeline",
    page_icon="📊",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────────────────────

st.title("📊 Financial Ratios Pipeline")
st.caption(f"Model: `{settings.nim_chat_model}` | Vector store: `{settings.qdrant_collection_name}`")

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown(f"**GCS bucket:** `{settings.gcs_bucket_name}`")
    st.markdown(f"**Qdrant:** `{settings.qdrant_url}`")
    st.markdown(f"**Embed model:** `{settings.nim_embed_model}`")
    st.markdown(f"**Chunk size:** {settings.chunk_size_tokens} tokens")

    st.divider()

    st.header("📂 Indexed Documents")
    if st.button("🔄 Refresh document list"):
        with st.spinner("Listing GCS blobs..."):
            try:
                from storage.gcs_client import list_markdown_blobs
                blobs = list_markdown_blobs()
                st.session_state["blobs"] = blobs
            except Exception as exc:
                st.error(f"GCS error: {exc}")

    blobs = st.session_state.get("blobs", [])
    if blobs:
        for b in blobs:
            st.text(f"  📄 {b}")
    else:
        st.info("No documents indexed yet. Click **Refresh** to check.")

# ── Question / Answer area ────────────────────────────────────────────────────

col_q, col_k = st.columns([3, 1])
with col_q:
    query = st.text_input(
        "Ask a financial question:",
        placeholder="e.g. What is Prudential's net profit margin for FY2023?",
    )
with col_k:
    top_k = st.number_input("Top-K chunks", min_value=1, max_value=20, value=5)

run = st.button("🔍 Ask Agent", type="primary", disabled=not query)

if run and query:
    with st.spinner("Agent is thinking…"):
        try:
            from agent.runner import run_query
            from storage.retriever import retrieve

            # Run retrieval for context display
            retrieved = retrieve(query, top_k=int(top_k))

            # Run agent
            answer = run_query(query)

        except Exception as exc:
            st.error(f"Error: {exc}")
            st.stop()

    st.subheader("📝 Agent Answer")
    st.markdown(answer)

    st.subheader("🔎 Retrieved Chunks")
    for i, chunk in enumerate(retrieved, 1):
        with st.expander(
            f"[{i}] {chunk.get('source', 'unknown')} — page {chunk.get('page_index', 0) + 1} "
            f"(score: {chunk.get('score', 0):.3f})"
        ):
            st.markdown(chunk.get("text", ""))

# ── Evaluation section ────────────────────────────────────────────────────────

st.divider()
with st.expander("🧪 Run Evaluation"):
    dataset_file = st.file_uploader("Upload JSONL ground-truth file", type=["jsonl", "json"])
    if dataset_file and st.button("▶️ Evaluate"):
        from pathlib import Path
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="wb") as tmp:
            tmp.write(dataset_file.read())
            tmp_path = Path(tmp.name)

        with st.spinner("Running evaluation…"):
            try:
                from eval.evaluate import evaluate_dataset
                report = evaluate_dataset(tmp_path)
            except Exception as exc:
                st.error(f"Evaluation error: {exc}")
                st.stop()

        st.metric("Pass Rate", f"{report.pass_rate:.1%}", f"{report.passed}/{report.total}")

        rows = []
        for s in report.scores:
            rows.append({
                "Question": s.question[:80],
                "Expected": s.expected,
                "Extracted": s.extracted,
                "Δ": s.delta,
                "Pass": "✓" if s.passed else "✗",
            })
        st.dataframe(rows, use_container_width=True)
