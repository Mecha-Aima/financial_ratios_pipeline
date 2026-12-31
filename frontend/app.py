"""
frontend/app.py
===============
Streamlit UI: upload an annual report (or pick an ingested one), run the ratio
agent, and show each ratio with its cited figures and the ground-truth check.

Run from the project root: ``streamlit run frontend/app.py``
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings

STATUS_COLORS = {"pass": "#d4edda", "fail": "#f8d7da", "no_ground_truth": "#e2e3e5"}

st.set_page_config(page_title="Financial Ratios Pipeline", layout="wide")
st.title("Financial Ratios Pipeline")
st.caption(
    f"Model `{settings.nim_chat_model}` · OCR: Chandra on Modal · "
    f"vectors: `{settings.qdrant_collection_name}`"
)

with st.sidebar:
    ticker = st.text_input("Ticker", placeholder="e.g. SBRY").strip().upper()
    fiscal_year = st.text_input("Fiscal year", value="2025").strip()
    pdf = st.file_uploader("Annual report PDF (leave empty if already ingested)", type="pdf")
    run = st.button("Extract ratios", type="primary", disabled=not (ticker and fiscal_year))

if run:
    pdf_path = None
    if pdf:
        pdf_path = Path(tempfile.mkdtemp()) / f"{ticker}_{fiscal_year}.pdf"
        pdf_path.write_bytes(pdf.getvalue())
    with st.spinner("OCR, indexing and agent run…" if pdf else "Running the agent…"):
        try:
            from pipeline import run_company

            st.session_state["result"] = run_company(ticker, fiscal_year, pdf_path)
        except Exception as exc:
            st.error(f"Run failed: {exc}")
            st.stop()

result = st.session_state.get("result")
if result:
    evaluation = {row["ratio_name"]: row for row in result["evaluation"]}
    graded = [r for r in evaluation.values() if r["status"] != "no_ground_truth"]
    st.subheader(f"{result['ticker']} · FY{result['fiscal_year']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Ratios extracted", len(result["report"]["ratios"]))
    c2.metric(
        "Ground-truth matches",
        f"{sum(r['status'] == 'pass' for r in graded)}/{len(graded)}" if graded else "n/a",
    )
    c3.metric("Agent time", f"{result['latency_s']['agent']} s")
    if result["ungrounded"]:
        st.warning("Cited text not found in the report: " + "; ".join(result["ungrounded"]))
    if result["run_id"] and result["langsmith_project"]:
        st.caption(f"LangSmith project `{result['langsmith_project']}` · run `{result['run_id']}`")

    cols = st.columns(2)
    for i, ratio in enumerate(result["report"]["ratios"]):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{ratio['ratio_name']}** · `{ratio['formula']}`")
            unit = " %" if evaluation.get(ratio["ratio_name"], {}).get("unit") == "%" else ""
            st.markdown(f"### {ratio['value']:.2f}{unit}")
            for src in ratio["source"]:
                st.caption(
                    f"p. {src['page']} · {src['entity_name']}: {src['value']:,} · "
                    f"“{src['source_text']}”"
                )

    if evaluation:
        st.subheader("Evaluation against ground truth")
        df = pd.DataFrame(evaluation.values()).reindex(
            columns=["ratio_name", "expected", "actual", "unit", "delta", "status", "gt_source"]
        )
        st.dataframe(
            df.style.apply(
                lambda row: [f"background-color: {STATUS_COLORS[row['status']]}"] * len(row), axis=1
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            f"No ground truth at data/ground_truth/{result['ticker']}.json, so nothing was graded."
        )
