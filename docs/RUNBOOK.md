# Runbook

How to run the ratio pipeline, add a company, and read the results.

## One-time setup

1. `cp .env.example .env` and fill in GCS, Qdrant, NVIDIA NIM, LangSmith and the Chandra endpoint.
2. `uv sync --dev`
3. Check the services: `uv run pytest -m integration tests/test_connectivity.py`
   The Chandra OCR endpoint has to be deployed on Modal for the OCR test to pass
   (see [ocr_server/README.md](../ocr_server/README.md)).

## Add a company

1. Put the annual report at `data/raw_pdfs/<TICKER>_<YEAR>.pdf`.
2. Put its ground truth at `data/ground_truth/<TICKER>.json`:

   ```json
   {
     "ticker": "SBRY",
     "company_name": "J Sainsbury plc",
     "country": "UK",
     "sector": "Retail",
     "ratios": {
       "Current Ratio": {"2025": 0.72, "2024": 0.75, "unit": "ratio", "source": "Balance sheet, p. 112"},
       "Gross Margin": {"2025": 7.1, "unit": "%", "source": "Income statement"}
     }
   }
   ```

   - The AIA dataset's own files work as they are: `<TICKER>_ratios.json`, in any subfolder
     (for example `data/ground_truth/UK/CPG_ratios.json`). `sector` is optional.
   - `unit` is `ratio`, `x` (both plain numbers) or `%` / `percent`; no unit means a plain number.
     The evaluator converts the
     ground truth into each ratio's own unit (see `RATIOS` in `agent/prompts.py`),
     so `0.071` with unit `ratio` and `7.1` with unit `%` both work for Gross Margin.
   - Ratio names must match `agent/prompts.py`. Other names are ignored.
   - Banks and insurers (`sector` of banking, insurance or financial services) never
     get Current, Quick or Operating Cash Flow Ratio.
   - The agent only attempts the ratios listed here; with no file it attempts all that apply.
3. Ingest and extract once from the app (`uv run streamlit run frontend/app.py`, upload the PDF),
   or from the command line as part of a regression run (below).

## Regression run

```bash
uv run python -m scripts.run_regression SBRY:2025 TSCO:2025 PRU:2025 INTC:2025 --pdf-dir data/raw_pdfs
```

Leave out `--pdf-dir` to reuse markdown that is already in GCS or `data/markdown_cache/`.
Reports go to `reports/regression_<timestamp>.json` and `.md`: accuracy per ratio and per
company, the share of cited source text found in the OCR output, and agent latency.
Include at least one bank or insurer so the sector rules are exercised.

## Reading a result

- **pass / fail**: both values are rounded to 1 decimal place and compared with
  `EVAL_TOLERANCE` (default 0.1), as the development plan specifies. For plain ratios
  such as 0.72 that is a loose check; tighten it if needed.
- **no_ground_truth**: the ratio was extracted but the ground-truth file has no value for that year.
- **Cited text not found**: the agent's `source_text` is not in the OCR markdown after
  whitespace and table marks are ignored. Treat those figures as unverified.

## Tracing

Set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT` in `.env`.
Each extraction is one trace named `ratio-extraction-<TICKER>-<YEAR>`, tagged with the
ticker, with every model and tool call nested under it. The app and the regression
report show the run id.

## Common problems

| Symptom | Check |
|---|---|
| OCR call times out or 404s | The Chandra app on Modal is stopped or cold; wake it and retry |
| `Agent finished without a RatioReport` | Raise `AGENT_MAX_ITERATIONS`, or look at the trace for a failing tool |
| Re-ingesting duplicates chunks | It shouldn't: ingest deletes the report's old chunks first |
| Qdrant filter error on Qdrant Cloud | The `source` keyword index is created by `ensure_collection`; run an ingest once |
