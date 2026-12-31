# Financial Ratios Pipeline

An agentic pipeline that OCRs financial PDF reports and extracts key financial ratios using a LangChain Deep Agent backed by a Mirage virtual filesystem.

## Architecture

```
PDFs → Chandra OCR (Modal.com) → GCS → Chunking → Qdrant
                                                        ↓
                    NIM Embedding ←→ Deep Agent ←→ Retrieval
                                         ↓
                                   Streamlit UI
```

The agent returns a structured `RatioReport`: each ratio with its formula, value and the
page and exact text of every figure it used. A deterministic evaluator then grades it
against ground truth and checks that every cited snippet really appears in the OCR output.

## Setup

1. Copy `.env.example` to `.env` and fill in all credentials.
2. `uv sync --dev`
3. Offline tests: `uv run pytest -m "not integration"`
4. App: `uv run streamlit run frontend/app.py`
5. Regression over several companies: `uv run python -m scripts.run_regression SBRY:2025 PRU:2025`

The OCR server itself is in [ocr_server/](ocr_server/README.md).

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for adding a company, the ground-truth format and reading results.

## Phases

| Phase | Description |
|-------|-------------|
| 0 | Environment & scaffolding |
| 1 | OCR (Chandra Modal) |
| 2 | Ingestion (chunking + Qdrant) |
| 3 | Retrieval (NIM embedding + vector search) |
| 4 | Agent (Deep Agent + math tools) |
| 5 | Math and retrieval tools |
| 6 | Structured ratio report with cited sources |
| 7 | Ground-truth evaluation with unit conversion and grounding check |
| 8 | LangSmith tracing |
| 9 | Streamlit app: upload, ratio cards, evaluation table |
| 10 | Regression runs and runbook |
