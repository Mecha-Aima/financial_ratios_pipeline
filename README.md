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

## Setup

1. Copy `.env.example` to `.env` and fill in all credentials.
2. `uv sync --dev`
3. `uv run pytest tests/test_phase0_smoke.py -v`

## Phases

| Phase | Description |
|-------|-------------|
| 0 | Environment & scaffolding |
| 1 | OCR (Chandra Modal) |
| 2 | Ingestion (chunking + Qdrant) |
| 3 | Retrieval (NIM embedding + vector search) |
| 4 | Agent (Deep Agent + math tools) |
| 5 | Evaluation + Streamlit frontend |
