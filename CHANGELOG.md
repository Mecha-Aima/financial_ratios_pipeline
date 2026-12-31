# Changelog

All notable changes to the Financial Ratios Pipeline project are documented in this file.

## [Unreleased]

### Phases 6–10

* **Phase 6**: `agent/schemas.py` (`SourceEntity`, `RatioResult`, `RatioReport`), ratio definitions and
  sector rules in `agent/prompts.py`, a `compute_ratio` tool, and `extract_ratios()` in `agent/runner.py`,
  which returns a validated `RatioReport` through structured output. `retrieve_chunks` can search one report.
* **Phase 7**: `evaluate_report()` grades a report against `data/ground_truth/<TICKER>.json` with
  explicit unit conversion; `ungrounded_sources()` flags cited text missing from the OCR markdown.
* **Phase 8**: each extraction is one named, tagged LangSmith trace; its run id is returned.
* **Phase 9**: `frontend/app.py` rebuilt around upload → ratio cards with citations → color-coded evaluation.
* **Phase 10**: `pipeline.py` (OCR → GCS + Qdrant → agent → evaluation for one company),
  `scripts/run_regression.py` (accuracy, grounding and latency report), `docs/RUNBOOK.md`.
* `ocr_server/`: the original Chandra OCR 2 Modal server (`app.py`, app `pdf-ocr-server`) and its batch
  client (`inference.py`). The default `CHANDRA_MODAL_ENDPOINT` now points at `pdf-ocr-server`.
* Fixes: the agent's iteration cap is now applied as a recursion limit (`create_deep_agent` has no
  `max_iterations`); the tokenizer loads on first use instead of at import; Qdrant gets a `source`
  index, a per-report search filter and a per-report delete so re-ingesting doesn't duplicate chunks.

### Current Project Status (Phases 0–5)

The core pipeline components for Phases 0 to 5 of the [development plan](development_plan.md) have been implemented, primarily using mocks for unit tests. However, live integration tests and full Mirage workspace mounting are still pending.

#### Done:
* **Phase 0 (Environment and Scaffolding)**:
  * Centralized configuration in [config.py](config.py) using `pydantic-settings` to load configuration values.
  * Sane default placeholders for variables in case `.env` is absent during unit testing.
  * Basic smoke test [tests/test_phase0_smoke.py](tests/test_phase0_smoke.py) to assert config fields and package importability.
* **Phase 1 (OCR)**:
  * PDF page rasterization using PyMuPDF (`fitz`) and page-level OCR using the Chandra vLLM Modal endpoint in [ocr/parse.py](ocr/parse.py).
  * Concurrency using `ThreadPoolExecutor` to perform page OCR in parallel.
  * Basic mock-based unit tests in [tests/test_phase1_ocr.py](tests/test_phase1_ocr.py).
* **Phase 2 (Storage)**:
  * Google Cloud Storage module in [ingestion/gcs_store.py](ingestion/gcs_store.py) to upload, list, and download OCR-ed Markdown files.
  * Mock-based storage unit tests in [tests/test_phase2_ingestion.py](tests/test_phase2_ingestion.py).
* **Phase 3 (Chunking, Embedding, Vector Store)**:
  * Token-accurate Markdown chunker in [ingestion/chunker.py](ingestion/chunker.py) that preserves page boundaries (`---` marker) and heading hierarchies.
  * Qdrant collection setup, point upsert, and payload queries in [ingestion/vector_store.py](ingestion/vector_store.py).
  * NVIDIA NIM embedding integration using `nv-embedqa-e5-v5` model in [retrieval/embedder.py](retrieval/embedder.py).
  * Retriever module in [retrieval/retriever.py](retrieval/retriever.py) that embeds queries and searches Qdrant.
  * Mock-based vector store and retrieval unit tests in [tests/test_phase2_ingestion.py](tests/test_phase2_ingestion.py) and [tests/test_phase3_retrieval.py](tests/test_phase3_retrieval.py).
* **Phase 5 (Math and Retrieval Tools)**:
  * Safe AST evaluator [agent/tools.py](agent/tools.py) restricting operators to standard math operations (`+`, `-`, `*`, `/`, `**`, `()`) and variable mapping.
  * LangChain tools (`retrieve_chunks` and `safe_calc`) registered in `agent/tools.py`.
  * Unit tests in [tests/test_phase4_agent_tools.py](tests/test_phase4_agent_tools.py).
* **Phase 7 (Evaluation Node)**:
  * Basic deterministic evaluation scorer in [evaluation/scorer.py](evaluation/scorer.py) matching extracted answers to ground truth with tolerance.
  * Scorer unit tests in [tests/test_phase5_evaluation.py](tests/test_phase5_evaluation.py).
* **Phase 9 (Frontend UI)**:
  * Basic Streamlit UI in [frontend/app.py](frontend/app.py) containing sidebar config information, an interactive Q&A text field that queries the agent runner, and an evaluation panel that uploads a local JSONL file to compare outputs.
* **Phase 0 Connectivity Tests (Passed & Verified)**:
  * Implemented and verified live integration tests for GCS, Qdrant Cloud, NVIDIA NIM, and Chandra OCR on Modal in [tests/test_connectivity.py](tests/test_connectivity.py).
  * Aligned Chandra OCR parsing payload to use PNG instead of JPEG base64 and standard `max_completion_tokens` parameter.
* **Phase 4 (Mirage Workspace Assembly)**:
  * Centralized Mirage Workspace configuration in [agent/workspace.py](agent/workspace.py).
  * Assembled the full workspace mounting `/markdown` (read-only GCSResource), `/pdfs` (read-only DiskResource pointing to local raw PDFs), `/ground_truth` (read-only DiskResource pointing to ground truth directory), and `/` (RAMResource for agent scratch).
  * Wrote automated unit and integration tests in [tests/test_mirage_workspace.py](tests/test_mirage_workspace.py) to assert compilation, workspace access, and read-only write prevention.

#### What's Left (To Complete):
* **Phase 6 (Agent Assembly & Structured Outputs)**:
  * Update the agent model configuration to use GCS-mounted files and build a dedicated system prompt.
  * Define a structured output schema (`submit_ratio_report` tool using Pydantic models for `SourceEntity`, `RatioResult`, and `RatioReport`) so the agent returns structured data instead of unstructured text.
* **Phase 8 (LangSmith Tracing)**:
  * Enable and verify LangSmith tracing is functioning properly with trace logs.
* **Phase 10 (Integration and Regression Testing)**:
  * Write end-to-end integration tests that run the entire pipeline (PDF -> OCR -> Ingest -> Retrieve -> Agent -> Scorer) using live services, and verify pass rates across the available companies.

### Project Restructuring (Completed)

The project directories have been restructured to clean up root folders and group files into logical domain layers as detailed in the development plan.

#### Restructured Directory Layout:
```
.
├── config.py                  # Project settings configuration (loads .env)
├── ocr/
│   └── parse.py               # Chandra PDF-to-Markdown OCR parser
├── storage/
│   ├── chunker.py             # Page-boundary-aware chunker
│   ├── embed.py               # NVIDIA NIM embedding API client
│   ├── gcs_client.py          # Google Cloud Storage integration
│   ├── qdrant_client.py       # Qdrant collection, sync, and search client
│   └── retriever.py           # Retrieve chunks by querying embeddings
├── agent/
│   ├── runner.py              # Main deep agent run loop
│   ├── tools.py               # AST safe math evaluator & retrievers
│   └── workspace.py           # Mirage virtual filesystem assembly
├── eval/
│   └── evaluate.py            # Financial ratio scorer and evaluator
├── frontend/
│   └── app.py                 # Streamlit pipeline UI
└── tests/
    ├── test_connectivity.py   # Integration tests verifying NIM, OCR, GCS, Qdrant
    ├── test_mirage_workspace.py # Mirage mounting & permission tests
    ├── test_ocr.py            # OCR parsing unit tests
    ├── test_storage_sync.py   # GCS & Qdrant synchronization tests
    ├── test_chunk_embed_vector.py # Chunking & embedding unit tests
    ├── test_tools.py          # Safe math & agent tool unit tests
    └── test_evaluate.py       # Scorer validation tests
```

#### Restructuring Actions:
1. Consolidation of data directories under `data/` (`data/raw_pdfs`, `data/markdown_cache`, `data/ground_truth`).
2. Cleaned up redundant root directories (`pdfs`, `markdown`, `ground_truth`).
3. Renamed and relocated source code modules to fit `storage/`, `agent/`, `eval/`, and `ocr/`.
4. Renamed and relocated all corresponding test files to align with the core modules.
5. Standardized relative and module-level import paths across the entire project.
