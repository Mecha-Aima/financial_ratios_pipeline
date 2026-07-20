# Agentic Financial-Ratio Extraction Pipeline: Full Development Plan
## 1. Architecture Overview and Critical Analysis
The reference diagram  describes a five-stage pipeline: PDF ingestion → OCR-to-markdown → dual-write to (a) bucket storage and (b) a chunk/embed/vector-store path → a deep-agent harness that consumes a ratio-configuration and calls tools → an LLM that returns structured ratios → an evaluation stage comparing outputs to ground truth. Mapping this onto the requested stack is mostly a 1:1 substitution exercise, but three architectural decisions need scrutiny before implementation.

First, the diagram shows the "AI Agent" and "LLM" as separate boxes connected by "financial ratios (unstructured) → (structured)." In the actual `deepagents` architecture this is not two separate network hops — `create_deep_agent()` wraps a LangGraph runtime around a single chat model, and structuring happens either via a final structured-output call or via a "final answer" tool the agent calls once it has gathered all evidence. The plan below treats "structuring" as the last tool call in the agent's loop (a `submit_ratio_report` tool with a Pydantic schema) rather than a second LLM hop, since deepagents does not natively separate "reasoning LLM" from "formatting LLM" — that separation adds cost and latency without benefit at this project's scale.[^1]

Second, storage duality (S3/GCS + vector DB) creates a synchronization problem: the agent must be able to resolve "give me the markdown for document X" and "give me the top-k semantically relevant chunks for query Y" through one filesystem abstraction. This is exactly the problem Mirage solves — it mounts heterogeneous backends (GCS, Qdrant, local disk) under one virtual root so the agent's `read_file`, `grep`, and `ls` tools work identically across all of them. Mirage's LangChain adapter exposes a `LangchainWorkspace` `Backend` object that plugs directly into `create_deep_agent(backend=...)`, which is the load-bearing integration point of this whole design.[^2][^3]

Third, the diagram's "Tooling" box (grep, semantic retrieval, math tools) sits parallel to the AI Agent with a bidirectional arrow — this matches deepagents' actual model, where `FilesystemMiddleware` supplies `ls/read_file/grep/glob` automatically over whatever backend you provide, and you add semantic-retrieval and math tools as custom LangChain tools passed via `tools=[...]`. No custom re-implementation of grep is needed; Mirage's backend already provides it through the harness's built-in filesystem tools.[^1]
## 1a. Pipeline Diagram
```
                 ┌──────────────────┐
                 │  PDF Upload      │
                 │  (Streamlit UI)  │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │  OCR Parser      │
                 │  PaddleOCR-VL-1.6│
                 │  (fallback:      │
                 │   Chandra OCR 2) │
                 └────────┬─────────┘
                          │ page-tagged markdown
            ┌─────────────┴────────────────┐
            ▼                              ▼
  ┌────────────────────┐       ┌────────────────────────┐
  │  GCS Bucket        │       │  Chunker (page-aware)  │
  │  gs://.../markdown/│       │  + NIM nv-embedqa-e5-v5│
  │  {ticker}_{yr}.md  │       │  → Qdrant Cloud (free) │
  └──────────┬─────────┘       └───────────┬────────────┘
             │                             │
             └──────────────┬──────────────┘
                             ▼
                 ┌─────────────────────────┐
                 │   Mirage Workspace      │
                 │  (LangchainWorkspace)   │
                 │  mounts:                │
                 │   /pdfs        (local)  │
                 │   /markdown    (GCS)    │
                 │   /vectors     (Qdrant, │
                 │      via tool, not FS)  │
                 │   /ground_truth(local)  │
                 └────────────┬────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │   Deep Agent Harness    │
                 │   (deepagents +         │
                 │    LangGraph runtime)   │
                 │                         │
                 │  Tools:                 │
                 │   - ls / read_file /    │
                 │     grep / glob (Mirage)│
                 │   - semantic_retrieve   │
                 │   - compute_ratio       │
                 │   - submit_ratio_report │
                 │                         │
                 │  LLM: NVIDIA NIM         │
                 │   nemotron-3-nano-30b   │
                 └────────────┬────────────┘
                              │ RatioReport (JSON)
                              ▼
                 ┌─────────────────────────┐
                 │  Evaluation Node        │
                 │  (deterministic Python) │
                 │  compares RatioReport   │
                 │  vs. ground_truth JSON  │
                 │  (±0.1 tolerance)       │
                 └────────────┬────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │  Frontend Results View  │
                 │  ratio cards + sources  │
                 │  + pass/fail table      │
                 └─────────────────────────┘

     (LangSmith traces every LLM call and tool call
      inside the Deep Agent Harness box throughout)
```

This diagram linearizes the reference architecture image into the concrete substitutions used in this project: GCS replaces S3, Qdrant replaces the generic vector database box, Mirage replaces the plain "Storage ↔ Tooling" sync arrow, and the single deep-agent LangGraph loop replaces the diagram's separate "AI Agent → LLM" boxes, per the reasoning in Section 1.
## 2. Technology Stack and Version Notes
| Layer | Component | Notes |
|---|---|---|
| OCR | PaddleOCR-VL-1.6 (0.9B VLM) | SOTA 96.33% OmniDocBench v1.6 score, compact, runs locally, table/chart-aware, outputs Markdown directly via `res.save_to_markdown()`[^4][^5] |
| OCR (alt/fallback) | Chandra OCR 2 (Datalab) | Outputs markdown/HTML/JSON, strong layout preservation, 40-language support, vLLM or HF backend, good fallback if PaddleOCR mis-parses a table[^6][^7][^8] |
| Bucket storage | Google Cloud Storage | Substituting S3 in the diagram per available GCP credits; Mirage's resource list already covers GCS among its cloud-storage backends[^3] |
| Vector DB | Qdrant Cloud (Free Tier) | 1 GB RAM / 4 GB disk, no credit card, ~1M vectors at 768 dims — sufficient for dozens of annual reports chunked at ~500 tokens[^9][^10][^11] |
| Agent harness | `deepagents` (Python, `create_deep_agent`) | LangGraph-backed harness with built-in filesystem tools, `write_todos`, subagents, human-in-loop hooks[^1][^12] |
| Virtual filesystem | Mirage (`mirage-ai[deepagents]`) | `LangchainWorkspace` backend wires GCS + Qdrant + local PDF/JSON mounts into one tree the agent traverses with `ls/read_file/grep`[^2][^13] |
| LLM (reasoning) | NVIDIA NIM — `nemotron-3-nano-30b-a3b` or `nemotron-3-ultra-550b-a55b` | Nano-30B-A3B is a mid-sized MoE (efficient, tool-calling, instruction-following) free-tier NIM endpoint; Ultra-550B is stronger if latency/cost allow — both expose OpenAI-compatible tool-calling APIs[^14][^15] |
| Embedding model | NVIDIA NIM `nv-embedqa-e5-v5` | Purpose-built for QA retrieval embeddings, NeMo Retriever family, available as a NIM endpoint[^16] |
| Tracing | LangSmith | Native integration point documented directly in deepagents docs via `observability-quickstart`[^1] |
| Frontend | Streamlit (recommended) or FastAPI + minimal React | Streamlit is fastest for local PDF upload + JSON-result rendering + ground-truth diff view |
## 3. End-to-End Data Flow
1. User uploads annual-report PDF via frontend → written to local `./data/raw_pdfs/{ticker}.pdf`.
2. OCR step (PaddleOCR-VL-1.6 CLI/Python API) parses the PDF locally, page by page, and emits markdown with page markers preserved (`res.save_to_markdown()`). Page-level provenance is critical since the required output JSON must cite `"page"` per entity — the OCR step must inject `<!-- page: N -->` markers into the markdown stream so retrieval later can recover page numbers.[^5]
3. Raw markdown is uploaded to a GCS bucket at `gs://{bucket}/markdown/{ticker}_{year}.md`.
4. In parallel, the markdown is chunked (e.g., 500–800 token chunks with page-marker-aware splitting so no chunk crosses a page boundary silently) and embedded via the NIM `nv-embedqa-e5-v5` endpoint, then upserted into a Qdrant collection with metadata `{ticker, page, chunk_id, source_gcs_uri}`.
5. Mirage mounts three resources under one workspace: `/pdfs` (local), `/markdown` (GCS), `/vectors` (Qdrant, exposed as a semantic-search tool rather than raw file reads since vector stores aren't naturally file-like), and `/ground_truth` (local JSON directory).
6. `create_deep_agent()` is instantiated with `backend=LangchainWorkspace(ws)`, `model=` pointed at the NIM reasoning model via an OpenAI-compatible `ChatOpenAI`-style wrapper pointed at NVIDIA's `integrate.api.nvidia.com` base URL, and `tools=[semantic_retrieve, compute_ratio, submit_ratio_report]`.
7. Agent plans with `write_todos`, uses `grep`/`ls` on `/markdown` and `/pdfs` to locate candidate sections (e.g., "Total Assets", "Net Income"), calls `semantic_retrieve` against Qdrant for high-recall passages, extracts numeric entities with page + source_text provenance, then calls a `compute_ratio` math tool for each ratio formula.
8. Agent emits one structured JSON object per computed ratio (schema in Section 5) via a final `submit_ratio_report` tool call — this is the "financial ratios (structured)" step in the diagram, done in-loop rather than via a second LLM call.
9. An evaluation node (deterministic Python, not an LLM) reads the ground-truth JSON for that ticker from `/ground_truth`, matches ratio names, rounds both computed and ground-truth values to 1 decimal place, and reports pass/fail with delta.
10. Frontend renders computed ratios, their formulas, cited sources (page + snippet), and the evaluation verdict.
## 4. Agent, Tools, and Filesystem Design
### 4.1 Deep Agent Configuration
```python
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from mirage.agents.langchain import LangchainWorkspace, build_system_prompt

llm = ChatOpenAI(
    model="nvidia/nemotron-3-nano-30b-a3b",
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
)

agent = create_deep_agent(
    model=llm,
    tools=[semantic_retrieve_tool, compute_ratio_tool, submit_ratio_report_tool],
    backend=LangchainWorkspace(workspace),
    system_prompt=build_system_prompt(mount_info={
        "/pdfs": "Raw uploaded annual report PDFs (read-only)",
        "/markdown": "OCR'd markdown mirrored from GCS (read-only)",
        "/ground_truth": "Ground-truth ratio JSONs for evaluation (read-only)",
    }) + FINANCIAL_RATIO_INSTRUCTIONS,
)
```

Filesystem permissions should be `read`-only on all four mounted paths (`/pdfs`, `/markdown`, `/ground_truth`, and a scratch `/workspace` for the agent's own notes), since the agent must never mutate source-of-truth financial documents or ground truth files.[^1]
### 4.2 Tool Inventory
- **`semantic_retrieve(query: str, ticker: str, k: int = 8)`** — embeds `query` via NIM `nv-embedqa-e5-v5`, queries the Qdrant collection filtered by ticker, returns chunk text + page + chunk_id.
- **`compute_ratio(name: str, formula: str, variables: dict)`** — a sandboxed arithmetic evaluator (e.g., using Python's `ast` with a restricted operator whitelist, not `eval`) that computes the numeric result and returns it alongside the formula string for auditability.
- **`submit_ratio_report(ratios: list[RatioResult])`** — a terminal tool with a Pydantic schema matching Section 5's JSON exactly; calling this ends the agent's turn and its argument becomes the final structured output.
- Built-in Mirage/deepagents tools (auto-registered by `FilesystemMiddleware`): `ls`, `read_file`, `grep`, `glob` over `/pdfs`, `/markdown`, `/ground_truth`.[^1]
### 4.3 Ratio Selection Logic
Because not every company can report all eight ratios (e.g., banks lack a conventional Current Ratio), the agent's system prompt must instruct it to: (a) first attempt to load the ground-truth JSON for the ticker being processed to see which four ratios have documented ground truth, (b) attempt those four preferentially, and (c) fall back to any of the remaining candidate ratios only if source data supports them and no ground truth is available (in which case evaluation simply skips that ratio). This keeps the evaluation node deterministic — it only ever compares ratios present in both the agent's output and the ground-truth file.
### 4.3a Mirage Reference Guide (Detailed)
Mirage (by Strukto AI) is an open-source, Apache-2.0-licensed "Unified Virtual Filesystem for AI Agents": it mounts heterogeneous backends (RAM, disk, S3/R2/GCS, Google Drive, Slack, Postgres, MongoDB, SSH, and more) side-by-side under one filesystem root so agents can use the same handful of Unix-like tools (`ls`, `cat`, `grep`, `find`, `cp`, pipes) against every backend instead of learning a new SDK per service. It has 2.8k+ GitHub stars, is written roughly 57% TypeScript / 43% Python, and its first public release (`v0.0.1-alpha.1`) shipped May 6, 2026, meaning the library should still be treated as early/pre-1.0 software with expected breaking changes.[^13][^2][^17]

**Primary reference links for onboarding a coding agent:**
- GitHub repository (source, README, examples): https://github.com/strukto-ai/mirage[^13]
- Full documentation site: https://docs.mirage.strukto.ai[^2]
- Machine-readable documentation index (crawlable by a coding agent): https://docs.mirage.strukto.ai/llms.txt
- LangChain/deepagents integration page (the exact page this project depends on): https://docs.mirage.strukto.ai/python/agents/langchain[^2]
- Python quickstart: https://docs.mirage.strukto.ai/python/quickstart
- Resource compatibility matrix (which backends support read/write, setup requirements): https://docs.mirage.strukto.ai/home/resource-matrix
- Runnable example — read-only S3 deep agent: https://github.com/strukto-ai/mirage/blob/main/examples/python/agents/langchain/s3_deepagent.py[^2]
- Runnable example — Databricks volume deep agent: https://github.com/strukto-ai/mirage/blob/main/examples/python/agents/langchain/databricks_volume_deepagent.py[^2]
- CLAUDE.md / AGENTS.md (repo-level instructions written specifically for coding agents working in this codebase): https://github.com/strukto-ai/mirage/blob/main/CLAUDE.md[^18]
- Discord community support: https://discord.gg/u8BPQ65KsS[^2]
- GitHub issue tracker: https://github.com/strukto-ai/mirage/issues[^19]

**Installation.** The Python package requires Python ≥3.12. Install the base library with `uv add mirage-ai` (installs both the `mirage` library and CLI binary), or for this project's specific deepagents integration: `uv add 'mirage-ai[deepagents]' langchain-openai` — the `[deepagents]` extra pulls in `deepagents>=0.4.12` automatically.[^13][^2]

**Core API surface.** A `Workspace` is instantiated from a dict mapping mount paths to `Resource` objects, e.g.:

```python
from mirage import Mount, MountMode, Workspace
from mirage.resource.ram import RAMResource
from mirage.resource.s3 import S3Config, S3Resource

ws = Workspace({
    "/data": Mount(RAMResource(), mode=MountMode.WRITE),
    "/s3": S3Resource(S3Config(bucket="my-bucket")),
})

await ws.execute('echo "hello mirage" > /data/hello.txt')
await ws.execute("ls /s3/reports/")
result = await ws.execute('grep -r "release" /s3/data/')
```

Each mount can be wrapped in `Mount(resource, mode=MountMode.READ | MountMode.WRITE)` to explicitly set per-path permissions — this is how the project enforces read-only access on `/pdfs`, `/markdown`, and `/ground_truth`[^2]. Commands execute through `ws.execute("<shell string>")`, which runs against a custom tree-sitter-based bash parser and executor (not a real subshell or `os.system`) supporting `ls`, `cat`, `grep`, `find`, `head`, `wc`, `jq`, pipes, redirects, globs, and `&&`/`||`[^2]. Workspaces support `ws.snapshot("file.tar")` and reload for portable, versioned agent runs — useful for reproducing a failed extraction run later without re-uploading the original PDF[^13].

**Resource catalogue.** Confirmed supported backends include RAM, local Disk, Redis, S3/R2/OCI/Supabase/GCS (cloud object storage family), Gmail/GDrive/GDocs/GSheets/GSlides, GitHub/Linear/Notion/Trello, Slack/Discord/Telegram/Email, MongoDB, and SSH. GCS is listed alongside S3/R2/OCI/Supabase under the same object-storage resource family on Mirage's official resource list, so mounting the project's GCS bucket should follow the same `Config`/`Resource` pattern shown for `S3Resource` in the quickstart (e.g., a `GCSResource(GCSConfig(bucket=...))` construct) — the exact class name and config fields should be confirmed against the live Resource Compatibility Matrix page before implementation, since the resource catalogue is actively expanding release-to-release.[^3][^13][^2]

**LangChain / deepagents integration (the exact pattern this project uses).** Confirmed working example from Mirage's own docs:

```python
from deepagents import create_deep_agent
from langchain_anthropic import ChatAnthropic

from mirage import MountMode, Workspace
from mirage.agents.langchain import (
    LangchainWorkspace,
    build_system_prompt,
    extract_text,
)
from mirage.resource.ram import RAMResource

ws = Workspace({"/": RAMResource()}, mode=MountMode.WRITE)

agent = create_deep_agent(
    model=ChatAnthropic(model="claude-sonnet-4-20250514"),
    system_prompt=build_system_prompt(
        mount_info={"/": "In-memory filesystem (read/write)"},
    ),
    backend=LangchainWorkspace(ws),
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Create /report.md and summarize."}],
})
for text in extract_text(result["messages"]):
    print(text)
```

Substituting `ChatAnthropic` for a NIM-backed `ChatOpenAI` instance (as shown in Section 4.1) and swapping the single `RAMResource` for the multi-mount workspace (`/pdfs`, `/markdown`, `/ground_truth`) is the only change needed to adapt this pattern to the project. The three exported symbols that matter are `LangchainWorkspace` (the `Backend` implementation deepagents consumes for reads/writes/edits/shell), `build_system_prompt` (auto-generates a system-prompt fragment describing each mounted path to the model), and `extract_text` (pulls plain text out of LangChain message objects for downstream parsing).[^2]

**Operational notes worth flagging to a coding agent.** Mirage does not require FUSE for basic use — `ws.execute(...)` parses and dispatches commands entirely in-process, with FUSE only needed if host tools (editors, `rg`, language servers) must see the workspace directly. The shell is sandboxed by design: it only sees mounted resources, never the arbitrary host filesystem, so it is not a substitute for a real code sandbox (Daytona, E2B, Modal) if the agent were ever given code-execution tools — not a concern for this project since the agent only reads documents and calls typed tools. Every `Workspace` ships a two-layer cache (index cache for listings/metadata, file cache for object bytes) so repeated reads against GCS collapse into local lookups rather than repeated network calls across the agent's multi-step retrieval loop, which matters for keeping per-document latency and NIM/GCS cost down during iterative ratio extraction.[^2]
## 4.4 Project Folder Structure
```
financial-ratio-agent/
├── data/
│   ├── raw_pdfs/                  # uploaded annual report PDFs
│   │   └── {ticker}_{year}.pdf
│   ├── markdown_cache/            # local mirror of OCR output before GCS upload
│   │   └── {ticker}_{year}.md
│   └── ground_truth/               # ground-truth ratio JSONs (mounted read-only via Mirage)
│       └── {ticker}.json
├── ocr/
│   ├── base.py                    # OCR strategy interface
│   ├── paddleocr_vl.py            # PaddleOCR-VL-1.6 wrapper
│   └── chandra.py                 # Chandra OCR 2 fallback wrapper
├── storage/
│   ├── gcs_client.py              # GCS upload/list/download
│   ├── gcs_resource.py            # Mirage Resource adapter for GCS
│   ├── chunker.py                 # page-boundary-aware markdown chunking
│   ├── embed.py                   # NIM nv-embedqa-e5-v5 client
│   └── qdrant_client.py           # Qdrant collection mgmt, upsert, filtered query
├── agent/
│   ├── workspace.py               # Mirage Workspace/LangchainWorkspace assembly
│   ├── tools.py                   # semantic_retrieve, compute_ratio, submit_ratio_report
│   ├── prompts.py                 # system prompt, ratio definitions, ratio-applicability rules
│   ├── schemas.py                 # Pydantic: SourceEntity, RatioResult, RatioReport
│   └── build_agent.py             # create_deep_agent() wiring (model, backend, tools)
├── eval/
│   └── evaluate.py                # deterministic ground-truth comparison node
├── frontend/
│   └── app.py                     # Streamlit upload + results + evaluation UI
├── tests/
│   ├── test_connectivity.py       # Phase 0
│   ├── test_ocr.py                # Phase 1
│   ├── test_storage_sync.py       # Phase 2
│   ├── test_chunk_embed_vector.py # Phase 3
│   ├── test_mirage_workspace.py   # Phase 4
│   ├── test_tools.py              # Phase 5
│   ├── test_agent_e2e.py          # Phase 6
│   ├── test_evaluate.py           # Phase 7
│   ├── test_tracing.py            # Phase 8
│   └── test_frontend.py           # Phase 9
├── .env.example                   # GCS creds, Qdrant URL/key, NVIDIA_API_KEY, LangSmith keys
├── pyproject.toml
└── README.md
```

The `data/ground_truth/` directory and `data/raw_pdfs/` directory are the two local folders that get mounted directly into the Mirage workspace as `/ground_truth` and `/pdfs` respectively; `data/markdown_cache/` is a transient local staging area before markdown is pushed to GCS and is not itself mounted into the agent's workspace, since the agent should only read from the canonical GCS-backed `/markdown` mount.
## 5. Structured Output Schema
Each computed ratio must conform to (already specified by the user, formalized here as a Pydantic model):

```python
class SourceEntity(BaseModel):
    entity_name: str
    page: str
    value: float
    source_text: str

class RatioResult(BaseModel):
    ratio_name: str
    formula: str
    value: float
    source: list[SourceEntity]

class RatioReport(BaseModel):
    ticker: str
    fiscal_year: str
    ratios: list[RatioResult]
```

The `value` field is added to the user's example schema (the sample only showed source entity values, not the final computed ratio value) — this is necessary because the evaluation node needs a single top-level number per ratio to diff against ground truth without recomputing the formula itself.
## 5a. Ground-Truth Ratios JSON Structure
Each ticker's ground-truth file lives at `data/ground_truth/{ticker}.json` and follows a fixed schema so `eval/evaluate.py` can index into it deterministically without per-company special-casing:

```json
{
  "ticker": "PRU",
  "company_name": "Prudential plc",
  "country": "UK",
  "sector": "Insurance",
  "ratios": {
    "<Ratio Name>": {
      "<year>": 0.0,
      "unit": "%",
      "source": "<provider string>"
    }
  }
}
```

Field semantics:

- `ticker` / `company_name` / `country` — identity fields used to route an uploaded PDF to the correct ground-truth file (matched by ticker, which the frontend collects at upload time).
- `sector` — an added field (not in the user's original samples) that the system prompt uses to decide ratio applicability, e.g. `"Insurance"` or `"Banking"` triggers the exclusion of Current Ratio and Operating Cash Flow Ratio, consistent with the rule in Section 4.3.
- `ratios` — a dict keyed by exact ratio name (must match the `ratio_name` strings the agent is instructed to use, e.g. `"Debt Ratio"`, `"Operating Margin"`) so lookups in `evaluate()` are a direct dict access rather than fuzzy string matching.
- Each ratio entry maps fiscal year strings (e.g. `"2025"`, `"2024"`) to the ground-truth numeric value, plus an optional `unit` field (`"%"` for percentage-scaled ratios like Operating Margin/Net Profit Margin/Gross Margin, `"ratio"` or omitted for plain decimal ratios like Debt Ratio/Current Ratio/Return on Assets, `"x"` for multiplier-style ratios) and a `source` string documenting provenance (e.g. `"Stock Analysis / WSJ"`).
- A given ticker file is only required to contain the 4 ratios that serve as that company's ground truth at any point in time, per the user's specification — the two worked examples below reflect exactly this (PRU has ROA/Debt Ratio/Operating Margin/Net Profit Margin; SBRY has Current Ratio/Debt Ratio/Gross Margin/Net Profit Margin).

```json
{
  "ticker": "PRU",
  "company_name": "Prudential plc",
  "country": "UK",
  "sector": "Insurance",
  "ratios": {
    "Return on Assets": {
      "2025": 0.0188,
      "2024": 0.0133,
      "unit": "ratio",
      "source": "Simply Wall St / Stock Analysis"
    },
    "Debt Ratio": {
      "2025": 0.9,
      "2024": 0.9,
      "unit": "ratio",
      "source": "Stock Analysis / WSJ"
    },
    "Operating Margin": {
      "2025": 35.8,
      "2024": 30.21,
      "unit": "%",
      "source": "Simply Wall St / Morningstar"
    },
    "Net Profit Margin": {
      "2025": 22.4,
      "2024": 23.32,
      "unit": "%",
      "source": "Simply Wall St / Stock Analysis"
    }
  }
}
```

```json
{
  "ticker": "SBRY",
  "company_name": "J Sainsbury plc",
  "country": "UK",
  "sector": "Retail",
  "ratios": {
    "Current Ratio": {
      "2025": 0.72,
      "2024": 0.66,
      "unit": "ratio",
      "source": "Stock Analysis / WSJ"
    },
    "Debt Ratio": {
      "2025": 0.73,
      "2024": 0.73,
      "unit": "ratio",
      "source": "Stock Analysis / WSJ"
    },
    "Gross Margin": {
      "2025": 6.77,
      "2024": 6.48,
      "unit": "%",
      "source": "Stock Analysis / WSJ"
    },
    "Net Profit Margin": {
      "2025": 0.74,
      "2024": 0.42,
      "unit": "%",
      "source": "Stock Analysis / Simply Wall St"
    }
  }
}
```

This schema is deliberately identical in shape to the two examples the user supplied, with only the `unit` and `sector` fields added, since the evaluation node's unit-normalization logic (Section 6) and the agent's ratio-applicability logic (Section 4.3) both need a machine-readable signal rather than inferring scale/applicability from the ratio name alone.
## 6. Evaluation Node
Implemented as a plain deterministic function, not an agent step, to keep grading auditable and reproducible:

```python
def evaluate(report: RatioReport, ground_truth_path: str, year: str, tol: float = 0.1) -> list[dict]:
    gt = json.load(open(ground_truth_path))
    results = []
    for r in report.ratios:
        gt_entry = gt["ratios"].get(r.ratio_name)
        if not gt_entry or year not in gt_entry:
            results.append({"ratio_name": r.ratio_name, "status": "no_ground_truth"})
            continue
        expected = round(gt_entry[year], 1)
        actual = round(r.value, 1)
        results.append({
            "ratio_name": r.ratio_name,
            "expected": expected,
            "actual": actual,
            "delta": round(abs(expected - actual), 3),
            "pass": abs(expected - actual) <= tol,
        })
    return results
```

Unit conversion is a real risk here — ground-truth examples mix raw ratios (e.g., Debt Ratio `0.9`) with percentage-scaled ratios (Operating Margin `35.8` implying `%`). The `compute_ratio` tool and evaluation node must apply the `unit` field from ground truth consistently (multiply by 100 before comparison when `unit == "%"` and the computed ratio was derived as a fraction) — this must be an explicit, tested normalization step, not left to model judgment.
## 7. Phased Development Plan (TDD)
Each phase ends with a runnable milestone and a test suite (`pytest`) that must pass before moving on. Tests are written before implementation for each phase (red-green-refactor).
### Phase 0 — Environment and Scaffolding
- Set up repo structure: `/agent`, `/ocr`, `/storage`, `/eval`, `/frontend`, `/tests`, `/data/ground_truth`.
- Provision: GCP project + GCS bucket, Qdrant Cloud free-tier cluster, NVIDIA NIM API key, LangSmith project.
- Tests: connectivity smoke tests — GCS upload/download round-trip, Qdrant collection create/query round-trip, NIM chat completion echo test, LangSmith trace appears for a dummy call.
- Milestone: `pytest tests/test_connectivity.py` green; `.env.example` documented.
### Phase 1 — OCR Pipeline
- Implement `ocr/parse.py`: wraps PaddleOCR-VL-1.6 `doc_parser` pipeline, outputs markdown with injected page markers.
- Add Chandra OCR as a pluggable fallback interface (`ocr/base.py` strategy pattern) so a document can be reprocessed with Chandra if PaddleOCR output fails a markdown-validity check.
- Tests: run against 2-3 sample annual report PDFs (public, e.g., a UK FTSE company 10-K/annual report); assert markdown is non-empty, contains page markers, and contains at least one of a set of known financial keywords ("Total Assets", "Revenue", "Net Income").
- Milestone: given any PDF path, `parse_pdf(path) -> str` returns valid page-tagged markdown; golden-file regression test for one fixed sample PDF.
### Phase 2 — Storage Sync (GCS + Local Mirror)
- Implement `storage/gcs_client.py`: upload markdown, list objects by ticker, download.
- Wrap as a Mirage `Resource` (or use Mirage's generic cloud-storage adapter if it directly supports GCS; otherwise implement a thin custom `Resource` subclass following Mirage's S3 resource interface).
- Tests: mock GCS with `google-cloud-storage` emulator or `moto`-style fixture; assert round-trip upload/list/download; assert Mirage-mounted `/markdown` path lists the same objects as raw GCS API.
- Milestone: `ws.ls("/markdown")` returns uploaded files identical to `gsutil ls`.
### Phase 3 — Chunking, Embeddings, Vector Store
- Implement `storage/chunker.py` (page-boundary-aware token chunking) and `storage/embed.py` (NIM `nv-embedqa-e5-v5` client).
- Implement `storage/qdrant_client.py`: collection creation with metadata schema `{ticker, page, chunk_id, gcs_uri}`, upsert, filtered query.
- Tests: chunk a known markdown fixture and assert chunk boundaries never split a page marker; assert embedding vector dimensionality matches Qdrant collection config; assert a query for a known keyword phrase returns the chunk containing it in the top-3 results.
- Milestone: end-to-end `ingest(ticker, markdown) -> None` populates Qdrant; `semantic_retrieve("net income", ticker)` returns correct chunk.
### Phase 4 — Mirage Workspace Assembly
- Compose the full Mirage `Workspace` mounting `/pdfs` (local), `/markdown` (GCS resource), `/ground_truth` (local), with read-only permissions.
- Tests: assert `grep` over `/markdown` finds a known term; assert write attempts to `/ground_truth` are rejected by permission rules; assert `LangchainWorkspace(ws)` instantiates without error.
- Milestone: a throwaway `deepagents` agent using only built-in filesystem tools can `ls("/")` and see all three mounts.
### Phase 5 — Math and Retrieval Tools
- Implement `agent/tools.py`: `semantic_retrieve_tool` (wraps Phase 3 client), `compute_ratio_tool` (restricted AST evaluator supporting `+ - * / ()` and named variables only), unit tests for all 8 ratio formulas with hand-computed expected values.
- Tests: for each of the 8 ratio formulas, feed known variable dicts and assert exact computed value; assert `compute_ratio_tool` rejects disallowed syntax (e.g., `__import__`) to prevent code injection.
- Milestone: 100% unit-test coverage on formula correctness for all 8 ratios.
### Phase 6 — Agent Assembly and Structured Output
- Wire `create_deep_agent()` with NIM model, Mirage backend, and the three custom tools plus `submit_ratio_report_tool`.
- Write the system prompt encoding: ratio definitions, formula hints, instruction to prefer ground-truth-listed ratios, instruction to always cite page + source_text per entity, instruction to call `submit_ratio_report` exactly once at the end.
- Tests: run agent end-to-end against one fully-prepared sample company (already ingested in Phases 1-3); assert output validates against the `RatioReport` Pydantic schema; assert every `SourceEntity.source_text` is a substring actually present in the mounted markdown (grounding check).
- Milestone: agent produces a schema-valid `RatioReport` for at least one real company with 4 ratios matching the ratios available in that company's ground-truth file.
### Phase 7 — Evaluation Node
- Implement `eval/evaluate.py` per Section 6, including unit normalization handling.
- Tests: synthetic `RatioReport` fixtures with known deltas (exact match, within-tolerance, out-of-tolerance, missing-ground-truth) asserting correct `pass`/`fail`/`no_ground_truth` classification; regression test using Phase 6's real agent output against the corresponding ground-truth JSON.
- Milestone: `evaluate(report, gt_path, year)` returns correct verdicts on both synthetic and real cases; at least 2/4 ratios pass tolerance on the pilot company (documented as a baseline accuracy metric, not a hard gate).
### Phase 8 — LangSmith Tracing Integration
- Enable LangSmith tracing on the deepagents run (env vars `LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT`) and verify tool calls, LLM calls, and final structured output all appear as a single trace tree.
- Tests: assert a trace ID is generated per run and is retrievable via LangSmith's API; smoke-test that trace contains expected tool-call node names (`semantic_retrieve`, `compute_ratio`, `submit_ratio_report`).
- Milestone: full run visible end-to-end in LangSmith UI with tool-call spans.
### Phase 9 — Frontend
- Build a Streamlit app: PDF upload widget → triggers Phase 1-6 pipeline synchronously (or via a background job queue for longer documents) → renders `RatioReport` as a card grid (ratio name, value, formula, expandable source citations with page numbers) → renders evaluation table (expected vs. actual vs. pass/fail) with color coding.
- Tests: Streamlit `AppTest` (or Playwright) smoke test — upload a fixture PDF, assert result cards render, assert evaluation table renders with expected number of rows.
- Milestone: a non-technical user can upload a PDF and see ratios + verdicts without touching code.
### Phase 10 — Integration, Hardening, and Multi-Company Regression
- Run the full pipeline across 4-5 diverse companies (including at least one financial-sector company to validate the "not all ratios apply" branch), producing a regression test matrix.
- Tests: full pytest suite across all phases green in CI; manual review of grounding accuracy (source_text substring validity) across all companies; latency/cost budget check per document.
- Milestone: documented accuracy report (pass rate per ratio type, per company) and a runbook for adding a new company (upload PDF + optional ground-truth JSON).
## 8. Configuration Reference
| Setting | Recommended Value | Rationale |
|---|---|---|
| OCR model | PaddleOCR-VL-1.6 (0.9B, local CPU/GPU) | Best accuracy/size trade-off currently benchmarked, native markdown export[^4][^5] |
| Chunk size | 600 tokens, 80-token overlap, page-boundary aware | Balances retrieval precision with context continuity across a page |
| Embedding model | NIM `nv-embedqa-e5-v5` | Optimized for QA retrieval, matches Qdrant's cosine-similarity default[^16] |
| Vector DB | Qdrant Cloud Free (1 GB RAM, cosine distance, 768-dim) | Free tier sufficient for pilot scale (~1M vectors)[^9][^10] |
| LLM | NIM `nemotron-3-nano-30b-a3b` (start), escalate to `nemotron-3-ultra-550b-a55b` if extraction accuracy is insufficient | Mid-size MoE balances tool-calling reliability and free-tier cost; Ultra offers 1M context and stronger reasoning if needed[^14][^15] |
| Tolerance for eval | 0.1 (1 decimal place) after unit normalization | Matches the user's stated rounding requirement |
| Agent max iterations | 15-20 tool calls per document | Enough for multi-hop retrieval + 4 ratio computations without runaway loops |
## 9. Key Risks and Mitigations
Grounding fidelity is the single largest risk: an LLM can hallucinate a `source_text` that sounds plausible but doesn't appear verbatim in the markdown. Phase 6's grounding check (assert `source_text` is a substring of the mounted markdown, allowing for OCR whitespace normalization) should be a hard test gate, not just a nice-to-have, since the entire evaluation's credibility depends on traceable provenance.

Unit and sign inconsistencies between ground-truth sources (Stock Analysis vs. Simply Wall St vs. WSJ) mean some ground-truth ratios may themselves disagree slightly across providers — the tolerance of 0.1 partially absorbs this, but Phase 7 should log which provider each ground-truth ratio came from so discrepancies can be diagnosed rather than blamed on the agent.

Bank/insurer edge cases (no fixed Current Ratio) require the system prompt to explicitly enumerate which ratios are inapplicable for financial-sector SIC codes, otherwise the agent may attempt to force a Current Ratio computation using Total Current Liabilities fields that don't exist in a bank's balance sheet structure, producing a spurious value with fabricated sources.
</content>

---

## References

1. [Deep Agents overview - Docs by LangChain](https://docs.langchain.com/oss/python/deepagents/overview) - deepagents is a standalone library built on top of LangChain's core building blocks for agents. It u...

2. [Mirage - Strukto](https://docs.mirage.strukto.ai/home/introduction) - Mirage is a Unified Virtual Filesystem for AI agents. It mounts your apps, services, and systems beh...

3. [Mirage · Unified Virtual Filesystem for AI Agents - Strukto](https://www.strukto.ai/mirage) - Mirage is a virtualization layer for AI agents, mounting data sources, services, and tools as one vi...

4. [PaddlePaddle/PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) - PaddleOCR-VL-1.6 introduces a region-aware data optimization framework that identifies weak regions ...

5. [PaddleOCR-VL-1.6 - a PaddlePaddle Collection](https://huggingface.co/collections/PaddlePaddle/paddleocr-vl-16) - PaddleOCR-VL-1.6: Expanding the Frontier of Document Parsing with Under-Optimized Region Refinement ...

6. [datalab-to/chandra-ocr-2](https://huggingface.co/datalab-to/chandra-ocr-2) - Chandra 2 is a state of the art OCR model from Datalab that outputs markdown, HTML, and JSON. It is ...

7. [datalab-to/chandra](https://huggingface.co/datalab-to/chandra) - Chandra is an OCR model that outputs markdown, HTML, and JSON. It is highly accurate at extracting t...

8. [Chandra OCR in 9 mins!](https://www.youtube.com/watch?v=MSsYL8EpfDw) - Chandra is an OCR model that outputs markdown, HTML, and JSON. It is highly accurate at extracting t...

9. [Pricing for Cloud and Vector Database Solutions Qdrant](https://qdrant.tech/pricing/) - The free tier includes 1GB RAM and 4GB disk storage, The Free Tier is ideal for testing, and prototy...

10. [Qdrant Pricing 2026: Plans, Costs & What You'll Pay](https://checkthat.ai/brands/qdrant/pricing) - Qdrant offers two free options: a managed free tier on Qdrant Cloud (0.5 vCPU, 1GB RAM, 4GB disk, no...

11. [Creating a Qdrant Cloud Cluster](https://qdrant.tech/documentation/cloud/create-cluster/) - Free tier clusters are perfect for prototyping and testing. configuration supports serving about 1 M...

12. [langchain-ai/deepagents: The batteries-included agent ...](https://github.com/langchain-ai/deepagents) - Deep Agents is an open source agent harness — an opinionated agent that runs out of the box. Extend,...

13. [strukto-ai/mirage: The World's First Unified Virtual ...](https://github.com/strukto-ai/mirage) - Mirage is a Unified Virtual File System for AI Agents: it mounts services and data sources like S3, ...

14. [Explore Reasoning Models | Try NVIDIA NIM APIs](https://build.nvidia.com/explore/reasoning) - MiniMax M3 Preview is a multimodal MoE vision-language model with strong reasoning, coding, and tool...

15. [Models | Try NVIDIA NIM APIs](https://build.nvidia.com/models) - nemotron-3-nano-omni-30b-a3b-reasoning. Nemotron 3 Nano Omni is an omni-modal reasoning model that u...

16. [langchain-ai/langchain: The agent engineering platform.](https://github.com/langchain-ai/langchain) - LangChain is a framework for building agents and LLM-powered applications. Deep Agents — Build agent...

17. [Releases · strukto-ai/mirage](https://github.com/strukto-ai/mirage/releases) - a unified virtual filesystem for AI agents. Documentation — https://docs.mirage.strukto.ai Install #...

18. [mirage/CLAUDE.md at main · strukto-ai ...](https://github.com/strukto-ai/mirage/blob/main/CLAUDE.md) - MIRAGE is a package that allows you to mount anything as a filesystem and make it usable by AI Agent...

19. [Issues · strukto-ai/mirage](https://github.com/strukto-ai/mirage/issues) - A Unified Virtual Filesystem For AI Agents. Contribute to strukto-ai/mirage development by creating ...

