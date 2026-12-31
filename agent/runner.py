"""
agent/runner.py
===============
Construct and run the LangChain Deep Agent backed by a Mirage workspace.

The agent is a Deep Agent (LangChain's long-horizon coding agent framework)
that operates over a Mirage virtual filesystem.  Mirage mounts:

* ``/markdown`` — GCS bucket (read-only) containing OCR'd Markdown files
* ``/ground_truth`` — local RAM-backed read-only mount for evaluation fixtures

The agent also has access to the ``AGENT_TOOLS`` (``retrieve_chunks``,
``safe_calc``) defined in ``agent/tools.py``.

Public API
----------
``run_query(query: str) -> str``
    Run the agent on a natural-language question and return the answer.

``extract_ratios(ticker, fiscal_year) -> RunResult``
    Run the agent to produce a structured ``RatioReport`` for one company,
    traced in LangSmith when tracing is enabled.

``build_agent() -> Any``
    Construct the agent without running it (useful for testing the setup).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents.structured_output import ToolStrategy
from langchain_core.tracers.context import collect_runs
from langchain_openai import ChatOpenAI
from mirage import MountMode, Workspace
from mirage.agents.langchain import (
    LangchainWorkspace,
    build_system_prompt,
    extract_text,
)
from mirage.resource.ram import RAMResource

from agent.prompts import RATIOS, applicable_ratios, ratio_instructions
from agent.schemas import RatioReport
from agent.tools import AGENT_TOOLS
from eval.evaluate import find_ground_truth
from config import settings

log = logging.getLogger(__name__)

# ── System prompt suffix ──────────────────────────────────────────────────────

_DOMAIN_PROMPT = """
You are a financial analyst AI that extracts precise financial ratios from
annual report documents.

Available tools:
- ``retrieve_chunks``: Semantic search over OCR'd annual report content.
- ``safe_calc``: Safe arithmetic evaluator for computing ratios.

When answering a question about a financial ratio:
1. Use ``retrieve_chunks`` to find the relevant passages.
2. Extract the precise numbers from those passages.
3. Use ``safe_calc`` if you need to compute a derived ratio.
4. State the final answer with the source document and page reference.
5. If a value cannot be found, say so explicitly — never guess.

Always cite the source document and page number for each number you use.
"""


def build_agent(
    workspace: Workspace | None = None,
    instructions: str = _DOMAIN_PROMPT,
    response_format: Any = None,
) -> tuple[Any, Workspace]:
    """
    Construct a LangChain Deep Agent backed by a Mirage workspace.

    Parameters
    ----------
    workspace:
        Optional pre-built ``Workspace``.  Useful for tests that inject a
        custom workspace (e.g. with local RAM instead of GCS).
    instructions:
        Task prompt appended after the Mirage mount description.
    response_format:
        Optional structured-output strategy (e.g. ``ToolStrategy(RatioReport)``).

    Returns
    -------
    tuple[agent, workspace]
        The constructed deep agent and the workspace it uses.
    """
    from deepagents import create_deep_agent  # type: ignore[import-not-found]

    if workspace is None:
        from agent.workspace import get_workspace
        workspace = get_workspace()

    llm = ChatOpenAI(
        model=settings.nim_chat_model,
        api_key=settings.nvidia_api_key,  # type: ignore[arg-type]
        base_url=settings.nim_base_url,
        temperature=0.0,
    )

    system_prompt = build_system_prompt(
        mount_info={
            "/": "Agent scratch space (read/write)",
            "/markdown": "GCS bucket containing OCR'd Markdown files (read-only)",
            "/pdfs": "Local raw PDF files of annual reports (read-only)",
            "/ground_truth": "Local ground truth financial ratios (read-only)",
        },
    ) + instructions

    agent = create_deep_agent(
        model=llm,
        system_prompt=system_prompt,
        backend=LangchainWorkspace(workspace),
        tools=AGENT_TOOLS,
        response_format=response_format,
    )

    log.info("Agent built with model=%s, max_iter=%d", settings.nim_chat_model, settings.agent_max_iterations)
    return agent, workspace


def run_query(query: str, workspace: Workspace | None = None) -> str:
    """
    Run a financial analysis query through the Deep Agent.

    Parameters
    ----------
    query:
        Natural-language question (e.g. "What is Prudential's net profit
        margin for FY2023?").
    workspace:
        Optional Mirage workspace.  Defaults to a fresh RAM-backed workspace.

    Returns
    -------
    str
        The agent's final text answer.
    """
    agent, _ = build_agent(workspace=workspace)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"recursion_limit": _recursion_limit()},
    )
    texts = list(extract_text(result["messages"][-1:]))
    answer = "\n".join(texts) if texts else "(no answer)"
    log.info("Agent answer for %r: %s", query[:60], answer[:120])
    return answer


def _recursion_limit() -> int:
    """Graph-step cap: each tool call is a model step plus a tool step."""
    return 2 * settings.agent_max_iterations + 1


@dataclass
class RunResult:
    """A structured report plus the run id, which is the LangSmith trace id when tracing is on."""

    report: RatioReport
    run_id: str | None


def target_ratios(ticker: str, ground_truth_dir: Path = Path("data/ground_truth")) -> list[str]:
    """Ratios to attempt: those in the ticker's ground truth if present, else all that apply."""
    gt_path = find_ground_truth(ticker, ground_truth_dir)
    if gt_path is None:
        return applicable_ratios(None)
    gt = json.loads(gt_path.read_text())
    allowed = applicable_ratios(gt.get("sector"))
    listed = [name for name in gt.get("ratios", {}) if name in RATIOS and name in allowed]
    return listed or allowed


def extract_ratios(
    ticker: str,
    fiscal_year: str,
    workspace: Workspace | None = None,
    agent: Any = None,
) -> RunResult:
    """Run the agent for one company and return its validated ``RatioReport``."""
    if agent is None:
        instructions = ratio_instructions(ticker, fiscal_year, target_ratios(ticker))
        agent, _ = build_agent(
            workspace=workspace,
            instructions=instructions,
            response_format=ToolStrategy(RatioReport),
        )
    config = {
        "recursion_limit": _recursion_limit(),
        "run_name": f"ratio-extraction-{ticker}-{fiscal_year}",
        "tags": ["ratio-extraction", ticker],
        "metadata": {"ticker": ticker, "fiscal_year": fiscal_year},
    }
    task = f"Extract the ratios for {ticker} FY{fiscal_year}."
    with collect_runs() as cb:
        result = agent.invoke({"messages": [{"role": "user", "content": task}]}, config=config)
    report = result.get("structured_response")
    if not isinstance(report, RatioReport):
        raise RuntimeError(f"Agent finished without a RatioReport for {ticker} {fiscal_year}.")
    run_id = str(cb.traced_runs[0].id) if cb.traced_runs else None
    log.info(
        "Extracted %d ratios for %s %s (run %s)", len(report.ratios), ticker, fiscal_year, run_id
    )
    return RunResult(report=report, run_id=run_id)
