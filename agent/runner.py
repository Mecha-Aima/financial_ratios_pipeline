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

``build_agent() -> Any``
    Construct the agent without running it (useful for testing the setup).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_openai import ChatOpenAI
from mirage import MountMode, Workspace
from mirage.agents.langchain import (
    LangchainWorkspace,
    build_system_prompt,
    extract_text,
)
from mirage.resource.ram import RAMResource

from agent.tools import AGENT_TOOLS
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
) -> tuple[Any, Workspace]:
    """
    Construct a LangChain Deep Agent backed by a Mirage workspace.

    Parameters
    ----------
    workspace:
        Optional pre-built ``Workspace``.  Useful for tests that inject a
        custom workspace (e.g. with local RAM instead of GCS).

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
    ) + _DOMAIN_PROMPT

    agent = create_deep_agent(
        model=llm,
        system_prompt=system_prompt,
        backend=LangchainWorkspace(workspace),
        tools=AGENT_TOOLS,
        max_iterations=settings.agent_max_iterations,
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
    result = agent.invoke({
        "messages": [{"role": "user", "content": query}],
    })
    texts = list(extract_text(result["messages"][-1:]))
    answer = "\n".join(texts) if texts else "(no answer)"
    log.info("Agent answer for %r: %s", query[:60], answer[:120])
    return answer
