"""
agent/tools.py
==============
Custom LangChain tools for the financial-ratio extraction Deep Agent.

Tools
-----
``retrieve_chunks``
    Semantic search over the Qdrant vector store.  Returns a formatted
    context string containing the top-k relevant Markdown chunks.

``safe_eval``
    Arithmetic evaluator that executes a restricted AST subset.
    Only ``BinOp``, ``UnaryOp``, ``Num`` / ``Constant``, and ``Name`` nodes
    are allowed — **no function calls, no attribute access, no imports**.
    This prevents prompt-injection exploits via mathematical expressions.
"""

from __future__ import annotations

import ast
import logging
import operator
from typing import Any

from langchain_core.tools import tool

from storage.retriever import retrieve

log = logging.getLogger(__name__)

# ── Safe arithmetic evaluator ─────────────────────────────────────────────────

_ALLOWED_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_ALLOWED_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST, variables: dict[str, float]) -> float:
    """
    Recursively evaluate an AST node.

    Raises
    ------
    ValueError
        If the node type is not in the allow-list.
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Non-numeric constant: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise ValueError(f"Unknown variable: {node.id!r}")
        return variables[node.id]

    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed operator: {type(node.op).__name__}")
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        return op_fn(left, right)

    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, variables))

    raise ValueError(f"Disallowed AST node type: {type(node).__name__}")


def safe_eval_expression(expression: str, variables: dict[str, float] | None = None) -> float:
    """
    Evaluate a safe arithmetic expression string.

    Parameters
    ----------
    expression:
        Arithmetic expression, e.g. ``"net_income / revenue * 100"``.
    variables:
        Optional variable name → float mapping, e.g. ``{"net_income": 500, "revenue": 2000}``.

    Returns
    -------
    float
        The numeric result.

    Raises
    ------
    ValueError
        On any disallowed syntax.
    SyntaxError
        If the expression is not valid Python.
    ZeroDivisionError
        On division by zero.
    """
    tree = ast.parse(expression.strip(), mode="eval")
    return _eval_node(tree, variables or {})


# ── LangChain Tools ───────────────────────────────────────────────────────────

@tool
def retrieve_chunks(query: str, top_k: int = 5, source: str | None = None) -> str:
    """
    Search the financial document vector store for relevant Markdown chunks.

    Use this tool whenever you need to look up a specific financial ratio,
    line item, or contextual passage from the OCR'd annual reports.

    Parameters
    ----------
    query:
        A natural-language search query describing the information needed.
    top_k:
        Number of document chunks to retrieve (default 5).
    source:
        Optional report file name (e.g. ``"SBRY_2025.md"``) to search one company only.

    Returns
    -------
    str
        Formatted context block containing the most relevant passages,
        each tagged with its source file and page number.
    """
    results = retrieve(query, top_k=top_k, source=source)
    if not results:
        return "No relevant passages found."

    lines: list[str] = ["### Retrieved Context\n"]
    for i, r in enumerate(results, 1):
        lines.append(
            f"**[{i}] {r.get('source', 'unknown')} — page {r.get('page_index', '?') + 1}**"
            f" (score: {r.get('score', 0):.3f})"
        )
        lines.append(r.get("text", ""))
        lines.append("")

    return "\n".join(lines)


@tool
def safe_calc(expression: str) -> str:
    """
    Safely evaluate an arithmetic expression (no function calls allowed).

    Use this tool to perform ratio calculations, percentage conversions,
    or any arithmetic needed to derive a financial metric.

    Examples of valid expressions::

        "1234.56 / 5000 * 100"      # → 24.691...
        "net_income / revenue"      # with variables keyword not supported here
        "(12.5 + 3.7) * 2"

    Parameters
    ----------
    expression:
        Arithmetic expression string.  Variables are not supported; substitute
        numeric values directly.

    Returns
    -------
    str
        The numeric result as a string, or an error message prefixed with
        ``"ERROR:"`` if evaluation fails.
    """
    try:
        result = safe_eval_expression(expression)
        return str(result)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
        log.warning("safe_calc error for %r: %s", expression, exc)
        return f"ERROR: {exc}"


@tool
def compute_ratio(name: str, formula: str, variables: dict[str, float]) -> str:
    """
    Compute a named financial ratio from a formula and the figures it uses.

    Example: name="Current Ratio", formula="current_assets / current_liabilities",
    variables={"current_assets": 4200.0, "current_liabilities": 5800.0}.
    Returns the result with the formula, or a message starting with "ERROR:".
    """
    try:
        value = safe_eval_expression(formula, variables)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as exc:
        log.warning("compute_ratio error for %s %r: %s", name, formula, exc)
        return f"ERROR: {exc}"
    return f"{name} = {formula} = {value:.6g}"


# ── Tool registry ─────────────────────────────────────────────────────────────

AGENT_TOOLS = [retrieve_chunks, safe_calc, compute_ratio]
