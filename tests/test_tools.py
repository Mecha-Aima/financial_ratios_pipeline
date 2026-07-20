"""
tests/test_phase4_agent_tools.py
=================================
Phase 4 — Agent tools unit tests.

Tests the ``safe_eval_expression`` function thoroughly (the safety-critical
component) and the ``retrieve_chunks`` / ``safe_calc`` LangChain tools.
"""

from __future__ import annotations

import pytest

from agent.tools import safe_eval_expression


# ── safe_eval_expression ──────────────────────────────────────────────────────

@pytest.mark.parametrize("expr,expected", [
    ("1 + 2", 3.0),
    ("10 / 4", 2.5),
    ("2 ** 8", 256.0),
    ("100 * 0.245", 24.5),
    ("-5 + 10", 5.0),
    ("(1 + 2) * 3", 9.0),
    ("1000 / 2000 * 100", 50.0),
    ("3.14159 * 2", 6.28318),
])
def test_safe_eval_valid_expressions(expr: str, expected: float) -> None:
    result = safe_eval_expression(expr)
    assert abs(result - expected) < 1e-6, f"Expected {expected}, got {result} for {expr!r}"


@pytest.mark.parametrize("expr", [
    "__import__('os').system('ls')",
    "exec('print(1)')",
    "eval('1+1')",
    "open('/etc/passwd').read()",
    "[x for x in range(10)]",
    "lambda x: x",
])
def test_safe_eval_blocks_dangerous_expressions(expr: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval_expression(expr)


def test_safe_eval_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_eval_expression("1 / 0")


def test_safe_eval_with_variables() -> None:
    result = safe_eval_expression(
        "net_income / revenue * 100",
        variables={"net_income": 500.0, "revenue": 2000.0},
    )
    assert abs(result - 25.0) < 1e-9


def test_safe_eval_unknown_variable_raises() -> None:
    with pytest.raises(ValueError, match="Unknown variable"):
        safe_eval_expression("x + 1", variables={})


# ── safe_calc tool ────────────────────────────────────────────────────────────

def test_safe_calc_tool_valid() -> None:
    from agent.tools import safe_calc
    result = safe_calc.invoke({"expression": "2 * 3"})
    assert result == "6.0"


def test_safe_calc_tool_error_prefix() -> None:
    from agent.tools import safe_calc
    result = safe_calc.invoke({"expression": "import os"})
    assert result.startswith("ERROR:")


# ── retrieve_chunks tool ──────────────────────────────────────────────────────

def test_retrieve_chunks_tool_formats_output() -> None:
    from unittest.mock import patch

    fake_results = [
        {"text": "EBITDA: £500m", "source": "report.md", "page_index": 2, "section": "EBITDA", "chunk_index": 5, "score": 0.95}
    ]
    with patch("agent.tools.retrieve", return_value=fake_results):
        from agent.tools import retrieve_chunks
        output = retrieve_chunks.invoke({"query": "EBITDA", "top_k": 1})

    assert "EBITDA: £500m" in output
    assert "report.md" in output


def test_retrieve_chunks_tool_empty_result() -> None:
    from unittest.mock import patch

    with patch("agent.tools.retrieve", return_value=[]):
        from agent.tools import retrieve_chunks
        output = retrieve_chunks.invoke({"query": "nonexistent", "top_k": 1})

    assert "No relevant passages found" in output
