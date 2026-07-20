"""
tests/test_phase5_evaluation.py
================================
Phase 5 — Evaluation scorer unit tests (no agent needed, mocked).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.evaluate import EvalReport, RatioScore, _parse_number, score_answer


# ── _parse_number ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("The P/E ratio is 12.5", 12.5),
    ("Revenue: 1,234.56 million", 1234.56),
    ("Margin: 24.5%", 24.5),
    ("Loss of -3.2%", -3.2),
    ("Value: +0.05", 0.05),
    ("No numbers here", None),
])
def test_parse_number(text: str, expected: float | None) -> None:
    result = _parse_number(text)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected, rel=1e-4)


# ── score_answer ──────────────────────────────────────────────────────────────

def test_score_answer_pass() -> None:
    score = score_answer("Q?", "The ratio is 12.5", 12.5, tolerance=0.1)
    assert score.passed is True
    assert score.extracted == pytest.approx(12.5)


def test_score_answer_fail_outside_tolerance() -> None:
    score = score_answer("Q?", "The ratio is 15.0", 12.5, tolerance=0.1)
    assert score.passed is False


def test_score_answer_no_number_extracted() -> None:
    score = score_answer("Q?", "I cannot determine the ratio.", 12.5)
    assert score.passed is False
    assert score.extracted is None
    assert score.error != ""


# ── EvalReport ────────────────────────────────────────────────────────────────

def test_eval_report_pass_rate() -> None:
    report = EvalReport(scores=[
        RatioScore("Q1", 10.0, 10.0, True, "answer"),
        RatioScore("Q2", 20.0, 25.0, False, "answer"),
    ])
    assert report.total == 2
    assert report.passed == 1
    assert report.pass_rate == pytest.approx(0.5)


def test_eval_report_summary_contains_pass_fail() -> None:
    report = EvalReport(scores=[
        RatioScore("Q1", 10.0, 10.0, True, "answer"),
    ])
    summary = report.summary()
    assert "Pass:" in summary
    assert "✓" in summary


# ── evaluate_dataset ──────────────────────────────────────────────────────────

def test_evaluate_dataset_with_mock_agent(tmp_path: Path) -> None:
    """evaluate_dataset must run each record through the injected agent callable."""
    dataset = tmp_path / "ground_truth.jsonl"
    records = [
        {"question": "What is the P/E ratio?", "expected": 12.5},
        {"question": "What is the P/B ratio?", "expected": 1.8},
    ]
    with dataset.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    def mock_agent(query: str) -> str:
        if "P/E" in query:
            return "The P/E ratio is 12.5"
        return "The P/B ratio is 1.8"

    from eval.evaluate import evaluate_dataset
    report = evaluate_dataset(dataset, run_agent=mock_agent)

    assert report.total == 2
    assert report.passed == 2
    assert report.pass_rate == 1.0
