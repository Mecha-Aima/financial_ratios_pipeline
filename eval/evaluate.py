"""
evaluation/scorer.py
====================
Score the agent's extracted financial ratios against ground truth.

Scoring
-------
For each ratio in a ``GroundTruth`` record, the agent's answer is compared
to the expected value using absolute tolerance from ``settings.eval_tolerance``.

A result is **PASS** if ``|expected - extracted| ≤ settings.eval_tolerance``.

Public API
----------
``score_answer(question, answer, expected_value) -> RatioScore``
    Parse a numeric value from the agent's answer and compare to ground truth.

``evaluate_dataset(dataset_path) -> EvalReport``
    Run all questions in a JSONL ground-truth file through the agent and
    produce a summary report.

``evaluate_report(report, ground_truth, year) -> list[dict]``
    Compare a structured ``RatioReport`` with a ground-truth JSON
    (development plan, section 5a), converting units deterministically.

``ungrounded_sources(report, markdown) -> list[str]``
    List cited ``source_text`` snippets that don't appear in the report markdown.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent.prompts import RATIOS
from agent.schemas import RatioReport
from config import settings

log = logging.getLogger(__name__)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class RatioScore:
    """Result for a single ratio extraction attempt."""

    question: str
    expected: float
    extracted: float | None
    passed: bool
    agent_answer: str
    error: str = ""

    @property
    def delta(self) -> float | None:
        if self.extracted is None:
            return None
        return abs(self.expected - self.extracted)


@dataclass
class EvalReport:
    """Aggregate evaluation report."""

    scores: list[RatioScore] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.scores)

    @property
    def passed(self) -> int:
        return sum(1 for s in self.scores if s.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def summary(self) -> str:
        return (
            f"Pass: {self.passed}/{self.total} ({self.pass_rate:.1%})\n"
            + "\n".join(
                f"  {'✓' if s.passed else '✗'} {s.question[:60]!r}: "
                f"expected={s.expected}, extracted={s.extracted}"
                for s in self.scores
            )
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

_NUMBER_RE = re.compile(
    r"""
    [-+]?                   # optional sign
    (?:
        \d{1,3}             # leading digits
        (?:,\d{3})*         # optional thousands separators
        (?:\.\d+)?          # optional decimal
        |
        \d+\.\d+            # decimal-only form
    )
    (?:\s*%)?               # optional trailing %
    """,
    re.VERBOSE,
)


def _parse_number(text: str) -> float | None:
    """
    Extract the first plausible numeric value from a text string.

    Handles thousands separators (e.g. ``"1,234.56"``) and percent signs
    (``"24.5%"`` → ``0.245`` … actually kept as-is, caller decides).
    """
    match = _NUMBER_RE.search(text)
    if not match:
        return None
    raw = match.group().replace(",", "").replace("%", "").strip()
    try:
        return float(raw)
    except ValueError:
        return None


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_answer(
    question: str,
    agent_answer: str,
    expected_value: float,
    tolerance: float | None = None,
) -> RatioScore:
    """
    Compare the agent's answer to an expected numeric value.

    Parameters
    ----------
    question:
        The original question posed to the agent.
    agent_answer:
        The agent's full text response.
    expected_value:
        Ground-truth numeric value.
    tolerance:
        Absolute tolerance override.  Uses ``settings.eval_tolerance`` if None.

    Returns
    -------
    RatioScore
    """
    tol = tolerance if tolerance is not None else settings.eval_tolerance
    extracted = _parse_number(agent_answer)

    if extracted is None:
        return RatioScore(
            question=question,
            expected=expected_value,
            extracted=None,
            passed=False,
            agent_answer=agent_answer,
            error="Could not extract a number from agent answer.",
        )

    passed = abs(expected_value - extracted) <= tol
    return RatioScore(
        question=question,
        expected=expected_value,
        extracted=extracted,
        passed=passed,
        agent_answer=agent_answer,
    )


def evaluate_dataset(
    dataset_path: Path,
    run_agent: Callable[[str], str] | None = None,
) -> EvalReport:
    """
    Evaluate all questions in a JSONL ground-truth file.

    Expected JSONL format (one record per line)::

        {"question": "...", "expected": 0.245}

    Parameters
    ----------
    dataset_path:
        Path to the JSONL file.
    run_agent:
        Callable that takes a query string and returns the agent's answer.
        Defaults to ``agent.runner.run_query`` if None.

    Returns
    -------
    EvalReport
    """
    if run_agent is None:
        from agent.runner import run_query
        run_agent = run_query

    records = []
    with dataset_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    report = EvalReport()
    for rec in records:
        question: str = rec["question"]
        expected: float = float(rec["expected"])
        try:
            answer = run_agent(question)
            score = score_answer(question, answer, expected)
        except Exception as exc:
            log.error("Agent error for %r: %s", question[:60], exc)
            score = RatioScore(
                question=question,
                expected=expected,
                extracted=None,
                passed=False,
                agent_answer="",
                error=str(exc),
            )
        report.scores.append(score)
        log.info("%s | %s", "PASS" if score.passed else "FAIL", question[:60])

    log.info("Evaluation complete: %s", report.summary())
    return report


# ── Structured report evaluation (Phase 7) ────────────────────────────────────

_PERCENT = {"%", "percent", "pct", "percentage"}


def find_ground_truth(ticker: str, root: Path) -> Path | None:
    """Locate ``<TICKER>.json`` or the AIA dataset's ``<TICKER>_ratios.json``, in any subfolder."""
    for name in (f"{ticker}.json", f"{ticker}_ratios.json"):
        if hits := sorted(root.rglob(name)):
            return hits[0]
    return None


def _to_unit(value: float, unit: str, target: str) -> float:
    """Convert between fraction and percentage; 'ratio' and 'x' are both plain numbers."""
    unit = "%" if unit.lower() in _PERCENT else unit
    if unit == target or {unit, target} <= {"ratio", "x"}:
        return value
    return value * 100 if target == "%" else value / 100


def evaluate_report(
    report: RatioReport,
    ground_truth: dict | Path,
    year: str,
    tolerance: float | None = None,
) -> list[dict]:
    """
    Grade each ratio against ground truth after converting it to the ratio's
    canonical unit; values are rounded to 1 decimal place before comparison.
    """
    tol = tolerance if tolerance is not None else settings.eval_tolerance
    gt = json.loads(ground_truth.read_text()) if isinstance(ground_truth, Path) else ground_truth
    results = []
    for r in report.ratios:
        entry = gt.get("ratios", {}).get(r.ratio_name)
        if not entry or year not in entry or r.ratio_name not in RATIOS:
            results.append(
                {"ratio_name": r.ratio_name, "actual": r.value, "status": "no_ground_truth"}
            )
            continue
        unit = RATIOS[r.ratio_name][1]
        expected = round(_to_unit(float(entry[year]), entry.get("unit", "ratio"), unit), 1)
        actual = round(r.value, 1)
        delta = round(abs(expected - actual), 3)
        results.append({
            "ratio_name": r.ratio_name,
            "expected": expected,
            "actual": actual,
            "unit": unit,
            "delta": delta,
            "status": "pass" if delta <= tol else "fail",
            "gt_source": entry.get("source", ""),
        })
    return results


def _normalize(text: str) -> str:
    """Collapse whitespace and markdown table/emphasis marks so OCR spacing doesn't matter."""
    return re.sub(r"\s+", " ", re.sub(r"[|*_`]", " ", text)).strip().lower()


def ungrounded_sources(report: RatioReport, markdown: str) -> list[str]:
    """Return the cited source_text snippets that are not present in the markdown."""
    haystack = _normalize(markdown)
    return [
        f"{r.ratio_name}: {e.entity_name}"
        for r in report.ratios
        for e in r.source
        if _normalize(e.source_text) not in haystack
    ]
