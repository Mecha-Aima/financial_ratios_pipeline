"""Phase 10: regression aggregation and report formatting."""

from __future__ import annotations

from scripts.run_regression import render_markdown, summarize


def _run(ticker: str, statuses: list[str], ungrounded: int, agent_s: float) -> dict:
    """A run result with one cited figure per ratio."""
    names = ["Current Ratio", "Debt Ratio", "Gross Margin"][: len(statuses)]
    return {
        "ticker": ticker,
        "sector": "Retail",
        "report": {"ratios": [{"ratio_name": n, "source": [{}]} for n in names]},
        "evaluation": [{"ratio_name": n, "status": s} for n, s in zip(names, statuses)],
        "ungrounded": ["x"] * ungrounded,
        "latency_s": {"agent": agent_s},
        "run_id": None,
    }


def test_summarize_and_render() -> None:
    results = [
        _run("SBRY", ["pass", "fail", "no_ground_truth"], ungrounded=1, agent_s=10.0),
        _run("TSCO", ["pass", "pass"], ungrounded=0, agent_s=20.0),
        {"ticker": "PRU", "error": "OCR timeout"},
    ]
    s = summarize(results)
    assert s["ratios"]["Current Ratio"] == {"graded": 2, "passed": 2}
    assert s["ratios"]["Debt Ratio"] == {"graded": 2, "passed": 1}
    assert "Gross Margin" not in s["ratios"]
    assert s["accuracy"] == 0.75
    assert s["grounding_rate"] == 0.8
    assert s["agent_latency_s"] == {"mean": 15.0, "max": 20.0}
    md = render_markdown(s)
    assert "Overall accuracy: 75%" in md and "| PRU | | error: OCR timeout | | |" in md


def test_summarize_empty() -> None:
    s = summarize([{"ticker": "PRU", "error": "boom"}])
    assert s["accuracy"] is None and s["agent_latency_s"] is None
    assert "n/a" in render_markdown(s)
