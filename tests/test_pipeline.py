"""End-to-end run for one company with the agent and storage mocked out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import pipeline
from agent.runner import RunResult
from agent.schemas import RatioReport


def test_run_company_from_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "md").mkdir()
    (tmp_path / "md" / "SBRY_2025.md").write_text("| Total current assets | 4,200 |")
    (tmp_path / "SBRY.json").write_text(
        json.dumps(
            {"sector": "Retail", "ratios": {"Current Ratio": {"2025": 0.72, "unit": "ratio"}}}
        )
    )
    monkeypatch.setattr(pipeline, "MD_CACHE", tmp_path / "md")
    monkeypatch.setattr(pipeline, "GROUND_TRUTH", tmp_path)
    report = RatioReport(
        ticker="SBRY",
        fiscal_year="2025",
        ratios=[
            {
                "ratio_name": "Current Ratio",
                "formula": "a / b",
                "value": 0.72,
                "source": [
                    {
                        "entity_name": "Total current assets",
                        "page": "1",
                        "value": 4200,
                        "source_text": "Total current assets 4,200",
                    }
                ],
            }
        ],
    )
    monkeypatch.setattr(
        pipeline, "extract_ratios", lambda t, y: RunResult(report=report, run_id="r1")
    )

    out = pipeline.run_company("SBRY", "2025")
    assert out["sector"] == "Retail"
    assert out["evaluation"][0]["status"] == "pass"
    assert out["ungrounded"] == []
    assert out["run_id"] == "r1"
