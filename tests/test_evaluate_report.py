"""Phase 7: structured report evaluation, unit conversion and grounding check."""

from __future__ import annotations

import pytest

from agent.schemas import RatioReport
from eval.evaluate import _to_unit, evaluate_report, ungrounded_sources


def _report(**values: float) -> RatioReport:
    """Build a report with one empty-sourced ratio per keyword."""
    return RatioReport(
        ticker="SBRY",
        fiscal_year="2025",
        ratios=[
            {"ratio_name": name.replace("_", " "), "formula": "x", "value": v, "source": []}
            for name, v in values.items()
        ],
    )


GT = {
    "ticker": "SBRY",
    "ratios": {
        "Current Ratio": {"2025": 0.72, "2024": 0.75, "unit": "ratio", "source": "BS p112"},
        "Gross Margin": {"2025": 0.071, "unit": "ratio"},
        "Net Profit Margin": {"2025": 1.4, "unit": "%"},
        "Debt to Equity": {"2025": 2.5, "unit": "x"},
    },
}


@pytest.mark.parametrize(
    "value,unit,target,expected",
    [
        (0.071, "ratio", "%", 7.1),
        (7.1, "%", "ratio", 0.071),
        (2.5, "x", "ratio", 2.5),
        (1.4, "%", "%", 1.4),
    ],
)
def test_unit_conversion(value: float, unit: str, target: str, expected: float) -> None:
    assert _to_unit(value, unit, target) == pytest.approx(expected)


def test_evaluate_report_statuses() -> None:
    report = _report(
        Current_Ratio=0.724,
        Gross_Margin=7.12,
        Net_Profit_Margin=2.0,
        Debt_to_Equity=2.5,
        Quick_Ratio=0.5,
    )
    rows = {r["ratio_name"]: r for r in evaluate_report(report, GT, "2025", tolerance=0.1)}
    assert rows["Current Ratio"]["status"] == "pass"
    assert rows["Gross Margin"]["expected"] == 7.1
    assert rows["Gross Margin"]["status"] == "pass"
    assert rows["Net Profit Margin"]["status"] == "fail"
    assert rows["Debt to Equity"]["status"] == "pass"
    assert rows["Quick Ratio"]["status"] == "no_ground_truth"


def test_missing_year_is_no_ground_truth() -> None:
    rows = evaluate_report(_report(Gross_Margin=7.1), GT, "2024")
    assert rows[0]["status"] == "no_ground_truth"


def test_grounding_ignores_spacing_and_table_marks() -> None:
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
                        "page": "112",
                        "value": 4200,
                        "source_text": "Total current assets  4,200",
                    },
                    {
                        "entity_name": "Total current liabilities",
                        "page": "112",
                        "value": 5800,
                        "source_text": "Total current liabilities 9,999",
                    },
                ],
            }
        ],
    )
    markdown = "| **Total current assets** | 4,200 |\n| Total current liabilities | (5,800) |"
    assert ungrounded_sources(report, markdown) == ["Current Ratio: Total current liabilities"]


def test_aia_ground_truth_file(tmp_path) -> None:  # noqa: ANN001
    """Per-country layout: <TICKER>_ratios.json in a country folder, unit "percent" or none."""
    from pathlib import Path

    from eval.evaluate import find_ground_truth

    (tmp_path / "UK").mkdir()
    fixture = Path(__file__).parent / "fixtures" / "CPG_ratios.json"
    (tmp_path / "UK" / "CPG_ratios.json").write_text(fixture.read_text())
    gt_path = find_ground_truth("CPG", tmp_path)
    assert gt_path == tmp_path / "UK" / "CPG_ratios.json"
    assert find_ground_truth("MISSING", tmp_path) is None

    report = _report(
        Current_Ratio=0.73, Debt_Ratio=0.9, Operating_Margin=6.41, Net_Profit_Margin=4.08
    )
    rows = {r["ratio_name"]: r for r in evaluate_report(report, gt_path, "2025", tolerance=0.1)}
    assert (
        rows["Operating Margin"]["expected"] == 6.4 and rows["Operating Margin"]["status"] == "pass"
    )
    assert rows["Net Profit Margin"]["status"] == "pass"
    assert rows["Current Ratio"]["status"] == "pass"
    assert rows["Debt Ratio"]["status"] == "fail"
    assert rows["Debt Ratio"]["gt_source"] == "Stock Analysis / WSJ"
