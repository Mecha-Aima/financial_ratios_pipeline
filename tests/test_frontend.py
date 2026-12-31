"""Phase 9: the Streamlit app renders ratio cards and the evaluation table from a run result."""

from __future__ import annotations

import sys
import types

from streamlit.testing.v1 import AppTest

RESULT = {
    "ticker": "SBRY",
    "fiscal_year": "2025",
    "sector": "Retail",
    "report": {
        "ticker": "SBRY",
        "fiscal_year": "2025",
        "ratios": [
            {
                "ratio_name": "Current Ratio",
                "formula": "current_assets / current_liabilities",
                "value": 0.72,
                "source": [
                    {
                        "entity_name": "Total current assets",
                        "page": "112",
                        "value": 4200.0,
                        "source_text": "Total current assets 4,200",
                    }
                ],
            },
            {
                "ratio_name": "Gross Margin",
                "formula": "gross_profit / revenue * 100",
                "value": 9.0,
                "source": [],
            },
        ],
    },
    "evaluation": [
        {
            "ratio_name": "Current Ratio",
            "expected": 0.7,
            "actual": 0.7,
            "unit": "ratio",
            "delta": 0.0,
            "status": "pass",
            "gt_source": "BS",
        },
        {
            "ratio_name": "Gross Margin",
            "expected": 7.1,
            "actual": 9.0,
            "unit": "%",
            "delta": 1.9,
            "status": "fail",
            "gt_source": "",
        },
    ],
    "ungrounded": ["Gross Margin: Revenue"],
    "run_id": "abc",
    "langsmith_project": "financial-ratios-pipeline",
    "latency_s": {"ingest": 0.1, "agent": 12.3},
}


def test_app_renders_run(monkeypatch) -> None:  # noqa: ANN001
    calls = []
    fake = types.ModuleType("pipeline")
    fake.run_company = lambda *args: calls.append(args) or RESULT
    monkeypatch.setitem(sys.modules, "pipeline", fake)

    at = AppTest.from_file("frontend/app.py", default_timeout=30).run()
    at.sidebar.text_input[0].input("sbry")
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert calls == [("SBRY", "2025", None)]
    assert at.metric[1].value == "1/2"
    assert "Gross Margin: Revenue" in at.warning[0].value
    assert len(at.dataframe) == 1
