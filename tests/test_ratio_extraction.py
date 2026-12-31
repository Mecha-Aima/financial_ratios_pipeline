"""Phases 6-8: ratio extraction schema, tools, structured agent run and tracing (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from mirage import Mount, MountMode, Workspace
from mirage.resource.ram import RAMResource

import agent.runner as runner
from agent.prompts import applicable_ratios, ratio_instructions
from agent.schemas import RatioReport
from agent.tools import compute_ratio

REPORT = {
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
                },
                {
                    "entity_name": "Total current liabilities",
                    "page": "112",
                    "value": 5800.0,
                    "source_text": "Total current liabilities (5,800)",
                },
            ],
        }
    ],
}


class ToolCallingFake(GenericFakeChatModel):
    """Fake chat model that accepts tools and replays scripted messages."""

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        """Ignore the tools; replies are scripted."""
        return self


def test_compute_ratio_tool() -> None:
    out = compute_ratio.invoke(
        {"name": "Current Ratio", "formula": "a / b", "variables": {"a": 4200, "b": 5800}}
    )
    assert out == "Current Ratio = a / b = 0.724138"
    assert compute_ratio.invoke(
        {"name": "x", "formula": "a / b", "variables": {"a": 1, "b": 0}}
    ).startswith("ERROR:")
    assert compute_ratio.invoke(
        {"name": "x", "formula": "__import__('os')", "variables": {}}
    ).startswith("ERROR:")


def test_financial_sector_excludes_liquidity_ratios() -> None:
    assert "Current Ratio" in applicable_ratios("Retail")
    for name in ("Current Ratio", "Quick Ratio", "Operating Cash Flow Ratio"):
        assert name not in applicable_ratios("Insurance")
    prompt = ratio_instructions("PRU", "2025", applicable_ratios("insurance"))
    assert "Current Ratio" not in prompt and 'source="PRU_2025.md"' in prompt


def test_target_ratios_follow_ground_truth(tmp_path: Path) -> None:
    (tmp_path / "PRU.json").write_text(
        json.dumps(
            {
                "sector": "Insurance",
                "ratios": {"Current Ratio": {}, "Return on Assets": {}, "Made Up Ratio": {}},
            }
        )
    )
    assert runner.target_ratios("PRU", tmp_path) == ["Return on Assets"]
    assert runner.target_ratios("MISSING", tmp_path) == applicable_ratios(None)


def test_extract_ratios_returns_report_and_run_id() -> None:
    agent = RunnableLambda(lambda _: {"structured_response": RatioReport(**REPORT)})
    result = runner.extract_ratios("SBRY", "2025", agent=agent)
    assert result.report.ratios[0].value == 0.72
    assert result.run_id is not None


def test_extract_ratios_requires_structured_output() -> None:
    agent = RunnableLambda(lambda _: {"messages": []})
    with pytest.raises(RuntimeError, match="without a RatioReport"):
        runner.extract_ratios("SBRY", "2025", agent=agent)


def test_deep_agent_graph_produces_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real deep agent with a scripted model: one tool call, then the structured report."""
    fake = ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "compute_ratio",
                            "id": "c1",
                            "args": {
                                "name": "Current Ratio",
                                "formula": "a / b",
                                "variables": {"a": 4200, "b": 5800},
                            },
                        }
                    ],
                ),
                AIMessage(
                    content="", tool_calls=[{"name": "RatioReport", "id": "c2", "args": REPORT}]
                ),
            ]
        )
    )
    monkeypatch.setattr(runner, "ChatOpenAI", lambda **_: fake)
    workspace = Workspace({"/": Mount(RAMResource(), mode=MountMode.WRITE)})
    agent, _ = runner.build_agent(
        workspace=workspace,
        instructions=ratio_instructions("SBRY", "2025", ["Current Ratio"]),
        response_format=ToolStrategy(RatioReport),
    )
    result = runner.extract_ratios("SBRY", "2025", agent=agent)
    assert result.report.ticker == "SBRY"
    assert result.report.ratios[0].source[0].page == "112"


def test_target_ratios_from_aia_file() -> None:
    fixtures = Path(__file__).parent / "fixtures"
    assert runner.target_ratios("CPG", fixtures) == [
        "Current Ratio",
        "Debt Ratio",
        "Operating Margin",
        "Net Profit Margin",
    ]
