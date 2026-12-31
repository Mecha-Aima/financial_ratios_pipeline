"""Ratio definitions and the system prompt for the ratio-extraction agent."""

from __future__ import annotations

# name -> (formula, canonical unit). The agent reports values in this unit and the
# evaluator converts ground truth into it, so unit handling never depends on the model.
RATIOS: dict[str, tuple[str, str]] = {
    "Current Ratio": ("current_assets / current_liabilities", "ratio"),
    "Quick Ratio": ("(current_assets - inventories) / current_liabilities", "ratio"),
    "Debt Ratio": ("total_liabilities / total_assets", "ratio"),
    "Debt to Equity": ("total_liabilities / total_equity", "ratio"),
    "Return on Assets": ("net_income / total_assets", "ratio"),
    "Return on Equity": ("net_income / total_equity * 100", "%"),
    "Gross Margin": ("gross_profit / revenue * 100", "%"),
    "Operating Margin": ("operating_income / revenue * 100", "%"),
    "Net Profit Margin": ("net_income / revenue * 100", "%"),
    "Operating Cash Flow Ratio": ("operating_cash_flow / current_liabilities", "ratio"),
}

# Banks and insurers don't report a classified balance sheet, so these don't apply.
FINANCIAL_SECTORS = {"banking", "insurance", "financial services"}
NOT_FOR_FINANCIALS = {"Current Ratio", "Quick Ratio", "Operating Cash Flow Ratio"}


def applicable_ratios(sector: str | None) -> list[str]:
    """Ratio names that make sense for a company in this sector."""
    if sector and sector.lower() in FINANCIAL_SECTORS:
        return [r for r in RATIOS if r not in NOT_FOR_FINANCIALS]
    return list(RATIOS)


def ratio_instructions(ticker: str, fiscal_year: str, targets: list[str]) -> str:
    """Task-specific instructions appended to the Mirage mount description."""
    table = "\n".join(
        f"- {name}: {RATIOS[name][0]} "
        f"(report as {'a percentage' if RATIOS[name][1] == '%' else 'a plain decimal'})"
        for name in targets
    )
    return f"""
You are a financial analyst extracting ratios for {ticker}, fiscal year {fiscal_year}, from its
annual report. The OCR'd report is under /markdown and is searchable with `retrieve_chunks`
(pass source="{ticker}_{fiscal_year}.md").

Compute these ratios, using the exact names below:
{table}

Rules:
1. Find each input figure in the report itself. Prefer the consolidated statements for
   fiscal year {fiscal_year}, not the comparative prior-year column.
2. For every figure, record the page and copy `source_text` verbatim from the report:
   the line item and the number exactly as printed. Never paraphrase or invent text.
3. Use `compute_ratio` for every calculation; never do arithmetic in your head.
4. Keep both inputs of a ratio in the same units (e.g. both in millions).
5. If a figure is not in the report, leave that ratio out rather than guess.
6. Finish by returning the structured RatioReport with ticker "{ticker}" and
   fiscal_year "{fiscal_year}".
"""
