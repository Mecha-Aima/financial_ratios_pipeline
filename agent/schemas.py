"""Structured output for the ratio-extraction agent (development plan, section 5)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SourceEntity(BaseModel):
    """One financial-statement figure used in a ratio, with where it was read."""

    entity_name: str = Field(description="Line item, e.g. 'Total current assets'.")
    page: str = Field(description="Page number in the annual report the value came from.")
    value: float = Field(description="The figure as printed, in the report's own units.")
    source_text: str = Field(description="Exact text copied from the report around the figure.")


class RatioResult(BaseModel):
    """A computed ratio with its formula and the figures behind it."""

    ratio_name: str = Field(description="Exact ratio name from the instructions.")
    formula: str = Field(description="Formula used, e.g. 'current_assets / current_liabilities'.")
    value: float = Field(description="Result in the ratio's canonical unit from the instructions.")
    source: list[SourceEntity]


class RatioReport(BaseModel):
    """All ratios computed for one company and fiscal year."""

    ticker: str
    fiscal_year: str
    ratios: list[RatioResult]
