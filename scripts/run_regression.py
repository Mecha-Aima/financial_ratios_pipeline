"""
Phase 10 regression: run the full pipeline over several companies and write an
accuracy report per ratio and per company, plus grounding rate and latency.

Usage (from the project root)::

    python -m scripts.run_regression SBRY:2025 PRU:2025 INTC:2025 --out reports/
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path


def summarize(results: list[dict]) -> dict:
    """Aggregate per-company run results into accuracy, grounding and latency figures."""
    by_ratio: dict[str, list[str]] = defaultdict(list)
    companies, latencies, cited, ungrounded = [], [], 0, 0
    for res in results:
        if "error" in res:
            companies.append({"ticker": res["ticker"], "error": res["error"]})
            continue
        graded = [r for r in res["evaluation"] if r["status"] != "no_ground_truth"]
        for r in graded:
            by_ratio[r["ratio_name"]].append(r["status"])
        cited += sum(len(r["source"]) for r in res["report"]["ratios"])
        ungrounded += len(res["ungrounded"])
        latencies.append(res["latency_s"]["agent"])
        companies.append(
            {
                "ticker": res["ticker"],
                "sector": res.get("sector"),
                "extracted": len(res["report"]["ratios"]),
                "graded": len(graded),
                "passed": sum(r["status"] == "pass" for r in graded),
                "agent_s": res["latency_s"]["agent"],
                "run_id": res.get("run_id"),
            }
        )
    all_status = [s for v in by_ratio.values() for s in v]
    return {
        "ratios": {
            k: {"graded": len(v), "passed": v.count("pass")} for k, v in sorted(by_ratio.items())
        },
        "companies": companies,
        "accuracy": all_status.count("pass") / len(all_status) if all_status else None,
        "grounding_rate": 1 - ungrounded / cited if cited else None,
        "agent_latency_s": {"mean": statistics.mean(latencies), "max": max(latencies)}
        if latencies
        else None,
    }


def render_markdown(summary: dict) -> str:
    """Format a summary as a short Markdown report."""
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
    lines = [
        "# Regression report",
        "",
        f"Overall accuracy: {pct(summary['accuracy'])} · "
        f"grounding rate: {pct(summary['grounding_rate'])}",
    ]
    if summary["agent_latency_s"]:
        lat = summary["agent_latency_s"]
        lines.append(f"Agent latency: mean {lat['mean']:.1f} s, max {lat['max']:.1f} s")
    lines += ["", "| Ratio | Passed / graded |", "|---|---|"]
    lines += [f"| {k} | {v['passed']}/{v['graded']} |" for k, v in summary["ratios"].items()]
    lines += [
        "",
        "| Company | Sector | Passed / graded | Extracted | Agent s |",
        "|---|---|---|---|---|",
    ]
    for c in summary["companies"]:
        if "error" in c:
            lines.append(f"| {c['ticker']} | | error: {c['error'][:80]} | | |")
        else:
            lines.append(
                f"| {c['ticker']} | {c['sector'] or ''} | {c['passed']}/{c['graded']} "
                f"| {c['extracted']} | {c['agent_s']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the listed TICKER:YEAR pairs and write JSON and Markdown reports."""
    parser = argparse.ArgumentParser()
    parser.add_argument("companies", nargs="+", help="TICKER:YEAR, e.g. SBRY:2025")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument(
        "--pdf-dir", type=Path, help="OCR and ingest <pdf-dir>/<TICKER>_<YEAR>.pdf first"
    )
    args = parser.parse_args()

    from pipeline import run_company

    results = []
    for pair in args.companies:
        ticker, year = pair.split(":")
        pdf = args.pdf_dir / f"{ticker}_{year}.pdf" if args.pdf_dir else None
        try:
            results.append(run_company(ticker, year, pdf))
        except Exception as exc:  # one bad report shouldn't stop the run
            results.append({"ticker": ticker, "fiscal_year": year, "error": str(exc)})

    summary = summarize(results)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"regression_{stamp}.json").write_text(
        json.dumps({"summary": summary, "runs": results}, indent=2)
    )
    (args.out / f"regression_{stamp}.md").write_text(render_markdown(summary))
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
