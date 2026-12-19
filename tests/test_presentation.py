"""Parsing an agent's retrieval output back into something a reader can check."""

from __future__ import annotations

from finrag.presentation import parse_passages
from finrag.retrieval import Retrieved


def test_a_ticker_with_a_hyphen_keeps_its_label():
    """`[A-Z.]+` dropped the label for class shares such as BRK-B."""
    label, passages = parse_passages("--- BRK-B FY2023 ---\n\n[chunk 1]\nNet earnings 96,223\n")
    assert label == "BRK-B FY2023"
    assert passages == ["Net earnings 96,223"]


def test_a_failed_search_is_not_reported_as_a_missing_filing():
    """Reporting a broken store as "no filing found" sent the agent the wrong way."""
    failed = Retrieved([], "AAPL", 2023, error="database is locked").as_context()
    missing = Retrieved([], "AAPL", 2023).as_context()

    assert "system error" in failed and "No indexed filing" not in failed
    assert "No indexed filing found" in missing


def test_a_float_year_is_shown_as_a_year():
    """Gemini passes fiscal_year as 2023.0, which read as "FY2023.0" in the step log."""
    from finrag.presentation import describe_action

    text = describe_action(
        "search_10k_reports", {"ticker": "TSLA", "fiscal_year": 2023.0, "query": "r"}
    )
    assert "FY2023 " in text
