"""Parsing an agent's retrieval output back into something a reader can check."""

from __future__ import annotations

from finrag.presentation import calculator_expression, describe_action, parse_passages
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


CONTEXT = (
    "--- AAPL FY2024 ---\n\n"
    "[chunk 1]\nTotal current assets 152,987 143,566\n\n"
    "[chunk 2]\nTotal current liabilities 176,392 145,308\n"
)


def test_parse_passages_recovers_the_filing_and_its_chunks():
    label, passages = parse_passages(CONTEXT)

    assert label == "AAPL FY2024"
    assert len(passages) == 2
    assert "152,987" in passages[0]


def test_parse_passages_survives_an_unrecognised_observation():
    """An unparsed observation is still worth showing."""
    assert parse_passages("no filing header here") == ("filing", ["no filing header here"])


def test_parse_passages_handles_an_empty_observation():
    assert parse_passages("") == ("filing", [])


def test_calculator_expression_strips_the_envelope():
    """Rendering the dict puts `{'expression': ...}` in front of the reader."""
    assert calculator_expression({"expression": "152987/176392"}) == "152987/176392"
    assert calculator_expression("1+1") == "1+1"


def test_describe_action_names_the_call_in_words():
    search = describe_action(
        "search_10k_reports", {"ticker": "AAPL", "fiscal_year": 2024, "query": "net sales"}
    )
    assert "AAPL FY2024" in search and "net sales" in search
    assert "152987/176392" in describe_action("calculator", {"expression": "152987/176392"})
    assert "mystery" in describe_action("mystery", {})
