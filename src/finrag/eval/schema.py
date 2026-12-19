"""Evaluation cases, loaded from YAML rather than hardcoded in a notebook cell.

The original suite lived inside a code cell, which made it invisible to version
control diffs and impossible to run without executing the notebook.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).parent / "datasets"

# Two retrieval sets, because one file cannot serve both corpora. The
# fixture set probes three small synthetic documents so the CI gate runs on a
# fresh clone; the corpus set probes the 50 real filings and names figures
# that exist only there. Scoring the corpus set against the fixtures would
# fail every Microsoft probe for want of a Microsoft filing.
FIXTURE_RETRIEVAL_DATASET = DATASETS_DIR / "retrieval.yaml"
CORPUS_RETRIEVAL_DATASET = DATASETS_DIR / "retrieval-corpus.yaml"


@dataclass(frozen=True)
class RetrievalCase:
    """One retrieval probe: a query, the filing it should hit, and proof it did."""

    id: str
    query: str
    ticker: str
    fiscal_year: int
    # Retrieval succeeded if any retrieved chunk contains one of these. Plain
    # substrings keep the check deterministic and LLM-free.
    expect_any: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class AgentCase:
    """One end-to-end question, with the tools it ought to use."""

    id: str
    question: str
    ticker: str
    fiscal_year: int
    expected_tools: list[str] = field(default_factory=list)
    reference_answer: str = ""
    category: str = ""
    note: str = ""
    # Figures the answer computes rather than quotes -- an average, a sum, a
    # ratio. The dataset validator checks that a reference's figures can be
    # found in the filing, which is how it catches a case asserting something
    # the corpus never said; a derived figure legitimately cannot be found, and
    # listing it here is the difference between "this case is wrong" and "this
    # case does arithmetic".
    derived_figures: list[str] = field(default_factory=list)
    # The number a correct answer must contain, for cases that have one:
    # {value: number or list of accepted numbers, unit: percent | ratio |
    # usd_millions, tolerance: absolute, in that unit}. A list is for figures
    # with two accepted conventions (ROA on year-end or average assets).
    # Narrative cases leave it unset and are not scored for accuracy.
    expected: dict[str, Any] | None = None


# Requires a thousands separator, which is what distinguishes a reported figure
# from a year or a bare ratio. Without it "2023" counts as a figure, and
# anything selecting chunks by figure match pulls in most of the filing.
_FIGURE = re.compile(r"\d{1,3}(?:,\d{3})+")


def reference_figures(text: str) -> set[str]:
    """The reported figures a reference answer quotes.

    Shared by the oracle-context selector and the dataset validator, which need
    to agree: one uses these to find the chunks containing an answer, the other
    to check such chunks exist at all.
    """
    return set(_FIGURE.findall(text or ""))


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_retrieval_cases(path: str | Path | None = None) -> list[RetrievalCase]:
    data = _load_yaml(Path(path) if path else DATASETS_DIR / "retrieval.yaml")
    return [RetrievalCase(**case) for case in data["cases"]]


def load_agent_cases(path: str | Path | None = None) -> list[AgentCase]:
    data = _load_yaml(Path(path) if path else DATASETS_DIR / "agent.yaml")
    return [AgentCase(**case) for case in data["cases"]]
