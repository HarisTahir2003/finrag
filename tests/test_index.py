"""Chunk identity and document construction.

These cover the idempotency fix. The original loop called
Chroma.from_documents() once per file with no IDs, so a second ingest run
appended a duplicate copy of every chunk.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from finrag.bootstrap import MANIFEST_NAME
from finrag.ingest.index import chunk_id, documents_for_filing
from finrag.ingest.metadata import FilingMetadata

META = FilingMetadata(ticker="AMZN", fiscal_year=2022, period_of_report=date(2022, 12, 31))


def test_chunk_id_is_stable_for_identical_content():
    assert chunk_id(META, 0, "revenue was 514,005") == chunk_id(META, 0, "revenue was 514,005")


def test_chunk_id_changes_with_content():
    assert chunk_id(META, 0, "alpha") != chunk_id(META, 0, "beta")


def test_chunk_id_changes_with_position():
    assert chunk_id(META, 0, "same") != chunk_id(META, 1, "same")


def test_chunk_id_separates_companies_and_years():
    other_company = FilingMetadata(ticker="AAPL", fiscal_year=2022)
    other_year = FilingMetadata(ticker="AMZN", fiscal_year=2023)
    assert chunk_id(META, 0, "x") != chunk_id(other_company, 0, "x")
    assert chunk_id(META, 0, "x") != chunk_id(other_year, 0, "x")


def test_chunk_id_is_readable():
    """IDs are inspected by hand when debugging retrieval, so keep them legible."""
    assert chunk_id(META, 7, "content").startswith("AMZN:2022:00007:")


def test_documents_carry_corrected_metadata(amzn_fy2022, recursive_settings):
    docs = documents_for_filing(amzn_fy2022, recursive_settings)
    assert docs, "fixture should produce at least one chunk"
    for doc in docs:
        assert doc.metadata["ticker"] == "AMZN"
        assert doc.metadata["year"] == 2022, "must be the fiscal year, not the 2023 filing year"
        assert doc.metadata["id"].startswith("AMZN:2022:")


def test_documents_are_deterministic_across_runs(amzn_fy2022, recursive_settings):
    """Re-ingesting unchanged filings must upsert the same rows, not new ones."""
    first = documents_for_filing(amzn_fy2022, recursive_settings)
    second = documents_for_filing(amzn_fy2022, recursive_settings)
    assert [d.metadata["id"] for d in first] == [d.metadata["id"] for d in second]


def test_exhibit_text_is_not_indexed(amzn_fy2022, recursive_settings):
    docs = documents_for_filing(amzn_fy2022, recursive_settings)
    assert not any("SUBSIDIARIES OF THE REGISTRANT" in d.page_content for d in docs)


FIXTURES = Path(__file__).parent / "fixtures" / "sec-edgar-filings"


@pytest.fixture
def fake_embedded(monkeypatch, recursive_settings):
    """Index the fixtures with deterministic fake vectors: no model download."""
    pytest.importorskip("langchain_chroma")
    from langchain_core.embeddings import DeterministicFakeEmbedding

    fake = DeterministicFakeEmbedding(size=16)
    monkeypatch.setattr("finrag.ingest.index.get_embeddings", lambda settings=None: fake)
    return replace(recursive_settings, chunk_size=400, chunk_overlap=60)


def _ids(settings, ticker, year):
    from finrag.ingest.index import open_store

    where = {"$and": [{"ticker": ticker}, {"year": year}]}
    return set(open_store(settings)._collection.get(where=where, include=[])["ids"])


def test_a_failure_mid_reindex_keeps_the_filing_and_the_rest(fake_embedded, monkeypatch):
    """Delete-then-add lost the filing on an embedding error, and the run with it."""
    from finrag.ingest.index import index_filings

    paths = sorted(FIXTURES.glob("**/full-submission.txt"))
    assert index_filings(paths=paths, settings=fake_embedded)["failed"] == 0
    amzn_before = _ids(fake_embedded, "AMZN", 2022)
    assert amzn_before

    # Re-chunk everything, with AMZN's embedding call failing halfway.
    coarser = replace(fake_embedded, chunk_size=800, chunk_overlap=80)
    from langchain_chroma import Chroma

    real_add = Chroma.add_documents

    def flaky_add(self, docs, **kw):
        if docs and docs[0].metadata["ticker"] == "AMZN":
            raise RuntimeError("429 quota exceeded")
        return real_add(self, docs, **kw)

    monkeypatch.setattr("langchain_chroma.Chroma.add_documents", flaky_add)
    result = index_filings(paths=paths, settings=coarser)

    assert result["failed"] == 1 and result["filings"] == 2
    assert _ids(coarser, "AMZN", 2022) == amzn_before, "the old chunks must survive"
    assert _ids(coarser, "AAPL", 2023), "the other filings still index"


def test_the_index_records_what_built_it(fake_embedded):
    from finrag.ingest.index import index_filings

    index_filings(
        paths=sorted(FIXTURES.glob("AAPL/**/full-submission.txt")), settings=fake_embedded
    )
    manifest = json.loads((fake_embedded.index_dir / MANIFEST_NAME).read_text())

    assert manifest["embedding_model"] == fake_embedded.local_embedding_model
    assert (manifest["chunk_strategy"], manifest["chunk_size"]) == ("recursive", 400)
    assert manifest["chunks"] == len(_ids(fake_embedded, "AAPL", 2023))


def test_an_index_from_another_embedding_model_is_refused(fake_embedded, caplog):
    from finrag.ingest import index

    index.index_filings(
        paths=sorted(FIXTURES.glob("AAPL/**/full-submission.txt")), settings=fake_embedded
    )

    other_model = replace(fake_embedded, local_embedding_model="BAAI/bge-small-en-v1.5")
    with pytest.raises(RuntimeError, match="different models"):
        index.open_store(other_model)

    # Different chunking is not wrong, only mislabelled: it opens, and says so.
    index.open_store(replace(fake_embedded, chunk_size=3000))
    assert "different chunking" in caplog.text


def test_duplicate_and_unknown_filings_are_resolved_not_lost(fake_embedded, tmp_path, caplog):
    """A second copy of a company-year silently replaced the first; a path
    outside sec-edgar-filings/<TICKER>/ was filed under UNKNOWN."""
    from finrag.ingest.index import index_filings

    original = next(FIXTURES.glob("AAPL/**/full-submission.txt"))
    refiled = (
        tmp_path / "copy" / "sec-edgar-filings" / "AAPL" / "10-K" / "x" / "full-submission.txt"
    )
    refiled.parent.mkdir(parents=True)
    text = original.read_text()
    filed = next(line for line in text.splitlines() if "FILED AS OF DATE" in line)
    refiled.write_text(text.replace(filed, "FILED AS OF DATE:\t\t20991231"))
    stray = tmp_path / "loose" / "full-submission.txt"
    stray.parent.mkdir()
    shutil.copy(original, stray)

    result = index_filings(paths=[refiled, original, stray], settings=fake_embedded)

    assert result == {"filings": 1, "chunks": result["chunks"], "failed": 1}
    assert "indexing the later filing" in caplog.text and str(refiled) in caplog.text
    assert not _ids(fake_embedded, "UNKNOWN", 2023)
