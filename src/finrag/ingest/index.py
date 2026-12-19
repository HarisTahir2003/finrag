"""Building the vector index.

Two things changed from the original loop.

It called ``Chroma.from_documents(...)`` once per file, inside the loop, which
constructs a fresh client each time and appends unconditionally -- so running
the ingest twice produced two copies of every chunk with no way to tell them
apart. The store is now opened once and chunks are upserted.

Every chunk gets a deterministic ID derived from its ticker, fiscal year,
position and content. Re-running over unchanged filings therefore rewrites the
same rows instead of duplicating them, which makes ingestion resumable and
makes incremental updates possible.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from ..bootstrap import MANIFEST_NAME, read_manifest
from ..chunking import chunk_filing
from ..config import Settings, get_settings
from ..embeddings import get_embeddings
from .download import list_filings
from .metadata import FilingMetadata, filing_metadata
from .parse import PARSER_VERSION, extract_primary_document

log = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 128


def chunk_id(meta: FilingMetadata, position: int, content: str) -> str:
    """Stable identity for a chunk: same filing and same text produce the same ID."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return f"{meta.ticker}:{meta.fiscal_year}:{position:05d}:{digest}"


def _installed(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_manifest(settings: Settings, chunks: int = 0) -> dict:
    """What an index was built with: everything that changes a vector or a chunk.

    The unstructured version is recorded because it changes chunks as much as
    any setting: the same 50 filings chunked by 0.27.39 gave 18,689 chunks and
    an MRR of 0.743, against 12,376 and 0.824 for the shipped index.
    """
    backend = settings.embedding_backend.lower()
    return {
        "embedding_backend": backend,
        "embedding_model": (
            settings.google_embedding_model
            if backend == "google"
            else settings.local_embedding_model
        ),
        "chunk_strategy": settings.chunk_strategy,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "parser_version": PARSER_VERSION,
        "unstructured": _installed("unstructured")
        if settings.chunk_strategy == "semantic"
        else None,
        "chunks": chunks,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


_EMBEDDING_KEYS = ("embedding_backend", "embedding_model")
_CHUNKING_KEYS = ("chunk_strategy", "chunk_size", "chunk_overlap", "parser_version")
_WARNED: set[Path] = set()


def manifest_drift(settings: Settings) -> dict[str, tuple]:
    """Chunking the index was built with that the settings do not describe.

    ``{key: (index, settings)}``; empty when they agree or there is no
    manifest. CI's shipped-index gate fails on any of it.
    """
    manifest = read_manifest(settings.index_dir)
    if manifest is None:
        return {}
    expected = build_manifest(settings)
    return {
        k: (manifest.get(k), expected[k]) for k in _CHUNKING_KEYS if manifest.get(k) != expected[k]
    }


def check_manifest(settings: Settings) -> None:
    """Refuse an index embedded by another model; warn about one chunked differently.

    The directory is named for the embedding backend only, so switching
    FINRAG_LOCAL_EMBED_MODEL used to open the old vectors with the new model:
    a dimension error, or -- worse, at equal dimensions -- confident nonsense.
    That is fatal. Chunking that differs from the settings is not wrong, only
    mislabelled -- an eval would record the settings, not the index -- so it
    warns once.
    """
    manifest = read_manifest(settings.index_dir)
    if manifest is None:
        return
    expected = build_manifest(settings)
    differs = [k for k in _EMBEDDING_KEYS if manifest.get(k) != expected[k]]
    if differs:
        raise RuntimeError(
            f"the index at {settings.index_dir} was embedded with "
            f"{manifest.get('embedding_model')!r} but the settings ask for "
            f"{expected['embedding_model']!r}; searching it would compare vectors from two "
            "different models. Re-index, or point FINRAG_DATA_ROOT at a matching index."
        )
    drift = manifest_drift(settings)
    if drift and settings.index_dir not in _WARNED:
        _WARNED.add(settings.index_dir)
        log.warning(
            "the index at %s was built with different chunking than the settings describe "
            "(index, settings): %s -- results describe the index, not the settings",
            settings.index_dir,
            drift,
        )


def open_store(settings: Settings | None = None, create: bool = False):
    """Open the persistent Chroma collection; only ``create=True`` may make one.

    Reading must never create. Chroma writes chroma.sqlite3 the moment it is
    opened, and bootstrap.ensure_index skips unpacking into a non-empty
    directory -- so a `finrag status` run before first boot used to leave an
    empty index that the shipped archive was then never unpacked over.
    """
    from langchain_chroma import Chroma

    settings = settings or get_settings()
    if create:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
    elif not settings.index_dir.is_dir():
        raise FileNotFoundError(
            f"no index at {settings.index_dir} -- run `finrag download` and `finrag index`"
        )
    check_manifest(settings)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(settings),
        persist_directory=str(settings.index_dir),
    )


def documents_for_filing(path: str | Path, settings: Settings | None = None) -> list[Document]:
    """Parse and chunk one filing into documents carrying correct metadata.

    Returns an empty list when the primary document cannot be found. Raises if
    the fiscal year cannot be determined -- see ingest.metadata for why guessing
    is worse than failing.
    """
    settings = settings or get_settings()
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="ignore")

    meta = filing_metadata(path, text=raw)

    html = extract_primary_document(raw, form_type="10-K")
    if html is None:
        log.warning("%s: no 10-K primary document found; skipping", path)
        return []

    chunks = chunk_filing(
        html=html,
        strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    base = meta.as_chroma_metadata()
    return [
        Document(page_content=c, metadata={**base, "chunk_index": i, "id": chunk_id(meta, i, c)})
        for i, c in enumerate(chunks)
    ]


def _prune_filing(store, ticker: str, fiscal_year: int, keep: set[str]) -> int:
    """Delete a filing's chunks that are not in ``keep``. Returns how many.

    Runs after the new chunks are written, never before. Chunk ids hash the
    chunk's text, so re-indexing after a chunk_size or chunk_strategy change
    produces a disjoint id set: upserting alone would leave the old chunking
    behind beside the new. Deleting first, as this used to, meant an embedding
    error halfway through a filing -- a quota, a timeout -- removed the filing
    from the index entirely.
    """
    where = {"$and": [{"ticker": ticker}, {"year": int(fiscal_year)}]}
    existing = store._collection.get(where=where, include=[]).get("ids") or []
    stale = [i for i in existing if i not in keep]
    if stale:
        store._collection.delete(ids=stale)
        log.debug("%s FY%s: removed %d stale chunks", ticker, fiscal_year, len(stale))
    return len(stale)


def _select_filings(paths: list[Path], failed: list[str]) -> list[Path]:
    """One path per (ticker, fiscal year): the latest filed. Undatable paths fail.

    Two filings that resolve to the same company-year -- a re-filed 10-K, or a
    copy in a second directory -- used to index one after the other, the
    second silently replacing the first. A path outside the
    sec-edgar-filings/<TICKER>/ layout was indexed under the ticker UNKNOWN,
    where nothing could ever ask for it.
    """
    chosen: dict[tuple[str, int], tuple[FilingMetadata, Path]] = {}
    for path in paths:
        try:
            meta = filing_metadata(path)
        except ValueError as exc:
            log.error("skipping %s: %s", path, exc)
            failed.append(str(path))
            continue
        if meta.ticker == "UNKNOWN":
            log.error("skipping %s: not under sec-edgar-filings/<TICKER>/, so no ticker", path)
            failed.append(str(path))
            continue
        key = (meta.ticker, meta.fiscal_year)
        if key in chosen:
            rival_meta, rival = chosen[key]
            if (meta.filed_as_of_date or date.min, str(path)) < (
                rival_meta.filed_as_of_date or date.min,
                str(rival),
            ):
                meta, path, rival = rival_meta, rival, path
            log.warning(
                "%s and %s are both %s FY%s; indexing the later filing, %s",
                rival,
                path,
                *key,
                path,
            )
        chosen[key] = (meta, path)
    return [path for _, path in chosen.values()]


def index_filings(
    paths: list[Path] | None = None, settings: Settings | None = None
) -> dict[str, int]:
    """Index every filing, upserting so repeated runs converge instead of growing.

    One filing's failure is logged and counted, and the rest still index: the
    result's ``failed`` says how many need a re-run.
    """
    settings = settings or get_settings()
    paths = paths if paths is not None else list_filings(settings=settings)
    if not paths:
        log.warning(
            "no filings found under %s -- run the download step first", settings.filings_dir
        )
        return {"filings": 0, "chunks": 0, "failed": 0}

    store = open_store(settings, create=True)
    failed: list[str] = []
    total_chunks = 0
    indexed = 0

    for path in _select_filings(list(paths), failed):
        try:
            docs = documents_for_filing(path, settings)
            if not docs:
                # Loud, because this is how a whole corpus quietly becomes an
                # empty index: every filing parses, every filing yields nothing,
                # and the run still reports success.
                log.warning("%s: parsed but produced no chunks; skipping", path)
                failed.append(str(path))
                continue

            ids = [d.metadata["id"] for d in docs]
            for start in range(0, len(docs), EMBED_BATCH_SIZE):
                store.add_documents(
                    docs[start : start + EMBED_BATCH_SIZE],
                    ids=ids[start : start + EMBED_BATCH_SIZE],
                )
            first = docs[0].metadata
            _prune_filing(store, first["ticker"], first["year"], keep=set(ids))
        except Exception as exc:  # noqa: BLE001 - one filing must not cost the rest
            log.error("could not index %s: %s: %s", path, type(exc).__name__, exc)
            failed.append(str(path))
            continue

        log.info("%s FY%s: %d chunks", first["ticker"], first["year"], len(docs))
        total_chunks += len(docs)
        indexed += 1

    if not indexed:
        log.error(
            "%d filing(s) on disk but none could be indexed -- the index is empty. "
            "Try FINRAG_CHUNK_STRATEGY=recursive to rule out the chunker.",
            len(paths),
        )
    if failed:
        log.error(
            "%d filing(s) failed; re-run `finrag index` for them:\n  %s",
            len(failed),
            "\n  ".join(failed),
        )

    manifest = build_manifest(settings, chunks=store._collection.count())
    (settings.index_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return {"filings": indexed, "chunks": total_chunks, "failed": len(failed)}


def collection_size(settings: Settings | None = None, store=None) -> int:
    """How many chunks are currently in the index."""
    store = open_store(settings or get_settings()) if store is None else store
    return store._collection.count()


def index_status(settings: Settings | None = None) -> tuple[bool, int, str]:
    """Whether this index can answer anything: (ready, chunk count, reason).

    One helper rather than three call sites each deciding for itself what
    "no index" means. An absent directory, a present-but-empty collection and
    an unreadable one are three different problems with the same consequence,
    and both the API's readiness probe and the UI's disabled input need to
    agree about them.
    """
    settings = settings or get_settings()

    if not settings.index_dir.exists():
        return False, 0, "no index found"
    try:
        size = collection_size(settings)
    except Exception as exc:  # noqa: BLE001 - an unreadable index is not-ready, not a crash
        return False, 0, f"index unreadable: {exc}"
    if size == 0:
        return False, 0, "index is empty"
    return True, size, "ready"


def corpus_coverage(settings: Settings | None = None, store=None) -> dict[str, list[int]]:
    """Which fiscal years are indexed for which ticker.

    "Ask about any company and fiscal year in the index" is not usable advice
    unless something says what is in it. Reads every chunk's metadata, so it is
    a few seconds on a full corpus -- cache it rather than calling it per
    render.
    """
    settings = settings or get_settings()
    try:
        store = open_store(settings) if store is None else store
        metadatas = store.get(include=["metadatas"])["metadatas"]
    except Exception:  # noqa: BLE001 - an unreadable index has no coverage, not an error
        return {}

    coverage: dict[str, set[int]] = {}
    for meta in metadatas or []:
        ticker = str(meta.get("ticker", "")).upper()
        if not ticker:
            continue
        try:
            coverage.setdefault(ticker, set()).add(int(meta.get("year", 0)))
        except (TypeError, ValueError):
            continue
    return {ticker: sorted(years) for ticker, years in sorted(coverage.items())}
