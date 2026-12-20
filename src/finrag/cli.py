"""Command line entry point.

finrag download --tickers AAPL,MSFT --years 5
finrag index
finrag ask "What was Apple's current ratio in 2023?"
finrag status
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import find_dotenv, load_dotenv

from .config import DEFAULT_TICKERS, get_settings


def _configure_logging(verbose: bool) -> None:
    """See finrag.logconfig -- one setup for every entry point."""
    from .logconfig import configure_logging

    configure_logging(verbose=verbose)


def main(argv: list[str] | None = None) -> int:
    # Every setting is read from the environment, and .env is where the README
    # and .env.example both tell you to put it -- but only the old Streamlit app
    # loaded it, so the CLI ignored the file entirely. That failed loudest on
    # SEC_CONTACT_EMAIL, which raises, and quietest everywhere else: an unread
    # GROQ_API_KEY looks like no key at all, and an unread FINRAG_RETRIEVAL_K
    # silently restores k=20, which is exactly the free-tier profile a user was
    # trying to avoid. Loading here rather than in config.py keeps the tests
    # hermetic: they exercise the library, not this entry point.
    # usecwd=True searches upward from the working directory. The default
    # searches upward from this file instead, which happens to find the repo
    # .env under an editable install and finds nothing at all once finrag is
    # installed normally into site-packages. The plain call stays as a fallback;
    # load_dotenv does not override variables already in the environment, so a
    # real exported value still beats both, and the nearer file wins.
    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv()

    # gRPC logs one INFO line per file descriptor when it notices it has been
    # forked, and the embedding model forks on every run -- fifty lines of "FD
    # from fork parent still in poll list" ahead of any actual output. Warnings
    # and errors still come through; setdefault leaves an explicit override alone.
    os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser("download", help="fetch 10-K filings from SEC EDGAR")
    p_download.add_argument(
        "--tickers",
        default=",".join(DEFAULT_TICKERS),
        help="comma-separated ticker symbols, e.g. AAPL,AMZN (default: %(default)s)",
    )
    p_download.add_argument(
        "--years",
        type=int,
        default=5,
        help="how many of the most recent fiscal years to fetch per ticker (default: %(default)s)",
    )

    sub.add_parser("index", help="parse and index downloaded filings (idempotent)")

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1", help="(default: %(default)s)")
    p_serve.add_argument("--port", type=int, default=8000, help="(default: %(default)s)")
    p_serve.add_argument(
        "--reload", action="store_true", help="restart on code changes (development only)"
    )
    sub.add_parser("status", help="show configuration and index size")
    sub.add_parser(
        "warmup",
        help="download the embedding and reranker models so first use is not a download",
    )

    p_ask = sub.add_parser("ask", help="ask the agent a question")
    p_ask.add_argument("question")

    p_eval = sub.add_parser("eval", help="run an evaluation suite")
    p_eval.add_argument("suite", choices=["datasets", "retrieval", "ragas", "agent"])
    p_eval.add_argument(
        "--fixtures",
        action="store_true",
        help="build a throwaway index from the committed test fixtures (no downloads, no API key)",
    )
    p_eval.add_argument(
        "--gate", action="store_true", help="exit non-zero if thresholds are breached"
    )
    p_eval.add_argument("--limit", type=int, help="evaluate only the first N cases")
    p_eval.add_argument(
        "--gold-context",
        action="store_true",
        help="ragas only: score against gold context instead of the retriever, reproducing the original measurement",
    )
    p_eval.add_argument(
        "--dataset",
        default=None,
        help="named case set from eval/datasets (e.g. 'smoke' for the 3-case CI suite)",
    )
    p_eval.add_argument(
        "--resume",
        action="store_true",
        help="skip cases already completed in results/<suite>-cases.jsonl -- lets a run "
        "that died on a free tier's daily quota finish later without repeating calls",
    )

    p_cmp = sub.add_parser("compare", help="run one suite across several backends and rank them")
    p_cmp.add_argument(
        "--backends",
        required=True,
        help="comma-separated, e.g. groq,cerebras,vertex,github",
    )
    p_cmp.add_argument("--suite", choices=["agent", "ragas"], default="agent")
    p_cmp.add_argument("--fixtures", action="store_true", help="use the committed test fixtures")
    p_cmp.add_argument("--dataset", default=None, help="named case set, e.g. 'smoke'")
    p_cmp.add_argument("--limit", type=int, help="first N cases only")
    p_cmp.add_argument("--resume", action="store_true", help="keep per-backend checkpoints")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    settings = get_settings()

    if args.command == "download":
        from .ingest.download import download_filings

        counts = download_filings(
            tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip()),
            years=args.years,
            settings=settings,
        )
        print(f"\n{sum(counts.values())} filings on disk across {len(counts)} tickers")
        empty = [t for t, n in counts.items() if n == 0]
        if empty or not counts:
            print(f"no filings for: {', '.join(empty) or 'any ticker'} -- see the log above")
            return 1
        return 0

    if args.command == "index":
        from .ingest.index import index_filings

        result = index_filings(settings=settings)
        print(f"\nindexed {result['filings']} filings -> {result['chunks']} chunks")
        if not result["filings"]:
            print("nothing was indexed -- run `finrag download` first")
            return 1
        if result["failed"]:
            print(f"{result['failed']} filing(s) failed -- see the log above")
            return 1
        return 0

    if args.command == "status":
        from .ingest.download import list_filings

        # The LLM settings are here because their defaults are expensive: an
        # unread .env silently means backend=anthropic at k=20, which is a
        # paid call carrying a context no free tier accepts. `status` is
        # where you find that out before a run, not after.
        print(f"data root          {settings.data_root}")
        print(f"embedding backend  {settings.embedding_backend}")
        print(f"chunk strategy     {settings.chunk_strategy}")
        print(f"llm backend        {settings.llm_backend}")
        print(f"retrieval k        {settings.retrieval_k}")
        print(f"sec contact        {settings.sec_contact_email or 'NOT SET'}")
        print(f"index              {settings.index_dir}")
        print(f"filings on disk    {len(list_filings(settings=settings))}")
        try:
            from .ingest.index import collection_size

            print(f"chunks indexed     {collection_size(settings)}")
        except Exception as exc:  # noqa: BLE001 - status must never fail hard
            print(f"chunks indexed     unavailable ({exc})")
        return 0

    if args.command == "warmup":
        # Both models are fetched from HuggingFace the first time anything asks
        # for them, which makes a container's first request slow and, worse,
        # dependent on HuggingFace being reachable at that moment. Running this
        # during a build resolves both.
        from .embeddings import get_embeddings

        print(f"embedding model  {settings.local_embedding_model}")
        embeddings = get_embeddings(settings)
        embeddings.embed_query("warm")
        print("                 ready")

        if settings.rerank:
            from .rerank import get_reranker

            print(f"reranker         {settings.rerank_model}")
            model = get_reranker(settings)
            if model is None:
                print("                 unavailable -- reranking will degrade to retrieval order")
            else:
                model.predict([("warm", "up")])
                print("                 ready")
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print(
                "The HTTP API needs uvicorn: pip install -e '.[api]'",
                file=sys.stderr,
            )
            return 1

        # Passing the import string rather than the app object: --reload needs
        # to re-import the module in a fresh process, and an already-constructed
        # object cannot be reloaded.
        uvicorn.run("finrag.api:app", host=args.host, port=args.port, reload=args.reload)
        return 0

    from .spend import SpendCapReached

    try:
        if args.command == "eval":
            return _run_eval(args, settings)

        if args.command == "compare":
            return _run_compare(args, settings)

        if args.command == "ask":
            from .agent import answer_text, build_agent

            _ensure_shipped_index(settings)
            agent = build_agent(settings=settings, verbose=args.verbose)
            result = agent.invoke({"input": args.question})
            print(f"\n{answer_text(result['output'])}")
            return 0
    except SpendCapReached as exc:
        print(f"\nstopped: {exc}. Raise FINRAG_EVAL_CAP_USD only if the credits allow it.")
        return 1

    return 1


def _fixture_index(settings):
    """Index the committed fixtures into a temporary store.

    Lets the retrieval suite run on a fresh clone with no EDGAR download and no
    API key, which is what makes it usable as a CI gate.
    """
    import atexit
    import shutil
    import tempfile
    from dataclasses import replace
    from pathlib import Path

    from .ingest.index import index_filings, open_store

    fixtures = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "sec-edgar-filings"
    paths = sorted(fixtures.glob("**/full-submission.txt"))
    if not paths:
        raise SystemExit(
            f"--fixtures needs a source checkout: the test fixtures are not installed with "
            f"the package, and none were found under {fixtures}. Run from the repository, "
            "installed with `pip install -e .`."
        )

    # The fixtures are only a couple of KB each. At the production chunk size they
    # would each index as a single chunk, so every filtered query would have exactly
    # one candidate and hit rate and MRR would be 1.0 by construction -- a gate that
    # cannot fail is not a gate. A smaller chunk size splits each filing into several
    # passages so ranking is actually exercised.
    tmp = Path(tempfile.mkdtemp(prefix="finrag-eval-"))
    # Removed at exit rather than by a context manager: the store opened on it
    # is used by the caller after this returns. Every run used to leave one behind.
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    settings = replace(settings, data_root=tmp, chunk_size=400, chunk_overlap=60)
    result = index_filings(paths=paths, settings=settings)
    print(f"indexed {result['filings']} fixtures -> {result['chunks']} chunks\n")
    return open_store(settings), settings


def _run_compare(args, settings) -> int:
    """Sweep one suite across backends and print a ranking table."""
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    from .cache import enable_llm_cache
    from .eval.compare import compare_backends

    store = None
    if args.fixtures:
        store, settings = _fixture_index(settings)
    else:
        _ensure_shipped_index(settings)

    cases = None
    if args.dataset:
        from .eval.schema import DATASETS_DIR, load_agent_cases

        cases = load_agent_cases(DATASETS_DIR / f"{args.dataset}.yaml")

    enable_llm_cache(settings)
    backends = [b.strip().lower() for b in args.backends.split(",") if b.strip()]

    if args.suite == "ragas" and not settings.judge_backend:
        # Without a pinned judge every backend scores its own answers, so the
        # ranking would partly measure self-preference rather than quality.
        print("WARNING: FINRAG_JUDGE_BACKEND is unset, so each backend will judge its own")
        print("         answers. Pin one judge before publishing a RAGAS comparison.")
        print()

    report = compare_backends(
        backends,
        suite=args.suite,
        cases=cases,
        store=store,
        settings=settings,
        limit=args.limit,
        resume=args.resume,
        dataset=args.dataset or "default",
        corpus="fixtures" if args.fixtures else "real",
    )

    print("\n" + report.as_markdown())
    winner = report.winner()
    if winner:
        score = winner.score(report.rank_key)
        print(f"\nBest on {report.rank_key}: {winner.backend} ({winner.model}) at {score:.0%}")
        print(f"Promote with: FINRAG_LLM_BACKEND={winner.backend}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path("results") / f"compare-{args.suite}-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    print(f"\nWritten to {out}")
    return 0 if winner else 1


def _ensure_shipped_index(settings) -> None:
    """Unpack the committed index if this checkout has none, as the API does.

    Without it every eval on a fresh clone -- CI included -- found no index,
    and the dataset validator quietly skipped its corpus tier.
    """
    from .bootstrap import ensure_index

    if ensure_index(settings):
        print(f"unpacked the shipped index into {settings.index_dir}\n")


# What each eval suite reads. Anything else given is ignored, and said so.
_EVAL_FLAGS = {
    "datasets": {"gate"},
    "retrieval": {"fixtures", "gate"},
    "ragas": {"fixtures", "limit", "gold_context", "dataset", "resume"},
    "agent": {"fixtures", "limit", "dataset", "resume"},
}


def _print_spend(settings) -> None:
    if "vertex" not in (settings.llm_backend.lower(), settings.judge_backend.lower()):
        return
    from .spend import spent

    print(f"\nVertex spend so far (evals): ${spent(settings):.2f} of ${settings.eval_cap_usd:.2f}")


def _run_eval(args, settings) -> int:

    from .eval.checkpoint import checkpoint_path
    from .eval.tracking import config_params, track_run

    if args.gate and args.suite in ("ragas", "agent"):
        # Accepting the flag and exiting 0 regardless would report a passing
        # gate on a suite that has none, which is worse than refusing.
        print(
            f"--gate is only implemented for the retrieval and datasets suites; "
            f"'{args.suite}' has no thresholds. Its scores depend on a live model, so a "
            "pass/fail bar would be flaky rather than a gate."
        )
        return 2
    for flag in ("fixtures", "limit", "gold_context", "dataset", "resume"):
        if getattr(args, flag) and flag not in _EVAL_FLAGS[args.suite]:
            print(
                f"warning: --{flag.replace('_', '-')} has no effect on the {args.suite} suite",
                file=sys.stderr,
            )

    if not args.fixtures:
        _ensure_shipped_index(settings)

    # Deliberately before --fixtures. This suite asks whether the cases assert
    # things the real filings support, and the fixtures are three toy documents
    # that contain none of the real figures -- validating against them would
    # fail every case for the wrong reason.
    if args.suite == "datasets":
        from .eval.validate import validate_all

        report = validate_all(settings=settings)
        print(report.format_report())
        with track_run("datasets", config_params(settings, uses_llm=False)) as record:
            record(report.as_metrics())
        return 0 if report.ok or not args.gate else 1

    store = None
    if args.fixtures:
        store, settings = _fixture_index(settings)

    # Named case sets live next to the built-in ones; --dataset smoke selects
    # the 3-case suite sized for free daily quotas (and used by CI).
    cases = None
    if args.dataset:
        from .eval.schema import DATASETS_DIR, load_agent_cases

        cases = load_agent_cases(DATASETS_DIR / f"{args.dataset}.yaml")

    # One set of params both records the run and keys its checkpoint, so a
    # --resume can only ever continue a run under the identical configuration.
    corpus = "fixtures" if args.fixtures else "real"
    run = {"dataset": args.dataset or "default", "corpus": corpus}
    if args.suite == "ragas":
        run["context_source"] = "gold" if args.gold_context else "retrieved"
    params = config_params(settings, uses_llm=args.suite != "retrieval", **run)

    if args.suite == "retrieval":
        from .eval.gate import CORPUS_THRESHOLDS, check
        from .eval.retrieval_eval import evaluate_retrieval
        from .eval.schema import (
            CORPUS_RETRIEVAL_DATASET,
            FIXTURE_RETRIEVAL_DATASET,
            load_retrieval_cases,
        )

        # The probe set has to match the corpus being probed.
        dataset = FIXTURE_RETRIEVAL_DATASET if args.fixtures else CORPUS_RETRIEVAL_DATASET
        report = evaluate_retrieval(
            cases=load_retrieval_cases(dataset), store=store, settings=settings
        )
        print(report.format_table())
        metrics = report.as_metrics()
        with track_run("retrieval", params) as record:
            record(metrics)
        print("\n" + "\n".join(f"  {k:22} {v}" for k, v in metrics.items()))

        if args.gate:
            result = check(report, None if args.fixtures else CORPUS_THRESHOLDS)
            if not args.fixtures:
                # The shipped index has to be what the code would build now,
                # or this gate measures an index nobody can reproduce.
                from .ingest.index import manifest_drift

                drift = manifest_drift(settings)
                if drift:
                    result.passed = False
                    result.failures.append(
                        f"the shipped index was chunked differently from the code's settings "
                        f"(index, settings): {drift}"
                    )
            print("\n" + result.format())
            return 0 if result.passed else 1
        return 0

    path = checkpoint_path(args.suite, params)

    if args.suite == "ragas":
        from .eval.ragas_eval import evaluate_ragas

        report = evaluate_ragas(
            cases=cases,
            store=store,
            settings=settings,
            use_gold_context=args.gold_context,
            limit=args.limit,
            checkpoint_path=path,
            fresh=not args.resume,
        )
        metrics = report.as_metrics()
        with track_run(f"ragas-{report.context_source}", params) as record:
            record(metrics)
        print(f"\ncontext source: {report.context_source}")
        print(f"context budget: {params.get('max_context_tokens')} tokens (0 = unlimited)")
        print("\n".join(f"  {k:22} {v}" for k, v in metrics.items()))
        _print_spend(settings)
        return 0 if report.samples else 1

    from .cache import enable_llm_cache
    from .eval.agent_eval import evaluate_agent

    enable_llm_cache(settings)
    report = evaluate_agent(
        cases=cases,
        store=store,
        settings=settings,
        limit=args.limit,
        checkpoint_path=path,
        fresh=not args.resume,
    )
    print(report.format_table())
    metrics = report.as_metrics()
    with track_run("agent", params) as record:
        record(metrics)
    print("\n" + "\n".join(f"  {k:22} {v}" for k, v in metrics.items()))
    _print_spend(settings)
    if metrics["errors"]:
        print(f"\n{metrics['errors']} case(s) failed; re-run with --resume to retry only those")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
