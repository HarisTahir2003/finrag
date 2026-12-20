"""HTTP service over the agent, built to face the public.

    uvicorn finrag.api:app          # or: finrag serve

The agents are built **once**, at startup, not per request. Constructing one
loads a sentence-transformer, a cross-encoder and a Chroma collection -- seconds
of work and hundreds of megabytes -- so per-request construction would make the
first token slower than the whole answer.

Two agents, in fact: the configured backend (Vertex, on promotional credit) and
a fallback (FINRAG_LLM_FALLBACKS, Groq's free tier). Each question goes to the
first that is open. Vertex closes when the demo's credit ledger is within a
question of its cap, after FINRAG_VERTEX_UNTIL, or when a call fails -- a
quota, a disabled API, a retired model -- and the fallback finishes the
question. The answer says which model gave it.

Retrieval is exposed separately from answering. `/search` runs no LLM at all,
which makes it free, fast, and the honest way to inspect what the agent would
have been given before paying a provider to read it.

Public means abused. Asking needs a Cloudflare Turnstile token when
TURNSTILE_SECRET_KEY is set, and is limited per visitor and per day; inputs are
capped in length; errors tell the client what to do and the log what happened.
"""

from __future__ import annotations

import json
import logging
import ssl
import time
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .presentation import examples, failure_message, limit_message
from .ratelimit import limiter, spend_check

log = logging.getLogger(__name__)

TURNSTILE_VERIFY = "https://challenges.cloudflare.com/turnstile/v0/siteverify"

# Vertex closes this far short of the demo cap, so a question never starts
# without room to finish: one is at most agent_max_iterations calls of about
# a cent each. The ledger's own check stops any call past the cap regardless.
DEMO_MARGIN_USD = 0.05


@dataclass(frozen=True)
class Route:
    """One agent a question can be sent to."""

    agent: Any
    settings: Settings

    @property
    def backend(self) -> str:
        return self.settings.llm_backend.lower()

    @property
    def model(self) -> str:
        from .llm import default_model_for

        return self.settings.chat_model or default_model_for(self.backend)


# Built at startup and shared. Everything in here is read-only per request: the
# executor holds no per-call state, Chroma serialises its own reads, and the
# cross-encoder is only ever asked to score. FastAPI runs sync endpoints in a
# threadpool, so concurrent requests share these rather than rebuilding them.
_state: dict[str, Any] = {
    "settings": None,
    "store": None,
    "coverage": {},
    "primary": None,
    "fallback": None,
}


def _build_route(settings: Settings, store) -> Route | None:
    """An agent for this backend, or None -- a missing key costs /ask, not the service."""
    from .agent import build_agent

    try:
        overrides = {}
        if settings.llm_backend.lower() == "vertex":
            from .llm import default_model_for
            from .spend import callbacks_for

            model = settings.chat_model or default_model_for("vertex")
            overrides["callbacks"] = callbacks_for(model, settings, "demo", settings.demo_cap_usd)
        return Route(build_agent(store=store, settings=settings, **overrides), settings)
    except Exception as exc:  # noqa: BLE001 - /search and /health must still work
        log.warning("%s agent unavailable at startup (%s)", settings.llm_backend, exc)
        return None


def _load() -> None:
    from .bootstrap import ensure_index
    from .ingest.index import corpus_coverage, open_store

    settings = get_settings()
    _state.update(settings=settings, store=None, coverage={}, primary=None, fallback=None)

    # Unpack the shipped archive before anything opens the store: an opened
    # store is a non-empty directory, and ensure_index never unpacks over one.
    try:
        ensure_index(settings)
        store = open_store(settings)
    except Exception as exc:  # noqa: BLE001 - /health and /ready must still answer
        log.error("no usable index (%s); /search and /ask will return 503", exc)
        return
    _state["store"] = store
    _state["coverage"] = corpus_coverage(settings, store=store)

    # The reranker is baked into the image but still loads into *this process*
    # the first time something reranks -- which made the first /search take 16
    # seconds against 1.4 afterwards. Startup is the right place to pay that.
    if settings.rerank:
        try:
            from .rerank import get_reranker

            get_reranker(settings)
        except Exception as exc:  # noqa: BLE001 - a slow first search beats no service
            log.warning("could not preload the reranker (%s)", exc)

    # The example questions are the commonest ones asked; a repeat of any
    # question costs nothing from the cache.
    try:
        from .cache import enable_llm_cache

        enable_llm_cache(settings)
    except Exception as exc:  # noqa: BLE001 - uncached is slower, not broken
        log.warning("LLM cache off (%s)", exc)

    _state["primary"] = _build_route(settings, store)
    names = [n.strip().lower() for n in settings.llm_fallbacks.split(",") if n.strip()]
    fallback = next((n for n in names if n != settings.llm_backend.lower()), None)
    if fallback:
        # Its own default model: model ids do not transfer between providers.
        _state["fallback"] = _build_route(
            replace(settings, llm_backend=fallback, chat_model=""), store
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load()
    yield
    # No teardown: clearing _state here raced in-flight requests into KeyErrors,
    # and the process is exiting anyway.


app = FastAPI(
    title="finrag",
    version="0.4.0",
    summary="Retrieval-augmented question answering over SEC 10-K filings.",
    lifespan=lifespan,
)
# The web UI is served from another origin, so a browser needs this to call in.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ----------------------------------------------------------------- schema


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, examples=["total current assets"])
    ticker: str = Field(..., min_length=1, max_length=10, examples=["AAPL"])
    fiscal_year: int = Field(..., ge=1990, le=2100, examples=[2024])
    k: int | None = Field(None, ge=1, le=20, description="Defaults to the configured retrieval_k")


class Passage(BaseModel):
    text: str
    ticker: str
    fiscal_year: int


class SearchResponse(BaseModel):
    passages: list[Passage]
    count: int
    elapsed_seconds: float


class Turn(BaseModel):
    question: str = Field(..., max_length=1000)
    answer: str = Field(..., max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=1, max_length=1000, examples=["What was Apple's current ratio in 2024?"]
    )
    # Earlier turns, oldest first. Capped because every turn is resent to the
    # model on every step of the answer.
    history: list[Turn] = Field(default_factory=list, max_length=6)
    turnstile_token: str | None = Field(None, max_length=4096)


class Source(BaseModel):
    filing: str
    query: str
    passages: list[str]


class Calculation(BaseModel):
    expression: str
    result: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    calculations: list[Calculation]
    backend: str
    model: str
    # True when the answer came from the fallback rather than the configured backend.
    fallback: bool
    # Demo credit left on Vertex in USD; null when Vertex is not the backend.
    budget_left: float | None
    elapsed_seconds: float


# --------------------------------------------------------------- helpers


class AnswerFailed(Exception):
    """Every route failed. The message is written for the person asking."""


def client_ip(request: Request, trusted_hops: int) -> str:
    """The address a limit should count against.

    X-Forwarded-For is read from the right: each proxy appends the address it
    saw, while the leftmost entries are whatever the client chose to send.
    Trusting the first entry let anyone reset their own limit with a header.
    """
    if trusted_hops > 0:
        forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
        forwarded = [p for p in forwarded if p]
        if len(forwarded) >= trusted_hops:
            return forwarded[-trusted_hops]
    return request.client.host if request.client else "unknown"


def _is_human(token: str | None, ip: str, secret: str) -> bool:
    """Check a Turnstile token with Cloudflare. Fails closed."""
    if not token:
        return False
    data = urllib.parse.urlencode({"secret": secret, "response": token, "remoteip": ip}).encode()
    try:
        # certifi's bundle where installed: a python.org build on macOS ships no
        # CA certificates, so the default context refused Cloudflare outright.
        try:
            import certifi

            tls = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            tls = ssl.create_default_context()
        with urllib.request.urlopen(TURNSTILE_VERIFY, data=data, timeout=5, context=tls) as reply:
            verdict = json.load(reply)
    except Exception as exc:  # noqa: BLE001 - unverifiable is refused, never waved through
        log.warning("Turnstile verification failed (%s)", exc)
        return False
    if not verdict.get("success"):
        return False
    # A token solved on some other site that shares this widget is still a
    # token: accept only those issued on the pages this API serves. Cloudflare's
    # test secrets (1x…, 2x…, 3x…) answer for any hostname, so they are exempt.
    settings = _state.get("settings")
    if settings and not secret.startswith(("1x", "2x", "3x")):
        hosts = {
            urllib.parse.urlsplit(o.strip()).hostname for o in settings.cors_origins.split(",")
        }
        if verdict.get("hostname") not in hosts:
            log.warning("Turnstile token issued for %r, not this site", verdict.get("hostname"))
            return False
    return True


# Every page load (/meta) and every question reads the demo total, and those
# endpoints are open: uncached, a flood of page loads was a flood of Firestore
# reads past the free tier. Spend moves about a cent a question, and the
# ledger's own check before each Vertex call stops any call past the cap, so a
# total up to this old only decides routing and what /meta reports.
SPENT_TTL_SECONDS = 30.0
_spent_cache: tuple[object, float, float] | None = None


def _demo_spent(settings: Settings) -> float:
    """The demo's spend, read at most once per SPENT_TTL_SECONDS per ledger."""
    global _spent_cache
    from .spend import get_ledger

    ledger = get_ledger(settings)
    now = time.monotonic()
    cached = _spent_cache
    if cached and cached[0] is ledger and now - cached[1] < SPENT_TTL_SECONDS:
        return cached[2]
    value = ledger.total("demo")  # a failed read raises and is never cached
    _spent_cache = (ledger, now, value)
    return value


def _vertex_budget() -> float | None:
    """Demo credit left on Vertex, or None if Vertex is not the primary or the ledger is unreadable."""
    settings, primary = _state["settings"], _state["primary"]
    if primary is None or primary.backend != "vertex":
        return None
    try:
        return round(max(0.0, settings.demo_cap_usd - _demo_spent(settings)), 4)
    except Exception as exc:  # noqa: BLE001 - an unreadable ledger closes Vertex, see _routes
        log.error("spend ledger unreadable (%s)", exc)
        return None


def _routes() -> list[Route]:
    """The agents to try for the next question, in order."""
    settings, primary, fallback = _state["settings"], _state["primary"], _state["fallback"]
    routes = []
    if primary is not None:
        is_vertex = primary.backend == "vertex"
        expired = (
            is_vertex
            and settings.vertex_until is not None
            and datetime.now(timezone.utc).date() > settings.vertex_until
        )
        # Unknown spend counts as spent: the cap is the promise being kept.
        left = _vertex_budget() if is_vertex and not expired else None
        if not expired and (not is_vertex or (left is not None and left > DEMO_MARGIN_USD)):
            routes.append(primary)
    if fallback is not None:
        routes.append(fallback)
    return routes


def _require_routes() -> list[Route]:
    routes = _routes()
    if not routes:
        raise HTTPException(
            status_code=503,
            detail="No model is available to answer right now. GET /meta says which is configured.",
        )
    return routes


def _admit(request: AskRequest, http: Request) -> None:
    """Refuse a question before it costs anything: not a person, or over a limit."""
    settings = _state["settings"]
    ip = client_ip(http, settings.trusted_proxy_hops)
    if settings.turnstile_secret and not _is_human(
        request.turnstile_token, ip, settings.turnstile_secret
    ):
        raise HTTPException(
            status_code=403,
            detail="Could not confirm this request came from a person. Reload the page and ask again.",
        )
    decision = spend_check(settings, ip)
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail=limit_message(decision),
            headers={"Retry-After": str(int(decision.retry_after) + 1)},
        )


def _answer_events(request: AskRequest):
    """Yield (event, payload) for one question, moving to the next route if one fails.

    A route that fails mid-answer may already have reported steps; the client
    is told the model changed, and the next one starts the question again.
    """
    from .agent import stream_agent_run

    history = [m for t in request.history for m in (("human", t.question), ("ai", t.answer))]
    routes = _require_routes()
    started = time.perf_counter()
    for i, route in enumerate(routes):
        try:
            for kind, payload in stream_agent_run(route.agent, request.question, history):
                if kind == "answer":
                    payload.update(
                        backend=route.backend,
                        model=route.model,
                        fallback=route is not _state["primary"],
                        budget_left=_vertex_budget(),
                        elapsed_seconds=round(time.perf_counter() - started, 3),
                    )
                yield kind, payload
            return
        except Exception as exc:  # noqa: BLE001 - classified for the reader, logged in full
            if i + 1 < len(routes):
                log.warning(
                    "%s failed (%s); answering on %s", route.model, exc, routes[i + 1].model
                )
                text = (
                    f"{route.model} is unavailable; answering with {routes[i + 1].model} instead."
                )
                yield "step", {"text": text, "tool": None}
                continue
            log.error("answer failed on %s: %s", route.model, exc, exc_info=exc)
            raise AnswerFailed(failure_message(exc, route.backend)) from exc


def _index_size() -> int:
    from .ingest.index import collection_size

    return collection_size(_state["settings"], store=_state["store"])


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


# ------------------------------------------------------------- endpoints


@app.get("/", tags=["ops"])
def index() -> dict:
    """What this is and where to go.

    A bare 404 at the front door is a bad answer to the only URL someone
    naturally tries after starting the server. This is deliberately not a
    redirect to /docs: a browser gets its bearings either way, and a client
    gets a machine-readable list instead of a 307 with no body.
    """
    return {
        "service": "finrag",
        "version": app.version,
        "docs": "/docs",
        "endpoints": {
            "GET /health": "liveness",
            "GET /ready": "readiness — 503 when the index cannot serve",
            "GET /status": "configuration and corpus size",
            "GET /meta": "what a client needs: coverage, examples, the active model",
            "POST /search": "retrieval only, no LLM",
            "POST /ask": "answer with sources and calculations",
            "POST /ask/stream": "the same run, as server-sent events",
        },
    }


# async, both: a sync endpoint waits for a threadpool slot, and with every slot
# held by a long /ask the platform's health check would time out and restart a
# healthy instance.
@app.get("/health", tags=["ops"])
async def health() -> dict:
    """Liveness. Cheap on purpose -- it must not touch the index or a provider."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
async def ready() -> dict:
    """Readiness: can this process actually answer?

    Separate from /health because they fail for different reasons and want
    different responses. A process with no index is alive and useless, and a
    load balancer should stop sending it traffic rather than watch it 500 per
    request. Counts the store opened at startup -- a millisecond's read, so
    it does not block the loop -- rather than opening another per probe.
    """
    if _state.get("store") is None:
        raise HTTPException(status_code=503, detail="No index is loaded; the server log says why.")
    size = _index_size()
    if size == 0:
        raise HTTPException(status_code=503, detail="The index is empty; run `finrag index`.")
    return {"status": "ready", "chunks": size}


@app.get("/status", tags=["ops"])
def status() -> dict:
    """Configuration and corpus, resolved rather than as written.

    `chat_model` is normally blank and means "this backend's default", so
    reporting the raw setting would answer the question nobody asked.
    """
    settings = _state["settings"]
    from .ingest.download import list_filings

    try:
        chunks = _index_size()
    except Exception:  # noqa: BLE001 - status should describe a broken index, not die with it
        chunks = -1

    primary, fallback = _state["primary"], _state["fallback"]
    return {
        "backend": settings.llm_backend,
        "model": primary.model if primary else None,
        "fallback_model": fallback.model if fallback else None,
        "agent_available": bool(_routes()),
        "embeddings": settings.embedding_backend,
        "chunk_strategy": settings.chunk_strategy,
        "retrieval_mode": settings.retrieval_mode,
        "rerank": settings.rerank,
        "retrieval_k": settings.retrieval_k,
        "chunks_indexed": chunks,
        "filings_on_disk": len(list_filings(settings=settings)),
    }


@app.get("/meta", tags=["ops"])
def meta() -> dict:
    """What a client needs to draw itself: coverage, examples, and who will answer."""
    from .llm import fits_multi_filing_question

    routes = _routes()
    active = routes[0] if routes else None
    return {
        "coverage": _state["coverage"],
        "examples": examples(active is not None and fits_multi_filing_question(active.settings)),
        "backend": active.backend if active else None,
        "model": active.model if active else None,
        "fallback": active is not None and active is not _state["primary"],
        "budget_left": _vertex_budget(),
        "turnstile": bool(_state["settings"].turnstile_secret),
    }


@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search(request: SearchRequest, http: Request) -> SearchResponse:
    """Retrieval only. No LLM, no provider key, no cost."""
    from .retrieval import search_filing

    if _state.get("store") is None:
        raise HTTPException(status_code=503, detail="No index is loaded; GET /ready says why.")
    settings = _state["settings"]
    decision = limiter.allow(
        ("search", client_ip(http, settings.trusted_proxy_hops), settings.searches_per_minute, 60.0)
    )
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many searches; try again in about {decision.retry_after_human}.",
            headers={"Retry-After": str(int(decision.retry_after) + 1)},
        )
    if request.k:
        settings = replace(settings, retrieval_k=request.k)

    started = time.perf_counter()
    found = search_filing(
        request.query,
        request.ticker,
        request.fiscal_year,
        store=_state["store"],
        settings=settings,
        # The budget is a property of the chat model, and this endpoint calls
        # none -- trimming here would make retrieval results depend on which
        # provider happened to be configured.
        apply_context_budget=False,
    )
    return SearchResponse(
        passages=[
            Passage(
                text=d.page_content,
                ticker=str(d.metadata.get("ticker", "")),
                fiscal_year=int(d.metadata.get("year", 0)),
            )
            for d in found.documents
        ],
        count=len(found.documents),
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )


@app.post("/ask", response_model=AskResponse, tags=["agent"])
def ask(request: AskRequest, http: Request) -> AskResponse:
    _require_routes()
    _admit(request, http)
    try:
        final = next(p for kind, p in _answer_events(request) if kind == "answer")
    except AnswerFailed as exc:
        # 502: the provider failed, not this service.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(**final)


@app.post("/ask/stream", tags=["agent"])
def ask_stream(request: AskRequest, http: Request) -> StreamingResponse:
    """The same run as /ask, narrated as it happens.

    An answer takes tens of seconds across several tool calls. Sent as
    server-sent events: `step` per tool call, then one `answer` carrying the
    same payload /ask returns, so a client need not accumulate anything. A
    failure after the stream has begun arrives as an `error` event.

    Refusals happen before the stream opens, so they keep their status codes.
    The generator is synchronous deliberately -- Starlette iterates a sync
    generator in a threadpool, whereas an async one calling the blocking agent
    would stall the event loop for every other request.
    """
    _require_routes()
    _admit(request, http)

    def events():
        try:
            for kind, payload in _answer_events(request):
                yield _sse(kind, payload)
        except AnswerFailed as exc:
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # Proxies that buffer will happily hold a 45-second stream to the end.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
