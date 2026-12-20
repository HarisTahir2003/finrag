"""The HTTP service.

Nothing here calls a provider or opens the real index. The agent and the store
are stubbed at their source modules, because api._load() builds both at startup
and the point of these tests is the endpoint contract, not the agent's answers.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from finrag import api  # noqa: E402

CONTEXT = (
    "--- AAPL FY2024 ---\n\n"
    "[chunk 1]\nTotal current assets 152,987\n\n"
    "[chunk 2]\nTotal current liabilities 176,392\n"
)


class _Action:
    def __init__(self, tool, tool_input):
        self.tool, self.tool_input = tool, tool_input


class _Step:
    def __init__(self, action, observation):
        self.action, self.observation = action, observation


class _StubAgent:
    def __init__(self, fail=False):
        self._fail = fail
        self.calls = 0

    def stream(self, _inputs):
        self.calls += 1
        if self._fail:
            raise RuntimeError("provider rejected the key")
        search = _Action(
            "search_10k_reports",
            {"ticker": "AAPL", "fiscal_year": 2024, "query": "total current assets"},
        )
        calc = _Action("calculator", {"expression": "152987/176392"})
        yield {"actions": [search]}
        yield {"steps": [_Step(search, CONTEXT)]}
        yield {"actions": [calc]}
        yield {"steps": [_Step(calc, "0.8673")]}
        yield {"output": "Apple's current ratio was 0.87."}


def _client(monkeypatch, *, agent=None, fallback=None, chunks=12376, filings=50, **overrides):
    """A client whose startup installs stubs instead of loading the real thing.

    ``agent`` is the primary route and ``fallback`` the Groq one; ``overrides``
    replace settings fields, ``llm_backend`` included.
    """
    from dataclasses import replace

    from finrag.config import get_settings
    from finrag.ratelimit import limiter

    settings = replace(
        get_settings(),
        **{
            "llm_backend": "anthropic",
            "turnstile_secret": "",
            "trusted_proxy_hops": 0,
            **overrides,
        },
    )

    def fake_load():
        api._state.update(
            settings=settings,
            store=object() if chunks is not None else None,
            coverage={"AAPL": [2024]},
            primary=api.Route(agent, settings) if agent else None,
            fallback=(
                api.Route(fallback, replace(settings, llm_backend="groq", chat_model=""))
                if fallback
                else None
            ),
        )

    limiter.reset()
    monkeypatch.setattr(api, "_load", fake_load)
    monkeypatch.setattr(api, "_index_size", lambda: chunks or 0)
    monkeypatch.setattr("finrag.ingest.download.list_filings", lambda **kw: [None] * filings)
    return TestClient(api.app)


def test_root_points_at_the_docs(monkeypatch):
    """The only URL anyone tries after starting the server used to 404."""
    with _client(monkeypatch, agent=None, chunks=0) as client:
        response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["docs"] == "/docs"
    assert "POST /ask" in body["endpoints"]


def test_health_is_cheap_and_always_ok(monkeypatch):
    """Liveness must not touch the index or a provider."""
    with _client(monkeypatch, agent=None, chunks=0) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_is_503_without_an_index(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent(), chunks=None) as client:
        assert client.get("/ready").status_code == 503


def test_ready_is_503_when_the_index_is_empty(monkeypatch):
    """Alive and useless is a real state, and it deserves its own answer.

    A process with no index should stop receiving traffic rather than 500 once
    per request.
    """
    with _client(monkeypatch, agent=_StubAgent(), chunks=0) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert "empty" in response.json()["detail"]


def test_ready_reports_the_chunk_count(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent()) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["chunks"] == 12376


def test_status_reports_the_resolved_model(monkeypatch):
    """chat_model is normally blank and means "this backend's default"."""
    with _client(monkeypatch, agent=_StubAgent()) as client:
        body = client.get("/status").json()

    assert body["model"], "a blank setting must not surface as a blank model"
    assert body["agent_available"] is True
    assert body["chunks_indexed"] == 12376
    assert body["filings_on_disk"] == 50
    assert set(("backend", "retrieval_mode", "rerank", "retrieval_k")) <= set(body)


def test_search_runs_no_llm(monkeypatch):
    """The endpoint exists to be free: it must work with no agent at all."""
    from langchain_core.documents import Document

    from finrag.retrieval import Retrieved

    captured = {}

    def fake_search(
        query, ticker, fiscal_year, store=None, settings=None, apply_context_budget=True
    ):
        captured["k"] = settings.retrieval_k
        captured["budget"] = apply_context_budget
        return Retrieved(
            documents=[
                Document(
                    page_content="Total current assets 152,987",
                    metadata={"ticker": "AAPL", "year": 2024},
                )
            ],
            ticker=ticker,
            fiscal_year=fiscal_year,
        )

    monkeypatch.setattr("finrag.retrieval.search_filing", fake_search)
    with _client(monkeypatch, agent=None) as client:
        response = client.post(
            "/search",
            json={"query": "total current assets", "ticker": "AAPL", "fiscal_year": 2024, "k": 3},
        )

    assert response.status_code == 200, "no agent must not break retrieval"
    body = response.json()
    assert body["count"] == 1
    assert body["passages"][0]["ticker"] == "AAPL"
    assert captured["k"] == 3, "k in the request should override the configured default"
    assert captured["budget"] is False, "a context budget belongs to a chat model, not to search"


def test_search_rejects_a_malformed_body(monkeypatch):
    with _client(monkeypatch, agent=None) as client:
        assert client.post("/search", json={"query": "x"}).status_code == 422
        assert (
            client.post(
                "/search", json={"query": "", "ticker": "AAPL", "fiscal_year": 2024}
            ).status_code
            == 422
        )


def test_ask_returns_the_answer_with_its_provenance(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent()) as client:
        body = client.post("/ask", json={"question": "current ratio?"}).json()

    assert "0.87" in body["answer"]
    assert body["sources"][0]["filing"] == "AAPL FY2024"
    assert len(body["sources"][0]["passages"]) == 2
    assert body["calculations"] == [{"expression": "152987/176392", "result": "0.8673"}]
    assert body["elapsed_seconds"] >= 0


def test_ask_is_503_without_an_agent(monkeypatch):
    """A missing provider key should cost /ask, not the whole service."""
    with _client(monkeypatch, agent=None) as client:
        response = client.post("/ask", json={"question": "anything"})

    assert response.status_code == 503
    assert "/meta" in response.json()["detail"]


def test_ask_is_502_when_the_provider_fails(monkeypatch):
    """Their outage is not our bug, and 500 would say it was.

    The provider's own text goes to the log, not the client: a public page has
    no business showing a raw error body.
    """
    with _client(monkeypatch, agent=_StubAgent(fail=True)) as client:
        response = client.post("/ask", json={"question": "anything"})

    assert response.status_code == 502
    assert "provider rejected the key" not in response.json()["detail"]
    assert "sidebar" not in response.json()["detail"], "the API has no key box to point at"


def test_ask_stream_emits_steps_then_one_final_answer(monkeypatch):
    with (
        _client(monkeypatch, agent=_StubAgent()) as client,
        client.stream("POST", "/ask/stream", json={"question": "current ratio?"}) as response,
    ):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())

    events = [line for line in raw.splitlines() if line.startswith("event:")]
    assert events.count("event: step") == 2, "one per tool call, as it starts"
    assert events.count("event: answer") == 1, "exactly one terminal event"

    final = json.loads(raw.split("event: answer\ndata: ")[1].split("\n\n")[0])
    assert "0.87" in final["answer"]
    assert final["sources"][0]["filing"] == "AAPL FY2024"
    assert final["calculations"][0]["expression"] == "152987/176392"


def test_ask_stream_reports_a_failure_in_band(monkeypatch):
    """The response has already begun, so an error cannot be a status code."""
    with (
        _client(monkeypatch, agent=_StubAgent(fail=True)) as client,
        client.stream("POST", "/ask/stream", json={"question": "x"}) as response,
    ):
        assert response.status_code == 200
        raw = "".join(response.iter_text())

    assert "event: error" in raw
    assert "provider rejected the key" not in raw


# ------------------------------------------------- routing between models


@pytest.fixture
def ledger():
    from finrag import spend

    memory = spend.MemoryLedger()
    spend.set_ledger(memory)
    yield memory
    spend.set_ledger(None)


def test_a_failing_model_hands_the_question_to_the_fallback(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent(fail=True), fallback=_StubAgent()) as client:
        body = client.post("/ask", json={"question": "current ratio?"}).json()
        with client.stream("POST", "/ask/stream", json={"question": "current ratio?"}) as response:
            raw = "".join(response.iter_text())

    assert "0.87" in body["answer"]
    assert body["fallback"] is True and body["backend"] == "groq"
    assert "unavailable; answering with" in raw, "the stream says the model changed"


def test_vertex_answers_while_the_demo_has_credit(monkeypatch, ledger):
    primary = _StubAgent()
    with _client(
        monkeypatch, agent=primary, fallback=_StubAgent(), llm_backend="vertex", demo_cap_usd=1.0
    ) as client:
        body = client.post("/ask", json={"question": "q"}).json()

    assert primary.calls == 1
    assert body["fallback"] is False and body["budget_left"] == 1.0


def test_vertex_closes_a_question_short_of_the_cap(monkeypatch, ledger):
    """At the cap the demo keeps answering, on the fallback, rather than refusing."""
    ledger.add("demo", 0.97)
    primary = _StubAgent()
    with _client(
        monkeypatch, agent=primary, fallback=_StubAgent(), llm_backend="vertex", demo_cap_usd=1.0
    ) as client:
        body = client.post("/ask", json={"question": "q"}).json()
        meta = client.get("/meta").json()

    assert primary.calls == 0, "no Vertex call within a question of the cap"
    assert body["fallback"] is True
    assert meta["fallback"] is True and meta["backend"] == "groq"


def test_vertex_closes_after_the_credit_end_date(monkeypatch, ledger):
    from datetime import date

    primary = _StubAgent()
    with _client(
        monkeypatch,
        agent=primary,
        fallback=_StubAgent(),
        llm_backend="vertex",
        vertex_until=date(2020, 1, 1),
    ) as client:
        assert client.post("/ask", json={"question": "q"}).json()["fallback"] is True
    assert primary.calls == 0


def test_an_unreadable_ledger_closes_vertex(monkeypatch):
    """Spend that cannot be read counts as spent: the cap is the promise."""
    from finrag import spend

    class Broken:
        def total(self, scope):
            raise ConnectionError("firestore down")

    spend.set_ledger(Broken())
    try:
        primary = _StubAgent()
        with _client(
            monkeypatch, agent=primary, fallback=_StubAgent(), llm_backend="vertex"
        ) as client:
            assert client.post("/ask", json={"question": "q"}).json()["fallback"] is True
        assert primary.calls == 0
    finally:
        spend.set_ledger(None)


def test_meta_tells_a_client_what_it_needs(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent(), turnstile_secret="s") as client:
        body = client.get("/meta").json()

    assert body["coverage"] == {"AAPL": [2024]}
    assert body["examples"] and body["model"] and body["fallback"] is False
    assert body["turnstile"] is True
    assert body["budget_left"] is None, "no credit to report off Vertex"


# ---------------------------------------------------------- abuse guards


def test_asking_needs_a_turnstile_token_when_configured(monkeypatch):
    seen = {}

    def verify(token, ip, secret):
        seen.update(token=token, secret=secret)
        return token == "good"

    monkeypatch.setattr(api, "_is_human", verify)
    with _client(monkeypatch, agent=_StubAgent(), turnstile_secret="secret") as client:
        assert client.post("/ask", json={"question": "q"}).status_code == 403
        assert (
            client.post("/ask", json={"question": "q", "turnstile_token": "bad"}).status_code == 403
        )
        assert (
            client.post("/ask", json={"question": "q", "turnstile_token": "good"}).status_code
            == 200
        )
    assert seen["secret"] == "secret"


def test_turnstile_fails_closed(monkeypatch):
    def down(*a, **k):
        raise OSError("cloudflare unreachable")

    monkeypatch.setattr("urllib.request.urlopen", down)
    assert api._is_human("token", "1.2.3.4", "secret") is False
    assert api._is_human(None, "1.2.3.4", "secret") is False


def test_turnstile_accepts_only_tokens_issued_on_this_site(monkeypatch):
    import io
    from dataclasses import replace

    from finrag.config import get_settings

    def cloudflare_says(hostname):
        body = json.dumps({"success": True, "hostname": hostname}).encode()
        monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(body))

    settings = replace(get_settings(), cors_origins="https://finrag-74n.pages.dev")
    monkeypatch.setitem(api._state, "settings", settings)
    cloudflare_says("finrag-74n.pages.dev")
    assert api._is_human("t", "1.2.3.4", "0xREAL") is True
    cloudflare_says("someone-else.example")
    assert api._is_human("t", "1.2.3.4", "0xREAL") is False
    assert api._is_human("t", "1.2.3.4", "1x0000000000000000000000000000000AA") is True, (
        "Cloudflare's test secrets answer for any hostname"
    )


def test_page_loads_do_not_each_read_the_ledger(monkeypatch):
    """/meta is open to anyone: a flood of page loads must not be a flood of Firestore reads."""
    from finrag import spend

    class Counting(spend.MemoryLedger):
        reads = 0

        def total(self, scope):
            Counting.reads += 1
            return super().total(scope)

    spend.set_ledger(Counting())
    try:
        with _client(
            monkeypatch, agent=_StubAgent(), fallback=_StubAgent(), llm_backend="vertex"
        ) as client:
            for _ in range(5):
                assert client.get("/meta").status_code == 200
    finally:
        spend.set_ledger(None)
    assert Counting.reads == 1


def test_each_visitor_is_limited_and_told_when_to_return(monkeypatch):
    with _client(monkeypatch, agent=_StubAgent(), questions_per_session=1) as client:
        assert client.post("/ask", json={"question": "q"}).status_code == 200
        refused = client.post("/ask", json={"question": "q"})

    assert refused.status_code == 429
    assert int(refused.headers["Retry-After"]) > 0
    assert "sidebar" not in refused.json()["detail"]


def test_the_limit_counts_the_address_the_proxy_saw(monkeypatch):
    """The leftmost X-Forwarded-For entry is the client's to write."""
    with _client(
        monkeypatch, agent=_StubAgent(), questions_per_session=1, trusted_proxy_hops=1
    ) as client:
        first = {"X-Forwarded-For": "1.1.1.1, 9.9.9.9"}
        spoofed = {"X-Forwarded-For": "2.2.2.2, 9.9.9.9"}
        assert client.post("/ask", json={"question": "q"}, headers=first).status_code == 200
        assert client.post("/ask", json={"question": "q"}, headers=spoofed).status_code == 429


def test_searches_are_limited_per_visitor(monkeypatch):
    from finrag.retrieval import Retrieved

    monkeypatch.setattr(
        "finrag.retrieval.search_filing", lambda *a, **k: Retrieved([], "AAPL", 2024)
    )
    body = {"query": "x", "ticker": "AAPL", "fiscal_year": 2024}
    with _client(monkeypatch, searches_per_minute=1) as client:
        assert client.post("/search", json=body).status_code == 200
        assert client.post("/search", json=body).status_code == 429


def test_inputs_are_capped(monkeypatch):
    turn = {"question": "q", "answer": "a"}
    with _client(monkeypatch, agent=_StubAgent()) as client:
        assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
        assert client.post("/ask", json={"question": "q", "history": [turn] * 7}).status_code == 422
        assert client.post("/ask", json={"question": "q", "history": [turn] * 6}).status_code == 200
        search = {"query": "x", "ticker": "AAPL", "fiscal_year": 2024, "k": 21}
        assert client.post("/search", json=search).status_code == 422


def test_history_reaches_the_agent_as_turns(monkeypatch):
    seen = {}

    class Recording(_StubAgent):
        def stream(self, inputs):
            seen.update(inputs)
            yield {"output": "ok"}

    with _client(monkeypatch, agent=Recording()) as client:
        client.post(
            "/ask", json={"question": "and 2023?", "history": [{"question": "q1", "answer": "a1"}]}
        )
    assert seen["input"] == "and 2023?"
    assert seen["chat_history"] == [("human", "q1"), ("ai", "a1")]


def test_only_the_configured_origins_may_call_from_a_browser(monkeypatch):
    preflight = {"Access-Control-Request-Method": "POST"}
    with _client(monkeypatch, agent=_StubAgent()) as client:
        allowed = client.options("/ask", headers={"Origin": "http://localhost:3000", **preflight})
        refused = client.options("/ask", headers={"Origin": "https://evil.example", **preflight})

    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in refused.headers
