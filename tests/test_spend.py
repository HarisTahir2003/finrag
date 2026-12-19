"""The Vertex spend ledger: priced right, never undercounted, and enforced."""

from __future__ import annotations

from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from finrag import spend
from finrag.config import get_settings


@pytest.fixture
def ledger():
    memory = spend.MemoryLedger()
    spend.set_ledger(memory)
    yield memory
    spend.set_ledger(None)


def _result(usage: dict | None) -> LLMResult:
    message = AIMessage(content="ok", usage_metadata=usage)
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def _tracker(cap: float = 5.0) -> spend.SpendTracker:
    settings = replace(get_settings(), eval_cap_usd=cap)
    return spend.callbacks_for("gemini-2.5-flash", settings)[0]


def test_thinking_tokens_are_charged_as_output():
    """Vertex reports thinking outside output_tokens; Google bills it as output."""
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 0,
        "total_tokens": 2_000_000,
        "output_token_details": {"reasoning": 1_000_000},
    }
    assert spend.cost_usd(usage, "gemini-2.5-flash") == pytest.approx(0.30 + 2.50)


def test_each_call_is_added_to_the_ledger(ledger):
    tracker = _tracker()
    usage = {"input_tokens": 10_000, "output_tokens": 1_000, "total_tokens": 11_000}
    tracker.on_llm_end(_result(usage))
    tracker.on_llm_end(_result(usage))
    assert ledger.total("evals") == pytest.approx(2 * (10_000 * 0.30 + 1_000 * 2.50) / 1e6)


def test_cache_hits_are_free_and_unreported_usage_is_not(ledger):
    tracker = _tracker()
    cached = {"input_tokens": 10_000, "output_tokens": 1_000, "total_tokens": 11_000}
    tracker.on_llm_end(_result(cached | {"total_cost": 0}))
    assert ledger.total("evals") == 0
    tracker.on_llm_end(_result(None))
    assert ledger.total("evals") == spend.UNKNOWN_CALL_USD, "a gap must overcount, not vanish"


def test_no_call_is_made_once_the_cap_is_reached(ledger):
    ledger.add("evals", 5.0)
    with pytest.raises(spend.SpendCapReached):
        _tracker(cap=5.0).on_chat_model_start({}, [[]])


def test_a_model_without_a_price_is_refused():
    with pytest.raises(RuntimeError, match="no price"):
        spend.callbacks_for("gemini-9-ultra", get_settings())


def test_every_vertex_model_carries_the_tracker_without_changing_its_cache_key(monkeypatch):
    """The cap only holds if no Vertex model is built without it -- and adding it
    must not change the LLM-cache key, or every cached answer would be paid for again."""
    pytest.importorskip("langchain_google_vertexai")
    from finrag.llm import get_chat_model

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    settings = replace(get_settings(), llm_backend="vertex", chat_model="")
    model = get_chat_model(settings)
    assert any(isinstance(c, spend.SpendTracker) for c in model.callbacks)

    bare = get_chat_model(settings, callbacks=[])
    assert model._get_llm_string() == bare._get_llm_string()


def test_the_agent_eval_stops_at_the_cap(tmp_path):
    """Every later case would be refused too, so the run ends rather than
    recording a column of identical failures."""
    from finrag.eval.agent_eval import evaluate_agent
    from finrag.eval.schema import AgentCase

    class CappedAgent:
        calls = 0

        def invoke(self, _):
            self.calls += 1
            raise spend.SpendCapReached("cap")

    agent = CappedAgent()
    cases = [AgentCase(id=f"c{i}", question="q", ticker="AAPL", fiscal_year=2023) for i in range(3)]
    with pytest.raises(spend.SpendCapReached):
        evaluate_agent(cases=cases, agent=agent, checkpoint_path=tmp_path / "c.jsonl")
    assert agent.calls == 1


def test_vertex_defaults_to_the_global_endpoint(monkeypatch):
    # us-central1 answered 404 for every Gemini model; global serves them at the base price.
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    from finrag.config import Settings

    assert Settings().gcp_location == "global"
