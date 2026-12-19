"""Evaluation integrity: a score must measure what it claims, on the config it names."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from finrag import cli
from finrag.config import get_settings
from finrag.eval.agent_eval import AgentCaseResult, answer_matches, evaluate_agent
from finrag.eval.checkpoint import Checkpoint
from finrag.eval.schema import AgentCase

# ---- answer_accuracy (M1) ---------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected", "right"),
    [
        ("The current ratio is 0.99.", {"value": 0.988, "unit": "ratio", "tolerance": 0.005}, True),
        (
            "The current ratio is 1.07.",
            {"value": 0.988, "unit": "ratio", "tolerance": 0.005},
            False,
        ),
        (
            "A net loss margin of 0.53%.",
            {"value": -0.53, "unit": "percent", "tolerance": 0.01},
            True,
        ),
        ("Margin was -0.53", {"value": -0.53, "unit": "percent", "tolerance": 0.01}, False),
        ("Turnover was 3.15x.", {"value": [3.18, 3.15], "unit": "ratio", "tolerance": 0.025}, True),
        ("FCF was $1.6 billion.", {"value": 1618.5, "unit": "usd_millions", "tolerance": 25}, True),
        ("FCF was $1,618,528.", {"value": 1618.5, "unit": "usd_millions", "tolerance": 25}, True),
        ("FCF was $1,618M.", {"value": 1618.5, "unit": "usd_millions", "tolerance": 25}, True),
        (
            "FCF was $2.0 billion.",
            {"value": 1618.5, "unit": "usd_millions", "tolerance": 25},
            False,
        ),
        ("It rose 22 percent.", {"value": 22, "unit": "percent", "tolerance": 0.5}, True),
    ],
)
def test_answer_matches_reads_figures_in_their_units(answer, expected, right):
    assert answer_matches(answer, expected) is right


def test_inputs_quoted_alongside_a_wrong_result_do_not_score_as_right():
    """The inputs of a ratio are millions-scale; they cannot pass for the ratio."""
    answer = "Current assets $143,566M over current liabilities $145,308M gives 1.2."
    assert not answer_matches(answer, {"value": 0.988, "unit": "ratio", "tolerance": 0.005})


def test_accuracy_counts_only_quantitative_cases():
    def result(expected, answer):
        case = AgentCase(id="x", question="q", ticker="AAPL", fiscal_year=2023, expected=expected)
        return AgentCaseResult(case=case, answer=answer)

    ratio = {"value": 0.988, "unit": "ratio", "tolerance": 0.005}
    from finrag.eval.agent_eval import AgentReport

    report = AgentReport(
        results=[result(ratio, "0.988"), result(ratio, "1.5"), result(None, "narrative")]
    )
    metrics = report.as_metrics()
    assert metrics["answer_accuracy"] == 0.5
    assert metrics["quantitative_cases"] == 2


# ---- the question is sent as written (B7) -----------------------------------


def test_the_prompt_carries_no_company_or_year_hint(tmp_path):
    seen = []

    class Recorder:
        def invoke(self, payload):
            seen.append(payload["input"])
            return {"output": "x", "intermediate_steps": []}

    case = AgentCase(
        id="c", question="Apple's current ratio in 2023?", ticker="AAPL", fiscal_year=2023
    )
    evaluate_agent(cases=[case], agent=Recorder())
    assert seen == ["Apple's current ratio in 2023?"]


def test_the_validator_requires_questions_to_name_company_and_year(monkeypatch):
    from finrag.eval import validate

    bad = AgentCase(
        id="b", question="What was the effective tax rate?", ticker="GOOGL", fiscal_year=2023
    )
    monkeypatch.setattr(validate, "load_agent_cases", lambda *a: [bad])
    monkeypatch.setattr(validate, "load_retrieval_cases", lambda *a: [])
    messages = [f.message for f in validate.validate_structure(get_settings()).failures]
    assert any("does not name Google" in m for m in messages)
    assert any("does not name 2023" in m for m in messages)


def test_the_shipped_agent_questions_all_name_company_and_year():
    from finrag.eval.validate import validate_structure

    failures = [f.format() for f in validate_structure(get_settings()).failures]
    assert not failures, failures


# ---- the validator matches as the evaluator does (B5) -----------------------


def test_probe_validation_is_case_sensitive(monkeypatch):
    from finrag.eval import validate
    from finrag.eval.schema import RetrievalCase

    probe = RetrievalCase(
        id="p", query="q", ticker="AAPL", fiscal_year=2023, expect_any=["NET SALES"]
    )

    class Store:
        def get(self, **_):
            return {"documents": ["Total net sales 383,285"]}

    monkeypatch.setattr(validate, "load_retrieval_cases", lambda *a: [probe])
    monkeypatch.setattr(validate, "load_agent_cases", lambda *a: [])
    report = validate.validate_against_corpus(store=Store(), settings=get_settings())
    assert report.failures, "the evaluator could never score this probe as a hit"


# ---- checkpoints (B6, B11) --------------------------------------------------


def test_a_fresh_run_replaces_the_checkpoint_only_once_it_has_a_result(tmp_path):
    path = tmp_path / "cases.jsonl"
    Checkpoint(path).record("old", {"answer": "kept"})

    Checkpoint(path, fresh=True)  # a run that died before its first case
    assert Checkpoint(path).completed("old") is not None, "nothing was lost"

    fresh = Checkpoint(path, fresh=True)
    assert fresh.completed("old") is None, "a fresh run does not inherit"
    fresh.record("new", {"answer": "x"})
    reopened = Checkpoint(path)
    assert reopened.completed("old") is None
    assert reopened.completed("new") is not None


def test_attempts_counts_every_run_that_wrote(tmp_path):
    path = tmp_path / "cases.jsonl"
    for n in range(3):
        Checkpoint(path).record_failure(f"c{n}", "429")
    final = Checkpoint(path)
    final.record("c0", {"answer": "x"})
    assert final.attempts == 4


def test_attempts_counts_a_checkpoint_written_before_markers_existed(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"id": "c0", "answer": "x"}) + "\n")
    resumed = Checkpoint(path)
    resumed.record("c1", {"answer": "y"})
    assert resumed.attempts == 2


# ---- the CLI ----------------------------------------------------------------


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FINRAG_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("FINRAG_LLM_BACKEND", "groq")
    return tmp_path


def test_gate_on_a_model_suite_is_refused_before_anything_is_touched(cli_env, monkeypatch):
    """`--gate` on the agent suite used to delete the checkpoint, then refuse."""
    called = []
    monkeypatch.setattr(cli, "_fixture_index", lambda *a: called.append(1))
    assert cli.main(["eval", "agent", "--gate", "--fixtures"]) == 2
    assert not called


def test_ignored_flags_are_reported(cli_env, monkeypatch, capsys):
    from finrag.eval import validate

    monkeypatch.setattr(validate, "validate_all", lambda **_: validate.ValidationReport())
    cli.main(["eval", "datasets", "--limit", "3", "--resume"])
    err = capsys.readouterr().err
    assert "--limit has no effect on the datasets suite" in err
    assert "--resume has no effect" in err


def test_index_with_nothing_to_index_fails(cli_env, monkeypatch):
    import finrag.ingest.index as index

    monkeypatch.setattr(
        index, "index_filings", lambda **_: {"filings": 0, "chunks": 0, "failed": 0}
    )
    assert cli.main(["index"]) == 1


def test_download_that_fetched_nothing_fails(cli_env, monkeypatch):
    import finrag.ingest.download as download

    monkeypatch.setattr(download, "download_filings", lambda *a, **k: {"AAPL": 0})
    assert cli.main(["download", "--tickers", "AAPL"]) == 1


def test_fixture_indexes_are_removed_at_exit(cli_env, monkeypatch):
    import atexit

    import finrag.ingest.index as index

    cleanups = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: cleanups.append((fn, a)))
    monkeypatch.setattr(
        index, "index_filings", lambda **_: {"filings": 3, "chunks": 9, "failed": 0}
    )
    monkeypatch.setattr(index, "open_store", lambda settings: None)
    _, settings = cli._fixture_index(get_settings())
    assert any(settings.data_root in args for _, args in cleanups)
    for fn, args in cleanups:
        fn(*args)
    assert not settings.data_root.exists()


def test_the_corpus_gate_fails_on_an_index_chunked_unlike_the_code(cli_env, monkeypatch):
    """CI ran its gate on recursive chunking over toy fixtures, so a stale
    shipped index or a semantic-chunking regression could not fail the build."""
    import finrag.eval.gate as gate
    import finrag.eval.retrieval_eval as retrieval_eval
    import finrag.ingest.index as index
    from finrag.eval.retrieval_eval import RetrievalReport

    monkeypatch.setattr(retrieval_eval, "evaluate_retrieval", lambda **_: RetrievalReport())
    monkeypatch.setattr(gate, "check", lambda *a: gate.GateResult(True, [], {}))
    monkeypatch.setattr(cli, "_ensure_shipped_index", lambda s: None)

    monkeypatch.setattr(index, "manifest_drift", lambda s: {})
    assert cli.main(["eval", "retrieval", "--gate"]) == 0
    monkeypatch.setattr(index, "manifest_drift", lambda s: {"chunk_size": (3000, 1500)})
    assert cli.main(["eval", "retrieval", "--gate"]) == 1


def test_run_records_name_the_retrieval_setup_and_corpus():
    from finrag.eval.tracking import config_params

    settings = replace(get_settings(), llm_backend="groq")
    params = config_params(settings, dataset="smoke", corpus="fixtures")
    for key in ("retrieval_mode", "rerank", "rerank_model", "rerank_candidates", "index"):
        assert key in params
    assert params["dataset"] == "smoke"
    assert params["corpus"] == "fixtures"


def test_the_agent_is_told_which_tickers_are_indexed():
    # Without the list it searched Alphabet as GOOG and asked the user for JPM's ticker.
    from langchain_core.prompts import ChatPromptTemplate

    from finrag.agent import SYSTEM_PROMPT, system_prompt

    prompt = system_prompt({"GOOGL": [2022, 2023], "JPM": [2023]})
    assert "GOOGL 2022, 2023; JPM 2023" in prompt
    assert system_prompt({}) == SYSTEM_PROMPT
    # It goes into a prompt template, so it must not grow template variables.
    assert ChatPromptTemplate.from_messages([("system", prompt)]).input_variables == []


def test_agent_calls_are_served_from_the_llm_cache(monkeypatch):
    # Streamed calls skip LangChain's cache, so re-running an eval was billed twice.
    from langchain_core.caches import InMemoryCache
    from langchain_core.globals import set_llm_cache
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import finrag.llm
    from finrag.agent import build_agent

    class FakeModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    model = FakeModel(messages=iter([AIMessage("first"), AIMessage("second")]))
    monkeypatch.setattr(finrag.llm, "get_chat_model", lambda *a, **k: model)

    class Store:
        def get(self, include):
            return {"metadatas": [{"ticker": "AAPL", "year": 2023}]}

    set_llm_cache(InMemoryCache())
    try:
        agent = build_agent(store=Store())
        assert agent.invoke({"input": "q"})["output"] == "first"
        assert agent.invoke({"input": "q"})["output"] == "first"  # not "second"
    finally:
        set_llm_cache(None)


def test_every_agent_step_is_served_from_the_cache_on_a_rerun(monkeypatch, tmp_path):
    # A cache hit adds total_cost: 0 to the message, which then sits in the next
    # step's prompt: without stripping it, only each question's first call hit.
    from dataclasses import replace

    from langchain_core.globals import set_llm_cache
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import finrag.cache
    import finrag.llm
    from finrag.agent import build_agent
    from finrag.config import get_settings

    class FakeModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    call = {"name": "calculator", "args": {"expression": "1 + 1"}, "id": "c1"}
    replies = iter(
        [
            AIMessage("", tool_calls=[call], usage_metadata=usage),
            AIMessage("two", usage_metadata=usage),
            AIMessage("a second, uncached answer", usage_metadata=usage),
        ]
    )
    monkeypatch.setattr(finrag.llm, "get_chat_model", lambda *a, **k: FakeModel(messages=replies))

    class Store:
        def get(self, include):
            return {"metadatas": []}

    settings = replace(get_settings(), data_root=tmp_path, llm_cache=True)
    assert finrag.cache.enable_llm_cache(settings)
    try:
        for _ in range(2):
            assert (
                build_agent(store=Store(), settings=settings).invoke({"input": "q"})["output"]
                == "two"
            )
        assert next(replies).content == "a second, uncached answer"  # never requested
    finally:
        set_llm_cache(None)
        finrag.cache._installed = None
