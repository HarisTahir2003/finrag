"""The tool-calling agent: retrieval plus arithmetic."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from .calculator import calculate_as_text
from .config import Settings, get_settings
from .retrieval import search_filing

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a financial research agent working from SEC 10-K filings.

Answer only questions about the indexed companies, their filings, and figures computed
from them. Decline anything else in one sentence, without calling a tool.

Procedure:
1. Work out which company, which fiscal year, and which figures the question needs.
2. Call search_10k_reports once per company-year involved. It takes a ticker, not a
   company name: translate the company into its ticker yourself, using the indexed
   tickers listed below when they are. Ask the user only when the question names no
   company or no fiscal year.
3. Call calculator for every arithmetic step. Do not compute in your head.
4. State the figures you retrieved and the formula you used before giving the result.

Fiscal years are labelled by the year the fiscal period ends, which is how the filings
themselves are indexed.

Common formulas:
- Current ratio      = total current assets / total current liabilities
- Acid test          = (total current assets - inventories) / total current liabilities
- Net profit margin  = net income / total revenue
- Debt-to-equity     = total debt / total shareholders' equity
- Inventory turnover = cost of goods sold / average inventory
"""


def system_prompt(coverage: dict[str, list[int]]) -> str:
    """The system prompt, plus which filings the index holds.

    Without the list the model had to guess tickers from company names: it
    searched Alphabet as GOOG (indexed as GOOGL), found nothing and gave up,
    and asked the user for JPMorgan's ticker rather than trying JPM.
    """
    if not coverage:
        return SYSTEM_PROMPT
    listed = "; ".join(f"{t} {', '.join(map(str, years))}" for t, years in coverage.items())
    return f"{SYSTEM_PROMPT}\nIndexed filings, by ticker and fiscal year: {listed}.\n"


class SearchInput(BaseModel):
    query: str = Field(description="The financial data point or topic to find.")
    ticker: str = Field(description="Stock ticker, for example AAPL.")
    fiscal_year: int = Field(description="Fiscal year, for example 2023.")


class CalculatorInput(BaseModel):
    expression: str = Field(
        description="A single arithmetic expression, for example (143566 - 6331) / 145308"
    )


def answer_text(output) -> str:
    """Flatten an agent's answer to plain text.

    Backends disagree about what ``output`` is. Groq and the OpenAI-compatible
    providers return a string. Gemini returns a list of content blocks, and a
    thinking model puts a `thought_signature` block of base64 next to the text
    one -- so printing it raw shows a Python repr of a list of dicts where a
    sentence should be, with a few hundred characters of opaque signature in
    the middle of it.

    Keeping only each block's `text` fixes the display and, more importantly,
    keeps a thought signature out of anything that scores an answer: a
    substring check for a figure would otherwise be searching base64 too.
    """
    if isinstance(output, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in output
        ).strip()
    return str(output).strip()


def stream_agent_run(agent, question: str, history=()):
    """Run one question, yielding ``("step", ...)`` per tool call and one ``("answer", ...)``.

    The single loop behind /ask and /ask/stream: two copies of it had already
    drifted in what they recorded. A step is ``{"text", "tool"}`` as the call
    starts; the answer is ``{"answer", "sources", "calculations"}``.
    ``history`` is chat history in any form LangChain accepts, such as
    ``[("human", question), ("ai", answer)]``.
    """
    from .presentation import describe_action, summarise_steps

    answer, steps = "", []
    for chunk in agent.stream({"input": question, "chat_history": list(history)}):
        for action in chunk.get("actions", []):
            yield (
                "step",
                {"text": describe_action(action.tool, action.tool_input), "tool": action.tool},
            )
        for step in chunk.get("steps", []):
            steps.append(
                {
                    "tool": step.action.tool,
                    "input": step.action.tool_input,
                    "observation": str(step.observation),
                }
            )
        if "output" in chunk:
            answer = answer_text(chunk["output"])
    yield "answer", {"answer": answer or "The agent returned nothing.", **summarise_steps(steps)}


def build_tools(store=None, settings: Settings | None = None) -> list:
    """Retrieval and calculator tools, bound to one vector store."""
    from langchain_core.tools import StructuredTool

    settings = settings or get_settings()

    def _search(query: str, ticker: str, fiscal_year: int) -> str:
        return search_filing(
            query, ticker, fiscal_year, store=store, settings=settings
        ).as_context()

    return [
        StructuredTool.from_function(
            func=_search,
            name="search_10k_reports",
            description=(
                "Search an indexed SEC 10-K filing. Requires a ticker and a fiscal year. "
                "Returns the most relevant passages, including financial statement tables."
            ),
            args_schema=SearchInput,
        ),
        StructuredTool.from_function(
            func=lambda expression: calculate_as_text(expression),
            name="calculator",
            description=(
                "Evaluate one arithmetic expression and return the result. Use for every "
                "calculation. Supports + - * / ** and abs, round, min, max, sum, sqrt, log."
            ),
            args_schema=CalculatorInput,
        ),
    ]


def build_agent(
    store=None, settings: Settings | None = None, verbose: bool = False, **llm_overrides
):
    """Assemble the agent executor.

    Needs whichever provider extra matches settings.llm_backend, and that
    provider's API key. See finrag.llm.

    ``llm_overrides`` reach the chat model's constructor untouched. The reason
    they exist is ``api_key``: a shared deployment serves every visitor from one
    process, so a visitor's own key has to travel with the request rather than
    be written into os.environ, where it would become the next visitor's key.
    """
    try:
        from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
        from langchain_core.prompts import ChatPromptTemplate
    except ImportError as exc:
        raise ImportError(
            "The agent needs langchain-classic: pip install 'finrag[anthropic]' "
            "or pip install 'finrag[google]'"
        ) from exc

    from .ingest.index import corpus_coverage
    from .llm import get_chat_model

    settings = settings or get_settings()
    tools = build_tools(store=store, settings=settings)

    llm = get_chat_model(settings, **llm_overrides)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt(corpus_coverage(settings, store=store))),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ]
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=settings.agent_max_iterations,
        # Enforced *inside* the loop, between tool calls -- the coverage the
        # UI's between-stream-chunks deadline cannot give, since a single hung
        # provider call never yields a chunk. Bounds the whole question.
        max_execution_time=settings.answer_timeout_seconds,
        return_intermediate_steps=True,
        # Call the model with invoke, not stream. LangChain's streaming path never
        # consults the LLM cache, so with the default (True) every agent call
        # went to the provider and a re-run of unchanged cases was billed again.
        # AgentExecutor.stream still yields each step; only tokens stop streaming.
        stream_runnable=False,
    )
