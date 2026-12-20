# finrag

An agentic retrieval-augmented generation system over SEC 10-K filings. It downloads annual
reports straight from EDGAR, converts the filing HTML (tables included) into retrievable text,
indexes it into a vector store with per-company and per-year metadata, and puts a tool-calling
agent in front of it that can both look facts up and compute with them.

Ask it *"what was Apple's current ratio in 2023?"* and it retrieves the balance-sheet chunks,
extracts the two figures, and runs the division — rather than guessing a plausible-looking number,
which is the usual failure mode when an LLM is asked to do arithmetic on a document.

**Try it: [finrag-74n.pages.dev](https://finrag-74n.pages.dev)** — ask about ten companies' 10-Ks
(fiscal 2021 to 2026) and check every figure against the passage it came from.

> **Status: v0.6 — public demo, evaluated, gated in CI.**
> This began as a coursework notebook. The logic now lives in an installable, tested package; the
> fiscal-year bug that corrupted six of the ten default tickers is fixed; and evaluation runs
> **through the retriever** rather than around it. A retrieval quality gate runs on every pull
> request with no API key and no cost. The historical numbers in
> [`docs/baseline-results.md`](docs/baseline-results.md) are kept as a baseline and clearly marked
> as measuring something narrower than they appear to.

## What is in here

| Path | What it is |
|---|---|
| `src/finrag/config.py` | Environment-driven settings. Every value has a working default. |
| `src/finrag/ingest/metadata.py` | Fiscal-year resolution from the SEC submission header. |
| `src/finrag/ingest/parse.py` | Extracts the 10-K from a submission, renders tables as markdown. |
| `src/finrag/ingest/index.py` | Chunking and idempotent upsert into Chroma. |
| `src/finrag/chunking.py` | Structure-aware or fixed-width chunking. |
| `src/finrag/embeddings.py` | Local (sentence-transformers) or Google embedding backends. |
| `src/finrag/llm.py` | Chat backends — commercial, hosted open-weight, or local — with per-tier rate limiting and fallback chains. |
| `src/finrag/cache.py` | SQLite LLM response cache: unchanged re-runs cost zero tokens. |
| `src/finrag/eval/checkpoint.py` | Per-case eval checkpointing, so a run survives a daily quota. |
| `src/finrag/retrieval.py` | Filtered search, hybrid BM25 + vector fusion, context budgeting. |
| `src/finrag/rerank.py` | Cross-encoder reranking over the fused candidates. |
| `src/finrag/calculator.py` | AST-whitelisted arithmetic — the agent's calculator tool. |
| `src/finrag/agent.py` | Tool-calling agent over retrieval + calculator. |
| `src/finrag/eval/` | Three evaluation tiers, and the CI quality gate. |
| `src/finrag/eval/datasets/` | Evaluation sets as YAML, not buried in a notebook cell. |
| `src/finrag/cli.py` | `finrag download / index / status / ask / eval`. |
| `Part3.ipynb` | Narrative walkthrough of the pipeline, importing from the package. |
| `web/` | The public demo's interface: a static Next.js site over the HTTP API that ticks each figure in an answer against the passage or calculation it came from. See `web/README.md`. |
| `deploy/` | How the demo runs on Cloud Run and Cloudflare Pages, and what caps its spending. See `deploy/gcp.md`. |
| `scripts/export_eval.py` | Writes the Evaluation page's data from `results/`. |
| `tests/` | 414 tests over parsing, fiscal years, chunk identity, calculator safety, dataset validity, eval integrity, spend caps and the gate. |

The original coursework project had two further modules — extractive QnA over FinanceBench, and
earnings-call summarization on ECTSum. Neither is part of this repository, which is the SEC filing
agent only. Both remain in the
[original repo](https://github.com/HarisTahir2003/NLP_Applications_for_Financial_Reports), and
their results are included in `docs/baseline-results.md` because they are what the retrieval and
prompting choices here were derived from.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/HarisTahir2003/finrag.git
cd finrag

python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[local,semantic,anthropic,api,dev]"   # swap in [groq], [ollama] or [google]

cp .env.example .env       # then fill in SEC_CONTACT_EMAIL and one provider key
```

The default embedding backend is **local** (`sentence-transformers/all-MiniLM-L6-v2`), so
downloading, indexing, retrieval and the whole test suite run with **no API key and no per-call
cost**. A key is only needed to download from EDGAR (a contact address, not a paid key) and to run
the agent itself. Set `FINRAG_EMBEDDINGS=google` for the higher-quality embedding path.

Two environment variables matter:

- **One provider key.** `ANTHROPIC_API_KEY` by default, or `GOOGLE_API_KEY` with
  `FINRAG_LLM_BACKEND=google`. Only the chat model needs a provider; embeddings are separate.
- **`SEC_CONTACT_EMAIL`** — EDGAR requires a real contact address in the User-Agent header of
  every request and rate-limits anonymous traffic.

### Providers and cost

The chat backend and the embedding backend are chosen independently, which matters because
Anthropic publishes no embedding model. Embeddings default to local sentence-transformers, so
**indexing all fifty filings costs nothing** whichever chat provider you use — the only billable
calls are answering questions and running the LLM-scored evaluations.

**Open-weight models, hosted** — someone else's hardware, nothing on yours:

| `FINRAG_LLM_BACKEND` | Default model | Key |
|---|---|---|
| `cerebras` | `gpt-oss-120b` | `CEREBRAS_API_KEY` |
| `groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` |
| `github` | `openai/gpt-4o-mini` | `GITHUB_TOKEN` |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct` | `OPENROUTER_API_KEY` |
| `together` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `TOGETHER_API_KEY` |
| `fireworks` | `llama-v3p3-70b-instruct` | `FIREWORKS_API_KEY` |
| `deepinfra` | `meta-llama/Llama-3.3-70B-Instruct` | `DEEPINFRA_API_KEY` |

All of these speak the OpenAI chat-completions protocol, so they share one client and differ only
by base URL, default model and key variable. Adding another — or pointing at a self-hosted vLLM or
LM Studio server via `FINRAG_OPENAI_BASE_URL` — is one entry in `PROVIDER_PRESETS`, not one more
backend.

**Open-weight models, local** — `ollama`, default `qwen3:4b`. No key, no rate limit, no network,
no cost. Bounded by RAM: a 4B model at 4-bit wants roughly 3GB, an 8B closer to 6GB, and retrieval
context adds more.

**Commercial APIs** — `anthropic` (`claude-haiku-4-5-20251001`) and `google` (`gemini-2.5-flash`).
Most reliable tool calling, paid per token.

**`vertex`** — the same Gemini models through Google Cloud Vertex AI rather than the AI Studio API.
It exists because the two bill differently: Vertex charges the Cloud billing account directly, so
**Google Cloud promotional credits are consumed first** — credits the AI Studio API cannot reach at
all on a prepay account. Authenticates with Application Default Credentials
(`gcloud auth application-default login`) rather than a key. `GOOGLE_CLOUD_LOCATION` defaults
to `global`: `us-central1` answers 404 for current Gemini models (their pages list the US only as a
multi-region), and global is the base price, which regional endpoints exceed from Gemini 3 on. Note it is postpaid: credits running
out does not stop the meter, so set a budget alert and know that disabling billing on the project
is the actual kill switch.

Every Vertex call is therefore **priced and capped in code** (`finrag.spend`). Each Vertex chat
model carries a callback that prices the response from its usage metadata — thinking tokens bill as
output, and Vertex reports them outside `output_tokens` — and adds it to a ledger in Firestore, so
a laptop running evals and a deployed API add to one total. Before each call it refuses once the
scope has spent its cap: `FINRAG_EVAL_CAP_USD` (default $5) for evaluations, which stop rather than
continue on a different model, and `FINRAG_DEMO_CAP_USD` (default $10) for the public API, which
switches to its fallback instead. Cache hits are free and skipped; a response without usage metadata
is charged a flat cent, so a gap overcounts rather than vanishes. The ledger needs
`pip install 'finrag[vertex]'` and the project's Firestore database; prices are
`finrag.spend.PRICES`, and a model without one is refused.

`FINRAG_EMBEDDINGS` is separate and defaults to `local`, so **indexing is free on every one of
these**. Only answering questions and the LLM-scored evaluations are billable, and on the two
open-weight backends not even those.

### Running the whole thing at $0

The pipeline is built to run end to end — ingest, agent, both LLM-scored evaluations, CI — on free
tiers alone, and the machinery that makes that *reliable* rather than lucky is part of the
codebase:

| Free-tier failure mode | What handles it |
|---|---|
| Per-minute rate caps (429s) | A client-side token-bucket limiter paces every call under each tier's published RPM — defaults per backend in `DEFAULT_RPM`, override with `FINRAG_RPM`. Never hitting the limit beats recovering from it. |
| Request-size ceilings (Groq meters 8K per *minute*, which an agent's growing scratchpad reaches faster than any single prompt would) | Retrieved context is trimmed to a token budget before it reaches the model (`FINRAG_MAX_CONTEXT_TOKENS=auto`), dropping the lowest-ranked whole chunks instead of failing the call. |
| Daily quotas dying mid-run | Every completed evaluation case is checkpointed to `results/<suite>-cases.jsonl` as it finishes; rerun with `--resume` and only the unfinished cases spend quota. Failed cases are deliberately not checkpointed, so they retry. |
| Re-running while iterating | Identical LLM calls are served from a SQLite cache (`data/llm_cache-<backend>-<model>.db`, on by default), agent steps included — an unchanged re-run costs zero tokens. RAGAS judge calls benefit most. |
| One provider's quota too small | `FINRAG_LLM_FALLBACKS=groq,openrouter` chains providers on the plain-chat paths, making the usable budget the union of the tiers. |
| RAGAS's own concurrency | The judge runs with `RunConfig(max_workers=1)` plus bounded retries — the default of 16 concurrent workers is a guaranteed 429 on any free tier. |

The split that works: **Vertex AI** when answer quality matters, billed against Google Cloud
credits rather than a card; **Groq** for everything else, including batch evaluation; and
**Ollama** offline. The `llm-smoke` CI job runs a real agent evaluation on every push when a
`GROQ_API_KEY` secret is present, and skips cleanly when it is not.

Two backends that used to be part of this story are gone, and it is worth knowing why before
planning around any free tier:

| Backend | Status |
|---|---|
| GitHub Models | Retired 30 July 2026. The built-in `GITHUB_TOKEN` could call it with no repository secret at all, which made it uniquely good for CI. Nothing replaces that property. |
| Cerebras | No-card free tier ended 17 August 2026; accounts now need a payment method to unlock $5 of expiring credits. The backend still works with a paid key. |

Both are still implemented. Neither is a zero-cost option any more.

Groq carries the batch work because of how its two limits differ: 1,000 requests per day is
generous — a 20-case agent suite is about 100 calls — while 8,000 tokens per minute is tight, so
runs are paced rather than capped. That is the right shape for evaluation, where wall-clock does
not matter.

**Cerebras is no longer part of this.** Its no-card free tier ended on 17 August 2026; accounts now
need a payment method on file to unlock $5 of credits that expire after 30 days, and the API
returns `402 Payment Required` until one is added. The backend is still implemented and still
works if you have a paid key — it is simply no longer a zero-cost option, and nothing here depends
on it.

Three things to know when running open-weight models:

- **Free tiers cap tokens per minute**, and a default retrieval of 20 chunks will breach most of
  them. Set `FINRAG_RETRIEVAL_K=6` or lower.
- **Tool calling is the thing to test first**, not general quality. This agent must call a
  retrieval tool and a calculator; a model that silently drops a tool call answers from memory and
  invents a figure, which is worse than refusing. Reliability varies a lot across open models, and
  free variants on aggregators are often the weakest. `finrag eval agent --fixtures --dataset
  smoke` is the three-question check built for exactly this.
- **Ollama truncates prompts** longer than `num_ctx` without reporting it, which presents as the
  model ignoring its context rather than never having received it. `FINRAG_OLLAMA_NUM_CTX` defaults
  to 16384.

Retrieval depth is the main cost and rate-limit lever throughout: `FINRAG_RETRIEVAL_K=8` roughly
halves tokens per call against the default of 20.

`FINRAG_DATA_ROOT` controls where filings and the vector store are written. It defaults to
`./data`, which is gitignored. Nothing is stored outside the repository unless you point it
elsewhere.

## Running it

```bash
finrag download --tickers AAPL,AMZN --years 2   # fetch from EDGAR
finrag index                                    # parse, chunk, embed (idempotent)
finrag status                                   # configuration and index size
finrag ask "What was Apple's current ratio in fiscal 2023?"
```

Indexing is safe to re-run: chunk IDs are derived from ticker, fiscal year, position and content,
so unchanged filings are rewritten in place rather than duplicated.

`Part3.ipynb` walks through the same steps with commentary. For a chat interface, run the HTTP
API below and the web UI in `web/` against it.

### The HTTP API

`finrag serve` (or `uvicorn finrag.api:app`) runs the service the public demo uses. `/search` is
retrieval only: no LLM, free. `/ask` answers with its sources and calculations, `/ask/stream` sends
the same run as server-sent events, and `/meta` tells a client what is indexed, what to suggest,
and which model will answer. `/docs` has the schemas.

It is built to be left open to the internet:

- **Two models, one answer.** Questions go to the configured backend (Vertex on promotional credit)
  and move to the first `FINRAG_LLM_FALLBACKS` backend (Groq's free tier) when Vertex is within a
  question of `FINRAG_DEMO_CAP_USD`, past `FINRAG_VERTEX_UNTIL`, or failing. A failure mid-answer
  restarts the question on the fallback. Every answer names its model and says whether it was the
  fallback. An unreadable spend ledger counts as spent.
- **A person, within limits.** With `TURNSTILE_SECRET_KEY` set, asking needs a Cloudflare Turnstile
  token. Each visitor gets `FINRAG_QUESTIONS_PER_SESSION` questions per window and the service
  `FINRAG_QUESTIONS_PER_DAY`; a refused question charges neither. The visitor is the address
  `FINRAG_TRUSTED_PROXY_HOPS` entries from the right of `X-Forwarded-For`, never the leftmost,
  which the client writes itself.
- **Bounded inputs.** Questions are capped at 1,000 characters, history at six turns, `/search` at
  k=20 and `FINRAG_SEARCHES_PER_MINUTE` per visitor.
- **Errors for people.** A client is told what happened in a sentence; the provider's own error
  goes to the log. Browsers may call in only from `FINRAG_CORS_ORIGINS`.

The interface in `web/` is the client it was built for. With `finrag serve` running, `npm run dev`
there serves it on http://localhost:3000.

### Evaluation

Three tiers, separated by what they cost to run.

```bash
finrag eval datasets --gate               # are the cases themselves sound? free, no LLM
finrag eval retrieval --fixtures --gate   # no LLM, no API key, free — CI gate on the fixtures
finrag eval retrieval --gate              # same, on the shipped index — the second CI gate
finrag eval ragas --limit 10              # needs whichever key FINRAG_LLM_BACKEND wants
finrag eval agent                         # same
```

Every command except `--fixtures` runs on the shipped index, unpacking `data/chroma_local.tar.xz`
first if the checkout has none. A flag a suite does not read is reported rather than silently
ignored, and a run that fails — nothing downloaded, nothing indexed, a case that errored, a gate
breached — exits non-zero.

**Datasets** checks the evaluation cases against the corpus before anything is scored with them.
Hand-authored expectations rot in one particular way: they assert something the filings do not
contain, and the result is a plausible wrong number rather than an error. Four such defects were
found in twenty-nine cases —

- a probe expecting the word "regionalization", which appears in no Amazon 10-K of any year;
- a reference quoting Microsoft's total debt as $47,193M where the filing supports $47,237M (the
  ratio rounds to 0.229 either way, which is why it went unnoticed);
- a case demanding the calculator for a figure the filing states outright, so the agent was scored
  as failing for behaving correctly;
- a question about Meta's "Year of Efficiency", which is earnings-call language and appears nowhere
  in the 10-K.

Each one silently depressed a headline metric. Two more surfaced when `answer_accuracy` needed an
exact figure for every quantitative case: Visa's payout ratio was given as "about 23%" where the
filing supports 3,203 / 14,957 = 21.4%, and Nvidia's cash as growing $12.6B to $25.9B where the
filing says $12.7B to $26.0B.

The checker runs in two tiers: structural checks need only the YAML, while corpus checks need an
index — and since CI unpacks the shipped one, both run there. Structurally, every agent question
must name its company and fiscal year, because the agent eval sends the question exactly as a user
would; it used to append "(Company: X. Fiscal year: Y.)", which flattered the very clarification
and tool-path scores it was measuring. Corpus checks match case-sensitively, as the retrieval
evaluator does. `derived_figures` marks values an answer computes — an average, a sum — which
legitimately appear in no chunk.

**Retrieval** is scored by exact substring matching against a labelled set, so it is deterministic
and costs nothing. It reports hit rate, MRR, and `filter_accuracy` — the fraction of retrieved
chunks whose ticker and fiscal year actually match the query. That last one is the direct
regression guard on the metadata bug: under the old indexing it would read 0 for six tickers.

`--fixtures` indexes the committed test filings into a throwaway store, so the gate runs on a fresh
clone with nothing downloaded. Those fixtures are three small documents, and they flatter the
retriever — worth stating plainly, because a table of 1.000s invites the reader to assume it
describes real performance:

There are two probe sets, because one file cannot serve both corpora. `retrieval.yaml` probes the
fixtures; `retrieval-corpus.yaml` probes the 50 real filings with 30 probes, three per company
across all ten. A single shared file had one probe expecting Amazon's word "regionalization" —
which the fixture contains and no real 10-K does — so it was necessarily wrong for one corpus or
the other.

| metric | fixtures (CI gate, 9 probes) | 50 real filings (30 probes) |
|---|---|---|
| hit_rate | 1.000 | **1.000** |
| mrr | 0.944 | **0.720** |
| filter_accuracy | 1.000 | 1.000 |

The MRR is the honest number and the interesting one: the right chunk is nearly always retrieved,
but ranked second to seventh rather than first.

### Hybrid retrieval and reranking

Retrieval fuses BM25 with the vector search by reciprocal rank fusion, then reorders the result
with a cross-encoder. Both are on by default (`FINRAG_RETRIEVAL_MODE=vector` and `FINRAG_RERANK=0`
restore the older paths). Measured on the 30-probe corpus set:

| mode | rerank | hit_rate | mrr |
|---|---|---|---|
| vector | off | 0.967 | 0.695 |
| vector | on | 1.000 | 0.808 |
| hybrid | off | 1.000 | 0.720 |
| **hybrid** | **on** | **1.000** | **0.824** |

Each was adopted because it moved those numbers, not because the technique is fashionable — the
same bar query expansion was held to and failed.

Those runs reranked 50 candidates of up to 512 tokens. On the demo's Cloud Run vCPU that took
about 11 seconds a search, nearly all of it the cross-encoder. The default is now 20 candidates of
256 tokens (`FINRAG_RERANK_CANDIDATES`, `FINRAG_RERANK_MAX_TOKENS`), about four times faster and
measured no worse on the same probes:

| candidates | tokens | hit_rate | mrr |
|---|---|---|---|
| 50 | 512 | 1.000 | 0.824 |
| 20 | 512 | 1.000 | 0.822 |
| 20 | 384 | 1.000 | 0.821 |
| **20** | **256** | **1.000** | **0.840** |

The agent suite, re-run on 2026-12-20 with these settings and thinking off, scored the same as
before: answer_accuracy 1.00 (15 of 15), tool_path_accuracy 0.95, calculator_compliance 0.95, with
Tesla again the one tool-path miss.

The two fix different things, which is why both are on. Hybrid fixes *recall*: the probe that
motivated it hunts the phrase *"intense competition"*, which pure vector search ranked 26th.
Reranking fixes *ordering*: a bi-encoder compares a query vector against chunk vectors computed at
index time, before anyone knew what would be asked; a cross-encoder reads the pair together. That
is far too slow to run over 12,376 chunks and exactly right for reordering fifty.

**Reranking costs about 730ms per query** — 106ms to 836ms, scoring fifty pairs. That is roughly 1%
of an agent answer, which spans tens of seconds and several LLM calls, and would be a much larger
share of a bare search endpoint; `FINRAG_RERANK=0` is the switch for that case.

The default model is `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80MB) rather than the stronger
`bge-reranker-base` (~1.1GB), because on an 8GB machine the latter competes with the embedding
model already resident.

### Chunking: semantic or recursive

`FINRAG_CHUNK_STRATEGY` picks between structure-aware chunking (`unstructured` partitions the
filing HTML into titles, paragraphs and tables, then groups under headings) and fixed-width
recursive splitting. The claim that structure-aware chunking is better was inherited, never
measured — the committed fixtures are too small to tell the two apart, which is why it stayed
untested for so long. Both were indexed over the 50 real filings and scored on the 30-probe set:

| chunking | chunks | mrr (no rerank) | mrr (with rerank) |
|---|---|---|---|
| **semantic** | 12,376 | **0.720** | **0.824** |
| recursive | 11,477 | 0.567 | 0.793 |

`hit_rate` is 1.000 in all four cells, so this is entirely a ranking difference.

Semantic chunking wins, and stays the default. The more useful result is the second column against
the third: **the reranker absorbs most of what chunking was buying.** A 27% MRR gap without
reranking narrows to 4% with it. That makes sense — good chunk boundaries and a cross-encoder are
both ways of getting the right passage to the top, so they are partly redundant.

The practical reading: if ingest simplicity matters, recursive chunking plus reranking reaches
0.793 against semantic's 0.824, at 96% of the quality with none of the `unstructured` dependency,
no spaCy model download, and a much faster index. Structure-aware chunking earns its place here
because the dependency is already paid for, not because the pipeline would collapse without it.

Hybrid alone hid a real trade, which is worth recording because reranking is what answered it. BM25
recovers the phrase probe but *demotes* numeric ones — "net income for the year" matches lexically
across many chunks, so JP Morgan's net income fell from rank 9 to 18 and Amazon's net loss from 2
to 7. Hybrid won on aggregate while being worse on those probes. Reranking was the stated remedy,
and the MRR jump from 0.720 to 0.824 is it.

`rank_bm25` is a base dependency rather than an extra, deliberately: with hybrid as the default,
putting its scorer behind an optional extra would mean two correct installs retrieving differently
and only one of them matching the numbers above. Where it is genuinely unavailable, retrieval
degrades to vector rather than failing.

Two more retrieval changes were held to the same bar, on fresh semantic indexes of the 50 filings
(MRR, hit rate 1.000 throughout):

| change | mrr before | mrr after | adopted |
|---|---|---|---|
| BM25 tokeniser: lowercase, punctuation stripped, numbers kept whole | 0.7412 | 0.7428 | yes |
| tables rendered as markdown rows with their year headers | 0.7428 | 0.7131 | **no** |

The tokeniser is query-time only and leaves the shipped index at 0.824. The table rendering is the
more interesting loss: it keeps each figure next to its column header, which should help an answer,
but the pipes spend the embedding model's 256-token window, so fewer rows of each table reach the
vector. Whether it helps answer accuracy, which MRR does not measure, is still open.

Every expectation is read out of the filing, never chosen from what the retriever returns — a probe
whose target was picked because it already ranks well measures nothing. Each figure is the queried
year's, taken from the column the filing's own header labels, which matters more than it sounds:
AMZN and GOOGL print the earlier year first while the rest print the later one, so "the first
number after the label" yields a two-year-old figure for a fifth of the corpus.

`filter_accuracy` holding at 1.000 on both is the metadata fix doing its job: no query ever
retrieves a chunk from the wrong company or the wrong fiscal year.

**RAGAS** scores faithfulness, answer relevancy and context precision with contexts drawn from the
retriever. `--gold-context` swaps in oracle context — the indexed chunks of the real filing that
provably contain the figures the reference reports — so the gap between the two runs isolates the
retrieval contribution, which the original measurement could not see.

Measured on the five quantitative cases, which are the ones an oracle context can be derived for
(narrative cases carry no figures to select on, and are skipped rather than scored against
something invented):

Measured 2026-12-19, with Vertex `gemini-2.5-flash` as both generator and judge:

| metric | retrieved (k=20) | oracle |
|---|---|---|
| faithfulness | 0.500 | 0.300 |
| answer_relevancy | 0.562 | 0.743 |
| context_precision | 0.117 | 0.650 |

*Superseded:* the earlier run, before reranking, scored faithfulness 0.900 retrieved and 0.560
oracle; answer_relevancy 0.567 and 0.510; context_precision 0.113 and 0.650.

**The fall in faithfulness is the judge, not the pipeline.** Context precision barely moved (0.113
to 0.117), so retrieval did not get worse. The per-sample scores show what did change. Two of the
five retrieved answers (Apple and Nvidia) are refusals: "The context does not contain the answer."
August's run gave the same two refusals. Today the judge scores each refusal 0.0, but rescoring
an August refusal of the same form ("The context does not contain the reasons…") gives 1.0. With
five samples, two refusals scored 0 or 1 is the whole difference between 0.5 and 0.95.
Faithfulness at this sample size says how the judge reads refusals, not how often the pipeline is
right. That is what `answer_accuracy` is for.

The refusals are worth noting in their own right. This suite answers from a single retrieval
pass. The agent, which searches for each figure separately, gets both cases right (above).

Two of those numbers deserve comment rather than celebration.

**Retrieval beats the oracle on faithfulness, and that is a fact about the metric.** Faithfulness
asks whether each claim is supported by the supplied context. Twenty chunks support almost any
claim somewhere; one 844-character oracle chunk does not contain the intermediate arithmetic, so
correct reasoning scores as unfaithful. Today's oracle run shows it outright: Amazon's correct
−0.53% margin scores 0.0, because the ratio itself appears nowhere in the context. RAGAS faithfulness rises with context size almost
mechanically — which is precisely why the original notebook's 0.7393, measured on small perfect
contexts, is not comparable to any number here, in either direction.

**context_precision near 0.11 says roughly two chunks in twenty are relevant** — and reranking did
not move it, which is the more useful finding. Faithfulness rose 0.900 to 0.950 and MRR 0.720 to
0.824, while context_precision went 0.113 to 0.110. That is not a failure of the reranker; it is
what the metric measures. Precision is the fraction of *returned* chunks that are relevant, and
twenty are still returned. Better ordering cannot raise it.

### Choosing k

`retrieval_k` was swept across thirteen values, measuring retrieval quality (30 probes,
deterministic), answer quality (RAGAS, 10 cases) and context cost.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/k-sweep-dark.png">
  <img alt="Retrieval quality, answer quality and context cost against retrieval_k" src="docs/k-sweep-light.png">
</picture>

| k | hit_rate | mrr | context tokens | RAGAS faithfulness |
|---|---|---|---|---|
| 3 | 0.900 | 0.811 | 1,281 | 0.722 |
| 5 | 0.933 | 0.818 | 2,225 | 0.663 |
| 8 | 0.967 | 0.822 | 3,744 | 0.811 |
| 10 | 0.967 | 0.822 | 4,686 | 0.708 |
| 15 | 1.000 | 0.824 | 7,039 | 0.650 |
| **20** | **1.000** | **0.824** | 9,725 | **0.975** |
| 25 | 1.000 | 0.824 | 12,186 | 0.948 |
| 30 | 1.000 | 0.824 | 14,866 | — |

**Retrieval saturates at k=15 and answer quality does not**, which is the whole result. k=15 reaches
hit_rate 1.000 and mrr 0.824 at 28% fewer tokens than k=20 — free money by every retrieval metric,
and it was briefly committed as the default on exactly that reasoning. End to end it scored
faithfulness 0.650 against k=20's 0.975 on the same ten cases.

The retrieval metrics cannot see the difference. Chunks 16–20 do not change *whether* the answering
passage was retrieved, which is all hit_rate and MRR measure; they change whether the model's
claims are supported. Optimising the metric that saturates first would have shipped a regression
every retrieval number called free.

**The answer-side numbers cannot rank k, and the chart says so rather than hiding it.** Faithfulness
runs 0.722, 0.663, 0.811, 0.708, 0.650, 0.975, 0.948 — non-monotonic, and at ten cases per point a
single case moves it by 0.10. There is no mechanism by which k=5 is worse than k=3 and k=8 better
than both. The honest reading is that everything below k=20 sits inside the judge's noise, and the
two clearly-higher points are k=20 and k=25.

So **k=20**: at the retrieval plateau, top of the measured answer quality, and the cheaper of the
two points that clear the noise. `FINRAG_RETRIEVAL_K` is a setting rather than a constant because
on a tight free tier the trade genuinely reverses — k=8 costs 3,744 tokens against 9,725, which is
the difference between fitting inside Groq's 8,000 tokens/minute and not.

One prediction here was simply wrong and is worth recording: context_precision was expected to rise
as k fell. It falls — 0.058 at k=3, 0.122 at k=15, 0.124 at k=20 — because RAGAS weights precision
by rank rather than computing relevant-over-returned.

**Agent** runs the full tool-calling loop over the 20-question set. It scores whether the answer is
right (`answer_accuracy`, on the fifteen cases with a checkable figure), tool-path accuracy,
calculator compliance, and how often the agent asks the user for something the question already
gave. Measured 2026-12-19 on Vertex `gemini-2.5-flash`, k=20, hybrid retrieval with reranking, on
the shipped semantic index, with questions passed as written and no ticker or year hint. (Vertex
support for `gemini-2.5-flash` ended 2026-10-20. The global endpoint still served it on the day of
measurement, but a re-run may need a newer model.)

| metric | value |
|---|---|
| answer_accuracy | **0.93** (14 of 15) |
| tool_path_accuracy | 0.95 |
| calculator_compliance | 0.95 |
| answered_with_figures | 1.00 |
| clarification_requests | 0.00 |
| errors | 0 |

The previous run on the same prompt scored 15 of 15. The case that flips is Meta's. In one run
the answer's two margins (37% to 47%) sit in the message that called the calculator, and the final
answer says only "a 10 percentage point increase", so the reader never sees the margin. The one
tool-path miss is Tesla: it quotes the 25.6% gross margin the filing states instead of computing
it, so the calculator the case expects is never called. That may be the case's defect rather than
the agent's, the same kind as Alphabet's tax rate below; it is left as measured until a re-run.

**With thinking off** (`FINRAG_THINKING_BUDGET=0`, which the public demo runs), the same suite
scored answer_accuracy **1.00** (15 of 15), tool_path_accuracy 0.95 and calculator_compliance 0.95,
with Tesla again the one miss. Thinking tokens are billed as output, so turning them off cuts cost
without a measurable loss in accuracy. Each case costs about a cent either way, because every step
resends the twenty retrieved passages.

The first run on these questions scored **0.80**. Until this round every eval question had the
ticker and fiscal year appended, a hint a real user never gives. Without it, the agent searched
Alphabet as `GOOG` (the index has `GOOGL`), found nothing and gave up. It also asked for
JPMorgan's ticker instead of trying `JPM`. The fix was in the agent, not the dataset: its prompt
now lists the indexed tickers and years.

*Superseded:* the earlier table (tool_path_accuracy 1.00, calculator_compliance 1.00,
clarification_requests 0.00) was measured with that hint and had no correctness score. It said
how the agent behaved, not whether it was right.

Two dataset defects came out of this round, both fixed in the cases rather than the agent. Nvidia's
"cash position" also fits cash and cash equivalents alone ($3.4B to $7.3B), which Gemini answered
correctly against a reference that meant the larger figure including marketable securities ($13.3B
to $26.0B). The question now names the measure. Alphabet's effective tax rate is stated in the
filing, yet the case demanded a calculator call; it no longer does. The earlier validation found
the same defect class twice. One case demanded arithmetic for a figure the filing states outright.
The other asked about Meta's "Year of Efficiency", which is earnings-call language absent from
the 10-K.

Fifteen checkable answers is a small sample. A one-case flip moves `answer_accuracy` by 0.07, so
read 0.93 as "one known failure mode", not a rate to two decimals.

Every run is logged to `results/` as JSON, and to MLflow when it is installed, alongside the
configuration that produced it — including the backend and the *resolved* model name, since
`FINRAG_CHAT_MODEL` is normally blank and means "this backend's default".

### Comparing backends

```bash
finrag compare --backends groq,cerebras,vertex,github --suite agent
```

Runs one suite across several providers and prints a ranking table ready to paste into a README,
plus a JSON record in `results/`. Three things make the ranking mean what it appears to mean:

- **Exactly one variable changes.** The corpus, chunking, retrieval depth, case set and context
  budget are held identical and printed under the table. `FINRAG_CHAT_MODEL` is cleared per
  backend, because a model id from one provider is meaningless to another.
- **No model marks its own homework.** The agent suite scores purely on string and tool-trace
  checks — there is no judge to be biased. For the RAGAS suite, set `FINRAG_JUDGE_BACKEND` to pin
  one judge across every run; leave it unset and the command warns you, because each backend would
  otherwise score its own answers.
- **Ranked on being right.** Ranking is by `answer_accuracy` first — ranked on tool path alone, a
  backend that called both tools and returned the wrong number came out on top. Ties then break on
  tool-path accuracy, on whether an answer containing figures came back, and on how often the
  model asked for a ticker it was already given.

Each backend gets its own checkpoint, keyed on a hash of its complete configuration — k, retrieval
mode, reranker, chunking, the index's manifest, dataset, corpus, and for RAGAS the context source —
so a sweep interrupted by one provider's daily quota resumes with `--resume` and can never mix in
answers produced under different settings. Without `--resume` a run starts fresh, but replaces the
old checkpoint only once it has a result of its own to write.

### Tests

```bash
pytest
```

414 tests, no API key and no network required — they run against committed SEC-format fixtures.

## Known limitations

**1. The retrieval gate has thirty real probes.** CI gates twice: on three synthetic fixtures, and
on the shipped index over thirty real-corpus probes (hit rate ≥ 0.96, MRR ≥ 0.80, against measured
1.0 and 0.824), failing as well if the index was chunked differently from the code's settings.
Thirty probes catch a broken filter, parser or ranking; they will not catch a slight loss of
quality, which needs a wider labelled set.

**2. The historical numbers predate every fix.** `docs/baseline-results.md` was produced with
incorrect fiscal years, fixed-width chunking and gold-context evaluation. It is kept as a baseline
to beat, not as a description of the current system. The end-to-end RAGAS figure has not yet been
run over the full ten-ticker corpus.

**3. Answer correctness is scored for numbers only.** `answer_accuracy` checks the fifteen
quantitative cases against the figure the filing supports, within a stated tolerance. It reads
magnitudes, so a sign error passes, and it accepts the answer if *any* figure in it matches. The
five narrative questions still need the RAGAS tier and a human.

**4. Fiscal-year labelling assumes the common convention.** The fiscal year is taken to be the
calendar year in which the period ends, except that a period ending in the first week of January
(a 53-week year spilling past New Year) belongs to the year before. Correct for all ten default
tickers, but some retailers label a year ending in early February as the *previous* fiscal year.
Add them to `FISCAL_YEAR_OVERRIDES` in `src/finrag/ingest/metadata.py`.

**5. The shipped index cannot be rebuilt byte-for-byte.** It was built before indexes recorded
their `unstructured` version. Re-chunking the same 50 filings with `unstructured` 0.27.39 gives
18,689 chunks and an MRR of 0.743, against the shipped 12,376 and 0.824, so `finrag index` today
produces a measurably worse index. The shipped one is kept, and every index now carries an
`index_manifest.json` recording what built it, including that version.

## Roadmap

- ~~**v0.2 — correctness and packaging.**~~ **Done.** Fiscal year resolved from
  `CONFORMED PERIOD OF REPORT`. Notebook code moved into an installable `src/finrag/` package.
  Ingestion made idempotent with deterministic chunk IDs. Calculator replaced with an
  AST-whitelisted evaluator. 70 unit tests and CI on Python 3.10 and 3.12.
- ~~**v0.3 — honest evaluation.**~~ **Done.** RAGAS runs end-to-end through the retriever, with a
  `--gold-context` mode to reproduce the original measurement for comparison. Evaluation sets moved
  to YAML. Runs tracked to JSON and MLflow with their configuration. A retrieval quality gate runs
  in CI with no API key.
- ~~**v0.4 — deployment.**~~ **Done.** Dockerfile, FastAPI service, spend ledger with separate
  caps for evaluations and the demo.
- ~~**v0.5 — public demo.**~~ **Done.** API on Cloud Run's free tier, a Next.js interface on
  Cloudflare Pages that ticks each figure against its source, Turnstile and rate limits, a Groq
  fallback when the credit cap or the budget kill switch stops Vertex. Deploys run on a version
  tag. The Streamlit app it replaced was retired in v0.6.

## Licence

MIT — see [LICENSE](LICENSE).
